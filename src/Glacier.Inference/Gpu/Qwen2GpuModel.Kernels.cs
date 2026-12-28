namespace Glacier.Inference.Gpu;

using System;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Glacier.Inference.Gguf;
using Glacier.Inference.Memory;
using Glacier.Inference.Model;
using Glacier.Inference.Quant;

public sealed unsafe partial class Qwen2GpuModel
{

    private void LaunchRope(IntPtr dQ, IntPtr dK, int pos, IntPtr hStream = default)
    {
        int halfDim = _headDim / 2;
        int totalHalf = (_nHeads + _nHeadsKv) * halfDim;
        uint blockSize = 256;
        uint gridSize = (uint)((totalHalf + (int)blockSize - 1) / (int)blockSize);

        int nHeadsQ = _nHeads;
        int nHeadsKv = _nHeadsKv;
        int headDim = _headDim;

        if (_dYarnInvFreq != IntPtr.Zero)
        {
            IntPtr dInvFreq = _dYarnInvFreq;
            float mscale = _yarnMscale;
            int isNeox = _isNeoxRope ? 1 : 0;

            void** pYarnArgs = stackalloc void*[9];
            pYarnArgs[0] = &dQ;
            pYarnArgs[1] = &dK;
            pYarnArgs[2] = &dInvFreq;
            pYarnArgs[3] = &nHeadsQ;
            pYarnArgs[4] = &nHeadsKv;
            pYarnArgs[5] = &headDim;
            pYarnArgs[6] = &pos;
            pYarnArgs[7] = &mscale;
            pYarnArgs[8] = &isNeox;

            CuDriver.Check(CuDriver.LaunchKernel(
                _fnRopeInvFreq,
                gridSize, 1, 1,
                blockSize, 1, 1,
                0, hStream,
                (IntPtr)pYarnArgs,
                IntPtr.Zero), "LaunchKernel(rope_inv_freq)");
            return;
        }

        float freqBase = _weights.RopeFreqBase;
        float freqScale = 1.0f;

        void** pArgs = stackalloc void*[8];
        pArgs[0] = &dQ;
        pArgs[1] = &dK;
        pArgs[2] = &nHeadsQ;
        pArgs[3] = &nHeadsKv;
        pArgs[4] = &headDim;
        pArgs[5] = &pos;
        pArgs[6] = &freqBase;
        pArgs[7] = &freqScale;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnRope,
            gridSize, 1, 1,
            blockSize, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(rope)");
    }

    private void LaunchRopeDpos(IntPtr dQ, IntPtr dK, IntPtr dPos, IntPtr hStream = default)
    {
        int halfDim = _headDim / 2;
        int totalHalf = (_nHeads + _nHeadsKv) * halfDim;
        uint blockSize = 256;
        uint gridSize = (uint)((totalHalf + (int)blockSize - 1) / (int)blockSize);

        int nHeadsQ = _nHeads;
        int nHeadsKv = _nHeadsKv;
        int headDim = _headDim;

        if (_dYarnInvFreq != IntPtr.Zero)
        {
            IntPtr dInvFreq = _dYarnInvFreq;
            float mscale = _yarnMscale;
            int isNeox = _isNeoxRope ? 1 : 0;

            void** pYarnArgs = stackalloc void*[9];
            pYarnArgs[0] = &dQ;
            pYarnArgs[1] = &dK;
            pYarnArgs[2] = &dInvFreq;
            pYarnArgs[3] = &nHeadsQ;
            pYarnArgs[4] = &nHeadsKv;
            pYarnArgs[5] = &headDim;
            pYarnArgs[6] = &dPos;
            pYarnArgs[7] = &mscale;
            pYarnArgs[8] = &isNeox;

            CuDriver.Check(CuDriver.LaunchKernel(
                _fnRopeInvFreqDpos,
                gridSize, 1, 1,
                blockSize, 1, 1,
                0, hStream,
                (IntPtr)pYarnArgs,
                IntPtr.Zero), "LaunchKernel(rope_inv_freq_dpos)");
            return;
        }

        float freqBase = _weights.RopeFreqBase;
        float freqScale = 1.0f;

        void** pArgs = stackalloc void*[8];
        pArgs[0] = &dQ;
        pArgs[1] = &dK;
        pArgs[2] = &nHeadsQ;
        pArgs[3] = &nHeadsKv;
        pArgs[4] = &headDim;
        pArgs[5] = &dPos;
        pArgs[6] = &freqBase;
        pArgs[7] = &freqScale;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnRopeDpos,
            gridSize, 1, 1,
            blockSize, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(rope_dpos)");
    }

    private void LaunchKvStore(int layer, int pos, IntPtr hStream = default)
    {
        uint blockSize = 256;
        uint gridSize;
        if (KvPrecision == KvCachePrecision.TurboQuant3)
        {
            blockSize = 128;
            gridSize = (uint)_nHeadsKv;
        }
        else if (KvPrecision == KvCachePrecision.Q4_0)
        {
            int blocksPerHead = (_headDim + 31) / 32;
            int totalBlocks = _nHeadsKv * blocksPerHead;
            gridSize = (uint)((totalBlocks + 7) / 8); // 8 warps per 256-thread block
        }
        else
        {
            int total = _nHeadsKv * _headDim;
            gridSize = (uint)((total + (int)blockSize - 1) / (int)blockSize);
        }

        IntPtr dKCache = _dKeyCache[layer];
        IntPtr dVCache = _dValCache[layer];
        int nHeadsKv = _nHeadsKv;
        int headDim = _headDim;
        int maxSeq = _maxSeqLen;
        IntPtr dK = _dK;
        IntPtr dV = _dV;

        void** pArgs = stackalloc void*[8];
        pArgs[0] = &dKCache;
        pArgs[1] = &dVCache;
        pArgs[2] = &dK;
        pArgs[3] = &dV;
        pArgs[4] = &nHeadsKv;
        pArgs[5] = &headDim;
        pArgs[6] = &maxSeq;
        pArgs[7] = &pos;

        IntPtr fnKv = KvPrecision switch
        {
            KvCachePrecision.Fp16 => _fnKvCacheStoreF16,
            KvCachePrecision.Fp8 => _fnKvCacheStoreFp8,
            KvCachePrecision.Q4_0 => _fnKvCacheStoreQ4_0,
            KvCachePrecision.TurboQuant3 => _fnKvCacheStoreTq3,
            KvCachePrecision.Q8_0 => throw new NotSupportedException("Contiguous GPU KV cache does not support Q8_0."),
            _ => _fnKvCacheStore
        };

        CuDriver.Check(CuDriver.LaunchKernel(
            fnKv,
            gridSize, 1, 1,
            blockSize, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(kv_cache_store)");
    }

    private void LaunchKvStoreDpos(int layer, IntPtr dPos, IntPtr hStream = default)
    {
        uint blockSize = 256;
        uint gridSize;
        if (KvPrecision == KvCachePrecision.TurboQuant3)
        {
            blockSize = 128;
            gridSize = (uint)_nHeadsKv;
        }
        else if (KvPrecision == KvCachePrecision.Q4_0)
        {
            int blocksPerHead = (_headDim + 31) / 32;
            int totalBlocks = _nHeadsKv * blocksPerHead;
            gridSize = (uint)((totalBlocks + 7) / 8);
        }
        else
        {
            int total = _nHeadsKv * _headDim;
            gridSize = (uint)((total + (int)blockSize - 1) / (int)blockSize);
        }

        IntPtr dKCache = _dKeyCache[layer];
        IntPtr dVCache = _dValCache[layer];
        int nHeadsKv = _nHeadsKv;
        int headDim = _headDim;
        int maxSeq = _maxSeqLen;
        IntPtr dK = _dK;
        IntPtr dV = _dV;

        void** pArgs = stackalloc void*[8];
        pArgs[0] = &dKCache;
        pArgs[1] = &dVCache;
        pArgs[2] = &dK;
        pArgs[3] = &dV;
        pArgs[4] = &nHeadsKv;
        pArgs[5] = &headDim;
        pArgs[6] = &maxSeq;
        pArgs[7] = &dPos;

        IntPtr fnKv = KvPrecision switch
        {
            KvCachePrecision.Fp16 => _fnKvCacheStoreF16Dpos,
            KvCachePrecision.Fp8 => _fnKvCacheStoreFp8Dpos,
            KvCachePrecision.Q4_0 => _fnKvCacheStoreQ4_0Dpos,
            KvCachePrecision.TurboQuant3 => _fnKvCacheStoreTq3Dpos,
            KvCachePrecision.Q8_0 => throw new NotSupportedException("Contiguous GPU KV cache does not support Q8_0."),
            _ => _fnKvCacheStoreDpos
        };

        CuDriver.Check(CuDriver.LaunchKernel(
            fnKv,
            gridSize, 1, 1,
            blockSize, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(kv_cache_store_dpos)");
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private uint GetAttentionBlockSize() => GetAttentionBlockSize(_headDim, _headDim);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static uint GetAttentionBlockSize(int headDim, int vHeadDim)
    {
        int maxDim = Math.Max(headDim, vHeadDim);
        return (uint)Math.Min(256, Math.Max(32, ((maxDim + 31) / 32) * 32));
    }

    private void LaunchAttention(int layer, int pos) => LaunchAttention(layer, pos, _dQ, _dAttnOut);

    private void LaunchAttention(int layer, int pos, IntPtr dQ, IntPtr dOut, IntPtr hStream = default)
    {
        var lw = _layerWeights[layer];
        uint gridSize = (uint)_nHeads;
        uint blockSize = (KvPrecision == KvCachePrecision.Fp16 && _headDim <= 128)
            ? 256u
            : GetAttentionBlockSize();

        IntPtr dKCache = _dKeyCache[layer];
        IntPtr dVCache = _dValCache[layer];
        int nHeadsQ = _nHeads;
        int nHeadsKv = _nHeadsKv;
        int headDim = _headDim;
        int maxSeq = _maxSeqLen;
        float attnScale = _attnScale;

        if (KvPrecision == KvCachePrecision.TurboQuant3)
        {
            IntPtr dSinks = lw.AttnSinksWeight;
            int slidingWindow = lw.SlidingWindow;
            void** pTqArgs = stackalloc void*[12];
            pTqArgs[0] = &dQ;
            pTqArgs[1] = &dKCache;
            pTqArgs[2] = &dVCache;
            pTqArgs[3] = &dOut;
            pTqArgs[4] = &dSinks;
            pTqArgs[5] = &nHeadsQ;
            pTqArgs[6] = &nHeadsKv;
            pTqArgs[7] = &headDim;
            pTqArgs[8] = &maxSeq;
            pTqArgs[9] = &pos;
            pTqArgs[10] = &slidingWindow;
            pTqArgs[11] = &attnScale;

            CuDriver.Check(CuDriver.LaunchKernel(
                _fnAttentionGqaTq3,
                gridSize, 1, 1,
                128u, 1, 1,
                0, hStream,
                (IntPtr)pTqArgs,
                IntPtr.Zero), "LaunchKernel(attention_gqa_tq3)");
            return;
        }

        if ((lw.AttnSinksWeight != IntPtr.Zero || lw.SlidingWindow > 0) && KvPrecision is KvCachePrecision.Fp32 or KvCachePrecision.Fp16)
        {
            IntPtr dSinks = lw.AttnSinksWeight;
            int slidingWindow = lw.SlidingWindow;
            void** pExtArgs = stackalloc void*[12];
            pExtArgs[0] = &dQ;
            pExtArgs[1] = &dKCache;
            pExtArgs[2] = &dVCache;
            pExtArgs[3] = &dOut;
            pExtArgs[4] = &dSinks;
            pExtArgs[5] = &nHeadsQ;
            pExtArgs[6] = &nHeadsKv;
            pExtArgs[7] = &headDim;
            pExtArgs[8] = &maxSeq;
            pExtArgs[9] = &pos;
            pExtArgs[10] = &slidingWindow;
            pExtArgs[11] = &attnScale;

            IntPtr fnExt = KvPrecision == KvCachePrecision.Fp16 ? _fnAttentionGqaF16Ext : _fnAttentionGqaExt;
            CuDriver.Check(CuDriver.LaunchKernel(
                fnExt,
                gridSize, 1, 1,
                blockSize, 1, 1,
                0, hStream,
                (IntPtr)pExtArgs,
                IntPtr.Zero), "LaunchKernel(attention_gqa_ext)");
            return;
        }

        IntPtr dScores = IntPtr.Zero;

        void** pArgs = stackalloc void*[11];
        pArgs[0] = &dQ;
        pArgs[1] = &dKCache;
        pArgs[2] = &dVCache;
        pArgs[3] = &dOut;
        pArgs[4] = &dScores;
        pArgs[5] = &nHeadsQ;
        pArgs[6] = &nHeadsKv;
        pArgs[7] = &headDim;
        pArgs[8] = &maxSeq;
        pArgs[9] = &pos;
        pArgs[10] = &attnScale;

        IntPtr fnAttn = KvPrecision switch
        {
            KvCachePrecision.Fp16 => _fnAttentionGqaF16,
            KvCachePrecision.Fp8 => _fnAttentionGqaFp8,
            KvCachePrecision.Q4_0 => _fnAttentionGqaQ4_0,
            KvCachePrecision.Q8_0 => throw new NotSupportedException("Contiguous GPU KV cache does not support Q8_0."),
            _ => _fnAttentionGqa
        };

        CuDriver.Check(CuDriver.LaunchKernel(
            fnAttn,
            gridSize, 1, 1,
            blockSize, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(attention_gqa)");
    }

    private void LaunchAttentionDpos(int layer, IntPtr dPos, IntPtr hStream = default)
    {
        var lw = _layerWeights[layer];
        uint gridSize = (uint)_nHeads;
        uint blockSize = (KvPrecision == KvCachePrecision.Fp16 && _headDim <= 128)
            ? 256u
            : GetAttentionBlockSize();

        IntPtr dQ = _dQ;
        IntPtr dKCache = _dKeyCache[layer];
        IntPtr dVCache = _dValCache[layer];
        IntPtr dOut = _dAttnOut;
        int nHeadsQ = _nHeads;
        int nHeadsKv = _nHeadsKv;
        int headDim = _headDim;
        int maxSeq = _maxSeqLen;
        float attnScale = _attnScale;

        if (KvPrecision == KvCachePrecision.TurboQuant3)
        {
            IntPtr dSinks = lw.AttnSinksWeight;
            int slidingWindow = lw.SlidingWindow;
            void** pTqArgs = stackalloc void*[12];
            pTqArgs[0] = &dQ;
            pTqArgs[1] = &dKCache;
            pTqArgs[2] = &dVCache;
            pTqArgs[3] = &dOut;
            pTqArgs[4] = &dSinks;
            pTqArgs[5] = &nHeadsQ;
            pTqArgs[6] = &nHeadsKv;
            pTqArgs[7] = &headDim;
            pTqArgs[8] = &maxSeq;
            pTqArgs[9] = &dPos;
            pTqArgs[10] = &slidingWindow;
            pTqArgs[11] = &attnScale;

            CuDriver.Check(CuDriver.LaunchKernel(
                _fnAttentionGqaTq3Dpos,
                gridSize, 1, 1,
                128u, 1, 1,
                0, hStream,
                (IntPtr)pTqArgs,
                IntPtr.Zero), "LaunchKernel(attention_gqa_tq3_dpos)");
            return;
        }

        if ((lw.AttnSinksWeight != IntPtr.Zero || lw.SlidingWindow > 0) && KvPrecision is KvCachePrecision.Fp32 or KvCachePrecision.Fp16)
        {
            IntPtr dSinks = lw.AttnSinksWeight;
            int slidingWindow = lw.SlidingWindow;
            void** pExtArgs = stackalloc void*[12];
            pExtArgs[0] = &dQ;
            pExtArgs[1] = &dKCache;
            pExtArgs[2] = &dVCache;
            pExtArgs[3] = &dOut;
            pExtArgs[4] = &dSinks;
            pExtArgs[5] = &nHeadsQ;
            pExtArgs[6] = &nHeadsKv;
            pExtArgs[7] = &headDim;
            pExtArgs[8] = &maxSeq;
            pExtArgs[9] = &dPos;
            pExtArgs[10] = &slidingWindow;
            pExtArgs[11] = &attnScale;

            IntPtr fnExt = KvPrecision == KvCachePrecision.Fp16 ? _fnAttentionGqaF16ExtDpos : _fnAttentionGqaExtDpos;
            CuDriver.Check(CuDriver.LaunchKernel(
                fnExt,
                gridSize, 1, 1,
                blockSize, 1, 1,
                0, hStream,
                (IntPtr)pExtArgs,
                IntPtr.Zero), "LaunchKernel(attention_gqa_ext_dpos)");
            return;
        }

        IntPtr dScores = IntPtr.Zero;

        void** pArgs = stackalloc void*[11];
        pArgs[0] = &dQ;
        pArgs[1] = &dKCache;
        pArgs[2] = &dVCache;
        pArgs[3] = &dOut;
        pArgs[4] = &dScores;
        pArgs[5] = &nHeadsQ;
        pArgs[6] = &nHeadsKv;
        pArgs[7] = &headDim;
        pArgs[8] = &maxSeq;
        pArgs[9] = &dPos;
        pArgs[10] = &attnScale;

        IntPtr fnAttn = KvPrecision switch
        {
            KvCachePrecision.Fp16 => _fnAttentionGqaF16Dpos,
            KvCachePrecision.Fp8 => _fnAttentionGqaFp8Dpos,
            KvCachePrecision.Q4_0 => _fnAttentionGqaQ4_0Dpos,
            KvCachePrecision.Q8_0 => throw new NotSupportedException("Contiguous GPU KV cache does not support Q8_0."),
            _ => _fnAttentionGqaDpos
        };

        CuDriver.Check(CuDriver.LaunchKernel(
            fnAttn,
            gridSize, 1, 1,
            blockSize, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(attention_gqa_dpos)");
    }

    private void LaunchAttentionBatch(int layer, int chunkStartPos, int batchSize)
    {
        var lw = _layerWeights[layer];
        IntPtr dQ = _dQBatch;
        IntPtr dKCache = _dKeyCache[layer];
        IntPtr dVCache = _dValCache[layer];
        IntPtr dOut = _dAttnOutBatch;
        int nHeadsQ = _nHeads;
        int nHeadsKv = _nHeadsKv;
        int headDim = _headDim;
        int maxSeq = _maxSeqLen;
        float attnScale = _attnScale;

        if (KvPrecision == KvCachePrecision.TurboQuant3)
        {
            IntPtr dSinks = lw.AttnSinksWeight;
            int slidingWindow = lw.SlidingWindow;
            void** pTqArgs = stackalloc void*[13];
            pTqArgs[0] = &dQ;
            pTqArgs[1] = &dKCache;
            pTqArgs[2] = &dVCache;
            pTqArgs[3] = &dOut;
            pTqArgs[4] = &dSinks;
            pTqArgs[5] = &nHeadsQ;
            pTqArgs[6] = &nHeadsKv;
            pTqArgs[7] = &headDim;
            pTqArgs[8] = &maxSeq;
            pTqArgs[9] = &chunkStartPos;
            pTqArgs[10] = &batchSize;
            pTqArgs[11] = &slidingWindow;
            pTqArgs[12] = &attnScale;

            CuDriver.Check(CuDriver.LaunchKernel(
                _fnAttentionGqaBatchTq3,
                (uint)_nHeads, (uint)batchSize, 1,
                128u, 1, 1,
                0, IntPtr.Zero,
                (IntPtr)pTqArgs,
                IntPtr.Zero), "LaunchKernel(attention_gqa_batch_tq3)");
            return;
        }

        if ((lw.AttnSinksWeight != IntPtr.Zero || lw.SlidingWindow > 0) && KvPrecision is KvCachePrecision.Fp32 or KvCachePrecision.Fp16)
        {
            IntPtr dSinks = lw.AttnSinksWeight;
            int slidingWindow = lw.SlidingWindow;
            uint extGridX = (uint)_nHeads;
            uint extGridY = (uint)batchSize;
            uint extBlock = GetAttentionBlockSize();

            void** pExtArgs = stackalloc void*[13];
            pExtArgs[0] = &dQ;
            pExtArgs[1] = &dKCache;
            pExtArgs[2] = &dVCache;
            pExtArgs[3] = &dOut;
            pExtArgs[4] = &dSinks;
            pExtArgs[5] = &nHeadsQ;
            pExtArgs[6] = &nHeadsKv;
            pExtArgs[7] = &headDim;
            pExtArgs[8] = &maxSeq;
            pExtArgs[9] = &chunkStartPos;
            pExtArgs[10] = &batchSize;
            pExtArgs[11] = &slidingWindow;
            pExtArgs[12] = &attnScale;

            IntPtr fnExtBatch = KvPrecision == KvCachePrecision.Fp16 ? _fnAttentionGqaBatchF16Ext : _fnAttentionGqaBatchExt;
            CuDriver.Check(CuDriver.LaunchKernel(
                fnExtBatch,
                extGridX, extGridY, 1,
                extBlock, 1, 1,
                0, IntPtr.Zero,
                (IntPtr)pExtArgs,
                IntPtr.Zero), "LaunchKernel(attention_gqa_batch_ext)");
            return;
        }

        IntPtr dScores = IntPtr.Zero;

        void** pArgs = stackalloc void*[12];
        pArgs[0] = &dQ;
        pArgs[1] = &dKCache;
        pArgs[2] = &dVCache;
        pArgs[3] = &dOut;
        pArgs[4] = &dScores;
        pArgs[5] = &nHeadsQ;
        pArgs[6] = &nHeadsKv;
        pArgs[7] = &headDim;
        pArgs[8] = &maxSeq;
        pArgs[9] = &chunkStartPos;
        pArgs[10] = &batchSize;
        pArgs[11] = &attnScale;

        if (CanUseSage2Prefill(chunkStartPos, batchSize, lw.AttnSinksWeight, lw.SlidingWindow))
        {
            LaunchSageAttention2PrefillBatch(batchSize);
            return;
        }

        if (_useFlashAttnMma && KvPrecision == KvCachePrecision.Fp16 && _headDim == 128 && batchSize >= 32)
        {
            uint mmaGridX = (uint)_nHeads;
            uint mmaGridY = (uint)((batchSize + 63) / 64);
            void** pMmaArgs = stackalloc void*[11];
            pMmaArgs[0] = &dQ;
            pMmaArgs[1] = &dKCache;
            pMmaArgs[2] = &dVCache;
            pMmaArgs[3] = &dOut;
            pMmaArgs[4] = &nHeadsQ;
            pMmaArgs[5] = &nHeadsKv;
            pMmaArgs[6] = &headDim;
            pMmaArgs[7] = &maxSeq;
            pMmaArgs[8] = &chunkStartPos;
            pMmaArgs[9] = &batchSize;
            pMmaArgs[10] = &attnScale;
            CuDriver.Check(CuDriver.LaunchKernel(
                _fnAttentionGqaBatchF16Mma,
                mmaGridX, mmaGridY, 1,
                128, 1, 1,
                0, IntPtr.Zero,
                (IntPtr)pMmaArgs,
                IntPtr.Zero), "LaunchKernel(attention_gqa_batch_f16_mma)");
            return;
        }

        if (_useFlashAttnPrefill && KvPrecision == KvCachePrecision.Fp16 && _headDim <= 128 && batchSize >= 8)
        {
            uint flashGridX = (uint)_nHeads;
            uint flashGridY = (uint)((batchSize + 7) / 8);
            CuDriver.Check(CuDriver.LaunchKernel(
                _fnAttentionGqaBatchF16Flash,
                flashGridX, flashGridY, 1,
                256, 1, 1,
                0, IntPtr.Zero,
                (IntPtr)pArgs,
                IntPtr.Zero), "LaunchKernel(attention_gqa_batch_f16_flash)");
            return;
        }

        uint gridX = (uint)_nHeads;
        uint gridY = (uint)batchSize;
        uint blockSize = GetAttentionBlockSize();

        IntPtr fnAttnBatch = KvPrecision switch
        {
            KvCachePrecision.Fp16 => _fnAttentionGqaBatchF16,
            KvCachePrecision.Fp8 => _fnAttentionGqaBatchFp8,
            KvCachePrecision.Q4_0 => _fnAttentionGqaBatchQ4_0,
            KvCachePrecision.Q8_0 => throw new NotSupportedException("Contiguous GPU KV cache does not support Q8_0."),
            _ => _fnAttentionGqaBatch
        };

        CuDriver.Check(CuDriver.LaunchKernel(
            fnAttnBatch,
            gridX, gridY, 1,
            blockSize, 1, 1,
            0, IntPtr.Zero,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(attention_gqa_batch)");
    }

    private static void UploadModuleGlobalUlongArray(IntPtr module, string symbolName, ulong[] values)
    {
        CuDriver.Check(CuDriver.ModuleGetGlobal(out IntPtr dPtr, out nuint bytes, module, symbolName), $"ModuleGetGlobal({symbolName})");
        nuint expectedBytes = (nuint)values.Length * sizeof(ulong);
        if (bytes < expectedBytes)
            throw new InvalidOperationException($"CUDA device global '{symbolName}' size ({bytes}) is smaller than required ({expectedBytes}).");

        fixed (ulong* pValues = values)
        {
            CuDriver.Check(CuDriver.MemcpyHtoD(dPtr, (IntPtr)pValues, expectedBytes), $"MemcpyHtoD({symbolName})");
        }
    }

    private void LaunchGemv(
        GgufType type,
        IntPtr dY,
        IntPtr dX,
        IntPtr dW,
        int kCols,
        int mRows,
        IntPtr dBias = default,
        IntPtr dResidual = default,
        IntPtr hStream = default)
    {
        IntPtr fn = type switch
        {
            GgufType.Q4_K => _fnGemvQ4K,
            GgufType.Q5_K => _fnGemvQ5K,
            GgufType.Q3_K => _fnGemvQ3K,
            GgufType.Q6_K => _fnGemvQ6K,
            GgufType.Q8_0 => _fnGemvQ8_0,
            GgufType.Q2_K => _fnGemvQ2_K,
            GgufType.Q4_0 => _fnGemvQ4_0,
            GgufType.Q5_0 => _fnGemvQ5_0,
            GgufType.IQ2_XXS => _fnGemvIQ2_XXS,
            GgufType.IQ2_XS => _fnGemvIQ2_XS,
            GgufType.IQ2_S => _fnGemvIQ2_S,
            GgufType.IQ3_XXS => _fnGemvIQ3_XXS,
            GgufType.IQ3_S => _fnGemvIQ3_S,
            GgufType.IQ4_NL => _fnGemvIQ4_NL,
            GgufType.IQ4_XS => _fnGemvIQ4_XS,
            GgufType.MXFP4 => _fnGemvMXFP4,
            GgufType.F16 => _fnGemvF16,
            GgufType.BF16 => _fnGemvBf16,
            GgufType.F32 => _fnGemvFp32,
            _ => throw new NotSupportedException($"GPU GEMV does not support type {type}")
        };

        uint blockSize = 128;
        uint numWarps = 4;
        uint gridSize = (uint)((mRows + (int)numWarps - 1) / (int)numWarps);

        void** pArgs = stackalloc void*[7];
        pArgs[0] = &dY;
        pArgs[1] = &dX;
        pArgs[2] = &dW;
        pArgs[3] = &kCols;
        pArgs[4] = &mRows;
        pArgs[5] = &dBias;
        pArgs[6] = &dResidual;

        CuDriver.Check(CuDriver.LaunchKernel(
            fn,
            gridSize, 1, 1,
            blockSize, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(gemv)");
    }

    private void LaunchSwigluFused(IntPtr dDst, IntPtr dX, IntPtr dWGate, IntPtr dWUp, int kCols, int mRows, IntPtr hStream = default)
    {
        uint blockSize = 128;
        uint numWarps = 4;
        uint gridSize = (uint)((mRows + (int)numWarps - 1) / (int)numWarps);

        void** pArgs = stackalloc void*[6];
        pArgs[0] = &dDst;
        pArgs[1] = &dX;
        pArgs[2] = &dWGate;
        pArgs[3] = &dWUp;
        pArgs[4] = &kCols;
        pArgs[5] = &mRows;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnSwigluFused,
            gridSize, 1, 1,
            blockSize, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(gemv_q4_k_swiglu_fused)");
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private bool CanUseQ8Gemv(GgufType type, int kCols)
    {
        if (!_useQ8Gemv) return false;
        return type switch
        {
            GgufType.Q4_K or GgufType.Q5_K or GgufType.Q6_K => (kCols & 255) == 0,
            GgufType.Q8_0 or GgufType.MXFP4 => (kCols & 31) == 0,
            _ => false
        };
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private bool CanUseMmaQ8(GgufType type, int kCols, int batchSize)
    {
        if (!_useMmaQ8 || batchSize < 16) return false;
        return type switch
        {
            GgufType.Q4_K or GgufType.Q5_K or GgufType.Q6_K => (kCols & 255) == 0,
            GgufType.Q8_0 => (kCols & 31) == 0,
            _ => false
        };
    }

    private void LaunchQuantQ8_1Batch(IntPtr dX, int kCols, int batchSize, IntPtr hStream = default)
    {
        uint blockSize = 256;
        uint gridX = (uint)(((kCols >> 5) + 31) / 32);
        IntPtr dQ = _dBatchQ8Q;
        IntPtr dDS = _dBatchQ8DS;

        void** pArgs = stackalloc void*[5];
        pArgs[0] = &dX;
        pArgs[1] = &dQ;
        pArgs[2] = &dDS;
        pArgs[3] = &kCols;
        pArgs[4] = &batchSize;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnQuantQ8_1Batch,
            gridX, (uint)batchSize, 1,
            blockSize, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(quantize_q8_1_batch)");
    }

    private void LaunchGemmMmaQ8(
        GgufType type,
        IntPtr dY,
        IntPtr dW,
        int kCols,
        int mRows,
        int batchSize,
        IntPtr dBias = default,
        IntPtr dResidual = default,
        IntPtr hStream = default)
    {
        IntPtr fn = type switch
        {
            GgufType.Q4_K => _fnGemmQ4KMmaQ8,
            GgufType.Q5_K => _fnGemmQ5KMmaQ8,
            GgufType.Q6_K => _fnGemmQ6KMmaQ8,
            GgufType.Q8_0 => _fnGemmQ8_0MmaQ8,
            _ => throw new NotSupportedException($"GPU Q8 MMA GEMM does not support type {type}")
        };

        uint mmaGridX = (uint)((mRows + 127) / 128);
        uint mmaGridY = (uint)((batchSize + 63) / 64);
        IntPtr dQ = _dBatchQ8Q;
        IntPtr dDS = _dBatchQ8DS;

        void** pArgs = stackalloc void*[9];
        pArgs[0] = &dY;
        pArgs[1] = &dQ;
        pArgs[2] = &dDS;
        pArgs[3] = &dW;
        pArgs[4] = &kCols;
        pArgs[5] = &mRows;
        pArgs[6] = &batchSize;
        pArgs[7] = &dBias;
        pArgs[8] = &dResidual;

        CuDriver.Check(CuDriver.LaunchKernel(
            fn,
            mmaGridX, mmaGridY, 1,
            256, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(gemm_mma_q8)");
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private bool CanUseMmaQ8K(GgufType type, int kCols, int batchSize)
    {
        if (!_useMmaQ8K || batchSize < 16 || (kCols & 255) != 0) return false;
        return type is GgufType.Q4_K or GgufType.Q5_K or GgufType.Q6_K;
    }

    private void LaunchQuantQ8_KBatch(IntPtr dX, int kCols, int batchSize, IntPtr hStream = default)
    {
        uint blockSize = 256;
        uint gridX = (uint)(kCols >> 8);
        IntPtr dQ = _dBatchQ8Q;
        IntPtr dD = _dBatchQ8KD;
        IntPtr dBsum = _dBatchQ8KBsum;

        void** pArgs = stackalloc void*[6];
        pArgs[0] = &dX;
        pArgs[1] = &dQ;
        pArgs[2] = &dD;
        pArgs[3] = &dBsum;
        pArgs[4] = &kCols;
        pArgs[5] = &batchSize;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnQuantQ8_KBatch,
            gridX, (uint)batchSize, 1,
            blockSize, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(quantize_q8_k_batch)");
    }

    private void LaunchGemmMmaQ8K(
        GgufType type,
        IntPtr dY,
        IntPtr dW,
        int kCols,
        int mRows,
        int batchSize,
        IntPtr dBias = default,
        IntPtr dResidual = default,
        IntPtr hStream = default)
    {
        uint mmaGridX = (uint)((mRows + 127) / 128);
        uint mmaGridY = (uint)((batchSize + 63) / 64);
        IntPtr dQ = _dBatchQ8Q;
        IntPtr dD = _dBatchQ8KD;
        IntPtr dBsum = _dBatchQ8KBsum;

        if (type == GgufType.Q6_K)
        {
            void** pArgs6 = stackalloc void*[9];
            pArgs6[0] = &dY;
            pArgs6[1] = &dQ;
            pArgs6[2] = &dD;
            pArgs6[3] = &dW;
            pArgs6[4] = &kCols;
            pArgs6[5] = &mRows;
            pArgs6[6] = &batchSize;
            pArgs6[7] = &dBias;
            pArgs6[8] = &dResidual;

            CuDriver.Check(CuDriver.LaunchKernel(
                _fnGemmQ6KMmaQ8K,
                mmaGridX, mmaGridY, 1,
                256, 1, 1,
                33280, hStream,
                (IntPtr)pArgs6,
                IntPtr.Zero), "LaunchKernel(gemm_q6_k_mma_q8k)");
            return;
        }

        IntPtr fn = type switch
        {
            GgufType.Q4_K => _fnGemmQ4KMmaQ8K,
            GgufType.Q5_K => _fnGemmQ5KMmaQ8K,
            _ => throw new NotSupportedException($"GPU Q8_K MMA GEMM does not support type {type}")
        };

        void** pArgs = stackalloc void*[10];
        pArgs[0] = &dY;
        pArgs[1] = &dQ;
        pArgs[2] = &dD;
        pArgs[3] = &dBsum;
        pArgs[4] = &dW;
        pArgs[5] = &kCols;
        pArgs[6] = &mRows;
        pArgs[7] = &batchSize;
        pArgs[8] = &dBias;
        pArgs[9] = &dResidual;

        CuDriver.Check(CuDriver.LaunchKernel(
            fn,
            mmaGridX, mmaGridY, 1,
            256, 1, 1,
            36352, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(gemm_mma_q8k)");
    }

    private void LaunchRmsNormQ8_KBatch(IntPtr dX, IntPtr dWeight, IntPtr dDstOrZero, int kCols, float eps, int batchSize, IntPtr hStream = default)
    {
        IntPtr dQ = _dBatchQ8Q;
        IntPtr dD = _dBatchQ8KD;
        IntPtr dBsum = _dBatchQ8KBsum;

        void** pArgs = stackalloc void*[9];
        pArgs[0] = &dX;
        pArgs[1] = &dWeight;
        pArgs[2] = &dDstOrZero;
        pArgs[3] = &dQ;
        pArgs[4] = &dD;
        pArgs[5] = &dBsum;
        pArgs[6] = &kCols;
        pArgs[7] = &eps;
        pArgs[8] = &batchSize;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnRmsNormQ8_KBatch,
            (uint)batchSize, 1, 1,
            256, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(rms_norm_q8_k_batch)");
    }

    private void LaunchSwigluQ8_KBatch(IntPtr dGate, IntPtr dUp, IntPtr dDstF32OrZero, int kCols, int batchSize, IntPtr hStream = default)
    {
        uint gridX = (uint)(kCols >> 8);
        IntPtr dQ = _dBatchQ8Q;
        IntPtr dD = _dBatchQ8KD;
        IntPtr dBsum = _dBatchQ8KBsum;

        void** pArgs = stackalloc void*[8];
        pArgs[0] = &dGate;
        pArgs[1] = &dUp;
        pArgs[2] = &dDstF32OrZero;
        pArgs[3] = &dQ;
        pArgs[4] = &dD;
        pArgs[5] = &dBsum;
        pArgs[6] = &kCols;
        pArgs[7] = &batchSize;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnSwigluQ8_KBatch,
            gridX, (uint)batchSize, 1,
            256, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(swiglu_q8_k_batch)");
    }

    private void LaunchQkvFusedQ8(GpuLayerWeights lw, int qDim, int kvDim, IntPtr hStream = default, bool mixedV6K = false)
    {
        int totalRows = qDim + 2 * kvDim;
        uint blockSize = 128;
        uint gridSize = (uint)((totalRows + 3) / 4);
        IntPtr dQ = _dQ8Q;
        IntPtr dDS = _dQ8DS;
        IntPtr dYq = _dQ, dYk = _dK, dYv = _dV;
        IntPtr wQ = lw.QWeight, wK = lw.KWeight, wV = lw.VWeight;
        IntPtr bQ = lw.QBias, bK = lw.KBias, bV = lw.VBias;
        int kCols = _dim;

        void** pArgs = stackalloc void*[14];
        pArgs[0] = &dYq;
        pArgs[1] = &dYk;
        pArgs[2] = &dYv;
        pArgs[3] = &dQ;
        pArgs[4] = &dDS;
        pArgs[5] = &wQ;
        pArgs[6] = &wK;
        pArgs[7] = &wV;
        pArgs[8] = &bQ;
        pArgs[9] = &bK;
        pArgs[10] = &bV;
        pArgs[11] = &kCols;
        pArgs[12] = &qDim;
        pArgs[13] = &kvDim;

        IntPtr fn = mixedV6K ? _fnGemvQkvQ4KQ6KQ8 : _fnGemvQkvQ4KQ8;
        CuDriver.Check(CuDriver.LaunchKernel(
            fn,
            gridSize, 1, 1,
            blockSize, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(gemv_qkv_q8)");
    }

    private void LaunchQkvFusedQ8_0(GpuLayerWeights lw, int qDim, int kvDim, IntPtr hStream = default)
    {
        int totalRows = qDim + 2 * kvDim;
        uint blockSize = 128;
        uint gridSize = (uint)((totalRows + 3) / 4);
        IntPtr dQ = _dQ8Q;
        IntPtr dDS = _dQ8DS;
        IntPtr dYq = _dQ, dYk = _dK, dYv = _dV;
        IntPtr wQ = lw.QWeight, wK = lw.KWeight, wV = lw.VWeight;
        IntPtr bQ = lw.QBias, bK = lw.KBias, bV = lw.VBias;
        int kCols = _dim;

        void** pArgs = stackalloc void*[14];
        pArgs[0] = &dYq;
        pArgs[1] = &dYk;
        pArgs[2] = &dYv;
        pArgs[3] = &dQ;
        pArgs[4] = &dDS;
        pArgs[5] = &wQ;
        pArgs[6] = &wK;
        pArgs[7] = &wV;
        pArgs[8] = &bQ;
        pArgs[9] = &bK;
        pArgs[10] = &bV;
        pArgs[11] = &kCols;
        pArgs[12] = &qDim;
        pArgs[13] = &kvDim;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnGemvQkvQ8_0Q8,
            gridSize, 1, 1,
            blockSize, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(gemv_qkv_q8_0_q8)");
    }

    private void LaunchQuantQ8_1(IntPtr dX, int kCols, IntPtr hStream = default)
    {
        uint blockSize = 256;
        uint gridSize = (uint)(((kCols >> 5) + 31) / 32);
        IntPtr dQ = _dQ8Q;
        IntPtr dDS = _dQ8DS;

        void** pArgs = stackalloc void*[4];
        pArgs[0] = &dX;
        pArgs[1] = &dQ;
        pArgs[2] = &dDS;
        pArgs[3] = &kCols;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnQuantQ8_1,
            gridSize, 1, 1,
            blockSize, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(quantize_q8_1_vec)");
    }

    private void LaunchRmsNormQ8_1(IntPtr dX, IntPtr dWeight, IntPtr dDst, int size, float eps, IntPtr hStream = default)
    {
        uint blockSize = 256;
        uint gridSize = 1;
        IntPtr dQ = _dQ8Q;
        IntPtr dDS = _dQ8DS;

        void** pArgs = stackalloc void*[7];
        pArgs[0] = &dX;
        pArgs[1] = &dWeight;
        pArgs[2] = &dDst;
        pArgs[3] = &dQ;
        pArgs[4] = &dDS;
        pArgs[5] = &size;
        pArgs[6] = &eps;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnRmsNormQ8_1,
            gridSize, 1, 1,
            blockSize, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(rms_norm_q8_1_kernel)");
    }

    private void LaunchGemvQ8(
        GgufType type,
        IntPtr dY,
        IntPtr dW,
        int kCols,
        int mRows,
        IntPtr dBias = default,
        IntPtr dResidual = default,
        IntPtr hStream = default)
    {
        IntPtr fn;
        uint rowsPerBlock;
        if (_useGemv2r && type == GgufType.Q6_K && mRows >= 32768)
        {
            fn = _fnGemvQ6KQ8_2r;
            rowsPerBlock = 8; // 4 warps/block x 2 rows/warp (faster on large LM Head)
        }
        else
        {
            fn = type switch
            {
                GgufType.Q4_K => _fnGemvQ4KQ8,
                GgufType.Q5_K => _fnGemvQ5KQ8,
                GgufType.Q6_K => _fnGemvQ6KQ8,
                GgufType.Q8_0 => _fnGemvQ8_0Q8,
                GgufType.MXFP4 => _fnGemvMXFP4Q8,
                _ => throw new NotSupportedException($"GPU Q8 GEMV does not support type {type}")
            };
            rowsPerBlock = 4; // 4 warps/block x 1 row/warp
        }

        uint blockSize = 128;
        uint gridSize = (uint)((mRows + (int)rowsPerBlock - 1) / (int)rowsPerBlock);
        IntPtr dQ = _dQ8Q;
        IntPtr dDS = _dQ8DS;

        void** pArgs = stackalloc void*[8];
        pArgs[0] = &dY;
        pArgs[1] = &dQ;
        pArgs[2] = &dDS;
        pArgs[3] = &dW;
        pArgs[4] = &kCols;
        pArgs[5] = &mRows;
        pArgs[6] = &dBias;
        pArgs[7] = &dResidual;

        CuDriver.Check(CuDriver.LaunchKernel(
            fn,
            gridSize, 1, 1,
            blockSize, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(gemv_q8)");
    }

    private void LaunchSwigluFusedQ8(IntPtr dDst, IntPtr dWGate, IntPtr dWUp, int kCols, int mRows, IntPtr hStream = default)
    {
        uint blockSize = 128;
        uint rowsPerBlock = 4; // 4 warps/block x 1 row/warp
        uint gridSize = (uint)((mRows + (int)rowsPerBlock - 1) / (int)rowsPerBlock);
        IntPtr dQ = _dQ8Q;
        IntPtr dDS = _dQ8DS;

        void** pArgs = stackalloc void*[7];
        pArgs[0] = &dDst;
        pArgs[1] = &dQ;
        pArgs[2] = &dDS;
        pArgs[3] = &dWGate;
        pArgs[4] = &dWUp;
        pArgs[5] = &kCols;
        pArgs[6] = &mRows;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnGemvQ4KQ8Swiglu,
            gridSize, 1, 1,
            blockSize, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(gemv_q4_k_q8_swiglu)");
    }

    private void LaunchGemvQ4KWeightedAddQ8(
        IntPtr dResidual,
        IntPtr dW,
        IntPtr dBias,
        int kCols,
        int mRows,
        float weight,
        IntPtr hStream = default)
    {
        uint blockSize = 128;
        uint rowsPerBlock = 4;
        uint gridSize = (uint)((mRows + (int)rowsPerBlock - 1) / (int)rowsPerBlock);
        IntPtr dQ = _dQ8Q;
        IntPtr dDS = _dQ8DS;

        void** pArgs = stackalloc void*[8];
        pArgs[0] = &dResidual;
        pArgs[1] = &dQ;
        pArgs[2] = &dDS;
        pArgs[3] = &dW;
        pArgs[4] = &dBias;
        pArgs[5] = &kCols;
        pArgs[6] = &mRows;
        pArgs[7] = &weight;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnGemvQ4KQ8WeightedAdd,
            gridSize, 1, 1,
            blockSize, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(gemv_q4_k_q8_weighted_add)");
    }

    private void LaunchLinearSingle(
        GgufType type,
        IntPtr dY,
        IntPtr dX,
        IntPtr dW,
        int kCols,
        int mRows,
        IntPtr dBias = default,
        IntPtr dResidual = default,
        IntPtr hStream = default)
    {
        if (CanUseQ8Gemv(type, kCols))
        {
            LaunchQuantQ8_1(dX, kCols, hStream);
            LaunchGemvQ8(type, dY, dW, kCols, mRows, dBias, dResidual, hStream);
        }
        else
        {
            LaunchGemv(type, dY, dX, dW, kCols, mRows, dBias, dResidual, hStream);
        }
    }

    private void LaunchRmsNorm(IntPtr dX, IntPtr dWeight, IntPtr dDst, int size, float eps, IntPtr hStream = default)
    {
        uint blockSize = 256;
        uint gridSize = 1;

        void** pArgs = stackalloc void*[5];
        pArgs[0] = &dX;
        pArgs[1] = &dWeight;
        pArgs[2] = &dDst;
        pArgs[3] = &size;
        pArgs[4] = &eps;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnRmsNorm,
            gridSize, 1, 1,
            blockSize, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(rms_norm)");
    }

    private void LaunchSwiglu(IntPtr dGate, IntPtr dUp, IntPtr dDst, int size, IntPtr hStream = default)
    {
        uint blockSize = 256;
        uint gridSize = (uint)((size + (int)blockSize - 1) / (int)blockSize);

        void** pArgs = stackalloc void*[4];
        pArgs[0] = &dGate;
        pArgs[1] = &dUp;
        pArgs[2] = &dDst;
        pArgs[3] = &size;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnSwiglu,
            gridSize, 1, 1,
            blockSize, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(swiglu)");
    }

    private void LaunchAddBias(IntPtr dY, IntPtr dBias, int size, IntPtr hStream = default)
    {
        uint blockSize = 256;
        uint gridSize = (uint)((size + (int)blockSize - 1) / (int)blockSize);

        void** pArgs = stackalloc void*[3];
        pArgs[0] = &dY;
        pArgs[1] = &dBias;
        pArgs[2] = &size;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnAddBias,
            gridSize, 1, 1,
            blockSize, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(add_bias)");
    }

    private void LaunchVecAdd(IntPtr dA, IntPtr dB, int size, IntPtr hStream = default)
    {
        uint blockSize = 256;
        uint gridSize = (uint)((size + (int)blockSize - 1) / (int)blockSize);

        void** pArgs = stackalloc void*[3];
        pArgs[0] = &dA;
        pArgs[1] = &dB;
        pArgs[2] = &size;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnVecAdd,
            gridSize, 1, 1,
            blockSize, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(vec_add)");
    }

    private void LaunchVecAddWeighted(IntPtr dA, IntPtr dB, float weight, int size, IntPtr hStream = default)
    {
        uint blockSize = 256;
        uint gridSize = (uint)((size + (int)blockSize - 1) / (int)blockSize);

        void** pArgs = stackalloc void*[4];
        pArgs[0] = &dA;
        pArgs[1] = &dB;
        pArgs[2] = &weight;
        pArgs[3] = &size;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnVecAddWeighted,
            gridSize, 1, 1,
            blockSize, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(vec_add_weighted)");
    }

    private void LaunchVecScale(IntPtr dX, float scale, int size, IntPtr hStream = default)
    {
        uint blockSize = 256;
        uint gridSize = (uint)((size + (int)blockSize - 1) / (int)blockSize);

        void** pArgs = stackalloc void*[3];
        pArgs[0] = &dX;
        pArgs[1] = &scale;
        pArgs[2] = &size;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnVecScale,
            gridSize, 1, 1,
            blockSize, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(vec_scale)");
    }

    private bool EnsureTmpF16Buffers(int maxWeightElems, int maxActElems)
    {
        if (!_useDequantF16Mma || _tmpF16Disabled) return false;
        nuint needW = checked((nuint)maxWeightElems * 2);
        nuint needX = checked((nuint)maxActElems * 2);
        if (needW <= _tmpWF16Bytes && needX <= _tmpXF16Bytes) return true;

        nuint addW = needW > _tmpWF16Bytes ? needW - _tmpWF16Bytes : 0;
        nuint addX = needX > _tmpXF16Bytes ? needX - _tmpXF16Bytes : 0;
        var (freeBytes, _) = _gpu.GetMemoryInfo();
        if (freeBytes < (ulong)(addW + addX) + 256UL * 1024 * 1024)
        {
            _tmpF16Disabled = true;
            return false;
        }

        if (needW > _tmpWF16Bytes)
        {
            if (_dTmpWF16 != IntPtr.Zero)
            {
                CuDriver.CtxSynchronize();
                _gpu.FreeDevice(_dTmpWF16);
                _dTmpWF16 = IntPtr.Zero;
                _tmpWF16Bytes = 0;
            }
            _dTmpWF16 = _gpu.AllocateDevice(needW);
            _tmpWF16Bytes = needW;
        }

        if (needX > _tmpXF16Bytes)
        {
            if (_dTmpXF16 != IntPtr.Zero)
            {
                CuDriver.CtxSynchronize();
                _gpu.FreeDevice(_dTmpXF16);
                _dTmpXF16 = IntPtr.Zero;
                _tmpXF16Bytes = 0;
            }
            _dTmpXF16 = _gpu.AllocateDevice(needX);
            _tmpXF16Bytes = needX;
        }

        return true;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private bool CanUseDequantF16Mma(GgufType type, int kCols, int mRows, int batchSize, IntPtr hStream = default)
    {
        if (!_useDequantF16Mma || _tmpF16Disabled || hStream != IntPtr.Zero || batchSize < 64 || (kCols & 31) != 0)
            return false;

        bool supportedType = type switch
        {
            GgufType.Q4_K or GgufType.Q5_K or GgufType.Q6_K => (kCols & 255) == 0,
            GgufType.Q8_0 => (kCols & 31) == 0,
            _ => false
        };
        if (!supportedType) return false;

        int maxW = Math.Max(Math.Max(mRows * kCols, _dim * _ffnDim), _dim * (_nHeads * _headDim));
        int maxX = MaxBatchSize * Math.Max(_dim, Math.Max(_nHeads * _headDim, _ffnDim));
        return EnsureTmpF16Buffers(maxW, maxX);
    }

    private void LaunchF32ToF16Batch(IntPtr dX, int totalElems, IntPtr hStream = default)
    {
        uint blockSize = 256;
        int vecCount = (totalElems + 3) / 4;
        uint gridSize = (uint)((vecCount + (int)blockSize - 1) / (int)blockSize);
        IntPtr dst = _dTmpXF16;

        void** pArgs = stackalloc void*[3];
        pArgs[0] = &dX;
        pArgs[1] = &dst;
        pArgs[2] = &totalElems;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnF32ToF16Batch,
            gridSize, 1, 1,
            blockSize, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(f32_to_f16_batch)");
    }

    private void LaunchDequantToF16(GgufType type, IntPtr dW, int kCols, int mRows, IntPtr hStream = default)
    {
        IntPtr fn = type switch
        {
            GgufType.Q4_K => _fnDequantQ4KToF16,
            GgufType.Q5_K => _fnDequantQ5KToF16,
            GgufType.Q6_K => _fnDequantQ6KToF16,
            GgufType.Q8_0 => _fnDequantQ8_0ToF16,
            _ => throw new NotSupportedException($"GPU dequant_to_f16 does not support type {type}")
        };

        int blocksPerRow = type == GgufType.Q8_0 ? (kCols / 32) : (kCols / 256);
        int totalBlocks = mRows * blocksPerRow;
        uint gridSize = type == GgufType.Q8_0
            ? (uint)((totalBlocks + 15) / 16)
            : (uint)((totalBlocks + 3) / 4);
        IntPtr dst = _dTmpWF16;

        void** pArgs = stackalloc void*[4];
        pArgs[0] = &dW;
        pArgs[1] = &dst;
        pArgs[2] = &kCols;
        pArgs[3] = &mRows;

        CuDriver.Check(CuDriver.LaunchKernel(
            fn,
            gridSize, 1, 1,
            128, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(dequant_to_f16)");
    }

    private void LaunchGemmF16MmaAsync(
        IntPtr dY,
        IntPtr dXF16,
        IntPtr dWF16,
        int kCols,
        int mRows,
        int batchSize,
        IntPtr dBias = default,
        IntPtr dResidual = default,
        IntPtr hStream = default)
    {
        uint gridX = (uint)((mRows + 127) / 128);
        uint gridY = (uint)((batchSize + 127) / 128);

        void** pArgs = stackalloc void*[8];
        pArgs[0] = &dY;
        pArgs[1] = &dXF16;
        pArgs[2] = &dWF16;
        pArgs[3] = &kCols;
        pArgs[4] = &mRows;
        pArgs[5] = &batchSize;
        pArgs[6] = &dBias;
        pArgs[7] = &dResidual;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnGemmF16MmaAsync,
            gridX, gridY, 1,
            256, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(gemm_f16_mma_async)");
    }

    private bool EnsureTmpXF16Buffer()
    {
        if (_tmpF16Disabled) return false;
        int maxActElems = MaxBatchSize * Math.Max(_dim, Math.Max(_nHeads * _headDim, _ffnDim));
        nuint needX = checked((nuint)maxActElems * 2);
        if (needX <= _tmpXF16Bytes) return true;

        nuint addX = needX - _tmpXF16Bytes;
        var (freeBytes, _) = _gpu.GetMemoryInfo();
        if (freeBytes < (ulong)addX + 128UL * 1024 * 1024)
        {
            _tmpF16Disabled = true;
            return false;
        }

        if (_dTmpXF16 != IntPtr.Zero)
        {
            CuDriver.CtxSynchronize();
            _gpu.FreeDevice(_dTmpXF16);
            _dTmpXF16 = IntPtr.Zero;
            _tmpXF16Bytes = 0;
        }
        _dTmpXF16 = _gpu.AllocateDevice(needX);
        _tmpXF16Bytes = needX;
        return true;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private bool CanUseF16MmaFast(GgufType type, int kCols, int batchSize)
    {
        if (!_useF16MmaFast || _tmpF16Disabled || batchSize < 16)
            return false;

        bool supportedType = type switch
        {
            GgufType.Q4_K or GgufType.Q5_K or GgufType.Q6_K => (kCols & 255) == 0,
            GgufType.Q8_0 => (kCols & 31) == 0,
            _ => false
        };
        if (!supportedType) return false;

        return EnsureTmpXF16Buffer();
    }

    private void LaunchGemmF16MmaFast(
        GgufType type,
        IntPtr dY,
        IntPtr dXF16,
        IntPtr dW,
        int kCols,
        int mRows,
        int batchSize,
        IntPtr dBias = default,
        IntPtr dResidual = default,
        IntPtr hStream = default)
    {
        IntPtr fn = type switch
        {
            GgufType.Q4_K => _fnGemmQ4KF16MmaFast,
            GgufType.Q5_K => _fnGemmQ5KF16MmaFast,
            GgufType.Q6_K => _fnGemmQ6KF16MmaFast,
            GgufType.Q8_0 => _fnGemmQ8_0F16MmaFast,
            _ => throw new NotSupportedException($"GPU F16 MMA Fast does not support type {type}")
        };

        uint gridX = (uint)((mRows + 127) / 128);
        uint gridY = (uint)((batchSize + 63) / 64);

        void** pArgs = stackalloc void*[8];
        pArgs[0] = &dY;
        pArgs[1] = &dXF16;
        pArgs[2] = &dW;
        pArgs[3] = &kCols;
        pArgs[4] = &mRows;
        pArgs[5] = &batchSize;
        pArgs[6] = &dBias;
        pArgs[7] = &dResidual;

        CuDriver.Check(CuDriver.LaunchKernel(
            fn,
            gridX, gridY, 1,
            256, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(gemm_f16_mma_fast)");
    }

    private void LaunchGemmBatch(
        GgufType type,
        IntPtr dY,
        IntPtr dX,
        IntPtr dW,
        int kCols,
        int mRows,
        int batchSize,
        IntPtr dBias = default,
        IntPtr dResidual = default,
        IntPtr hStream = default)
    {
        if (CanUseDequantF16Mma(type, kCols, mRows, batchSize, hStream))
        {
            LaunchF32ToF16Batch(dX, batchSize * kCols, hStream);
            LaunchDequantToF16(type, dW, kCols, mRows, hStream);
            LaunchGemmF16MmaAsync(dY, _dTmpXF16, _dTmpWF16, kCols, mRows, batchSize, dBias, dResidual, hStream);
            return;
        }

        if (CanUseF16MmaFast(type, kCols, batchSize))
        {
            LaunchF32ToF16Batch(dX, batchSize * kCols, hStream);
            LaunchGemmF16MmaFast(type, dY, _dTmpXF16, dW, kCols, mRows, batchSize, dBias, dResidual, hStream);
            return;
        }

        if (CanUseMmaQ8K(type, kCols, batchSize))
        {
            LaunchQuantQ8_KBatch(dX, kCols, batchSize, hStream);
            LaunchGemmMmaQ8K(type, dY, dW, kCols, mRows, batchSize, dBias, dResidual, hStream);
            return;
        }

        if (CanUseMmaQ8(type, kCols, batchSize))
        {
            LaunchQuantQ8_1Batch(dX, kCols, batchSize, hStream);
            LaunchGemmMmaQ8(type, dY, dW, kCols, mRows, batchSize, dBias, dResidual, hStream);
            return;
        }

        IntPtr fnMma = (batchSize >= 16 && (kCols & 255) == 0)
            ? type switch
            {
                GgufType.Q4_K => _fnGemmQ4KMma,
                GgufType.Q5_K => _fnGemmQ5KMma,
                GgufType.Q6_K => _fnGemmQ6KMma,
                _ => IntPtr.Zero
            }
            : IntPtr.Zero;

        if (fnMma != IntPtr.Zero)
        {
            uint mmaGridX = (uint)((mRows + 63) / 64);
            uint mmaGridY = (uint)((batchSize + 63) / 64);
            void** pMmaArgs = stackalloc void*[8];
            pMmaArgs[0] = &dY;
            pMmaArgs[1] = &dX;
            pMmaArgs[2] = &dW;
            pMmaArgs[3] = &kCols;
            pMmaArgs[4] = &mRows;
            pMmaArgs[5] = &batchSize;
            pMmaArgs[6] = &dBias;
            pMmaArgs[7] = &dResidual;

            CuDriver.Check(CuDriver.LaunchKernel(
                fnMma,
                mmaGridX, mmaGridY, 1,
                128, 1, 1,
                0, hStream,
                (IntPtr)pMmaArgs,
                IntPtr.Zero), "LaunchKernel(gemm_mma)");
            return;
        }

        if (type is not (GgufType.Q4_K or GgufType.Q5_K or GgufType.Q3_K or GgufType.Q2_K
            or GgufType.Q6_K or GgufType.Q8_0 or GgufType.Q4_0 or GgufType.MXFP4
            or GgufType.F16 or GgufType.BF16 or GgufType.F32))
        {
            for (int t = 0; t < batchSize; t++)
            {
                IntPtr dYT = dY != IntPtr.Zero ? dY + (nint)t * mRows * sizeof(float) : IntPtr.Zero;
                IntPtr dXT = dX + (nint)t * kCols * sizeof(float);
                IntPtr dResT = dResidual != IntPtr.Zero ? dResidual + (nint)t * mRows * sizeof(float) : IntPtr.Zero;
                LaunchGemv(type, dYT, dXT, dW, kCols, mRows, dBias, dResT, hStream);
            }
            return;
        }

        IntPtr fn = type switch
        {
            GgufType.Q4_K => _fnGemmQ4KBatch,
            GgufType.Q5_K => _fnGemmQ5KBatch,
            GgufType.Q3_K => _fnGemmQ3KBatch,
            GgufType.Q2_K => _fnGemmQ2KBatch,
            GgufType.Q6_K => _fnGemmQ6KBatch,
            GgufType.Q8_0 => _fnGemmQ8_0Batch,
            GgufType.Q4_0 => _fnGemmQ4_0Batch,
            GgufType.MXFP4 => _fnGemmMxfp4Batch,
            GgufType.F16 => _fnGemmF16Batch,
            GgufType.BF16 => _fnGemmBf16Batch,
            GgufType.F32 => _fnGemmFp32Batch,
            _ => throw new NotSupportedException($"GPU batch GEMM does not support type {type}")
        };

        uint blockSize = 128;
        uint numWarps = 4;
        uint gridX;
        uint gridY;
        if (type == GgufType.F32)
        {
            int tilesPerRow = (batchSize + 7) / 8;
            long totalWarps = (long)mRows * tilesPerRow;
            gridX = (uint)((totalWarps + (int)numWarps - 1) / (int)numWarps);
            gridY = 1;
        }
        else
        {
            gridX = (uint)((mRows + (int)numWarps - 1) / (int)numWarps);
            int tileSize = type == GgufType.Q4_K ? 16 : 8;
            gridY = (uint)((batchSize + tileSize - 1) / tileSize);
        }

        void** pArgs = stackalloc void*[8];
        pArgs[0] = &dY;
        pArgs[1] = &dX;
        pArgs[2] = &dW;
        pArgs[3] = &kCols;
        pArgs[4] = &mRows;
        pArgs[5] = &batchSize;
        pArgs[6] = &dBias;
        pArgs[7] = &dResidual;

        CuDriver.Check(CuDriver.LaunchKernel(
            fn,
            gridX, gridY, 1,
            blockSize, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(gemm_batch)");
    }

    private void LaunchSwigluBatch(IntPtr dDst, IntPtr dX, IntPtr dWGate, IntPtr dWUp, int kCols, int mRows, int batchSize)
    {
        uint blockSize = 128;
        uint numWarps = 4;
        uint gridX = (uint)((mRows + (int)numWarps - 1) / (int)numWarps);
        uint gridY = (uint)((batchSize + 15) / 16);

        void** pArgs = stackalloc void*[7];
        pArgs[0] = &dDst;
        pArgs[1] = &dX;
        pArgs[2] = &dWGate;
        pArgs[3] = &dWUp;
        pArgs[4] = &kCols;
        pArgs[5] = &mRows;
        pArgs[6] = &batchSize;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnGemmSwigluBatch,
            gridX, gridY, 1,
            blockSize, 1, 1,
            0, IntPtr.Zero,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(gemm_q4_k_swiglu_batch)");
    }

    private void LaunchRmsNormBatch(IntPtr dX, IntPtr dWeight, IntPtr dDst, int size, float eps, int batchSize)
    {
        uint blockSize = 256;
        uint gridSize = (uint)batchSize;

        void** pArgs = stackalloc void*[5];
        pArgs[0] = &dX;
        pArgs[1] = &dWeight;
        pArgs[2] = &dDst;
        pArgs[3] = &size;
        pArgs[4] = &eps;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnRmsNormBatch,
            gridSize, 1, 1,
            blockSize, 1, 1,
            0, IntPtr.Zero,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(rms_norm_batch)");
    }

    private void LaunchAddBiasBatch(IntPtr dY, IntPtr dBias, int size, int batchSize, IntPtr hStream = default)
    {
        int totalElements = size * batchSize;
        uint blockSize = 256;
        uint gridSize = (uint)((totalElements + (int)blockSize - 1) / (int)blockSize);

        void** pArgs = stackalloc void*[4];
        pArgs[0] = &dY;
        pArgs[1] = &dBias;
        pArgs[2] = &size;
        pArgs[3] = &totalElements;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnAddBiasBatch,
            gridSize, 1, 1,
            blockSize, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(add_bias_batch)");
    }

    private void LaunchVecAddBatch(IntPtr dA, IntPtr dB, int totalElements)
    {
        uint blockSize = 256;
        uint gridSize = (uint)((totalElements + (int)blockSize - 1) / (int)blockSize);

        void** pArgs = stackalloc void*[3];
        pArgs[0] = &dA;
        pArgs[1] = &dB;
        pArgs[2] = &totalElements;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnVecAddBatch,
            gridSize, 1, 1,
            blockSize, 1, 1,
            0, IntPtr.Zero,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(vec_add_batch)");
    }

    private void LaunchRopeBatch(IntPtr dQ, IntPtr dK, int startPos, int batchSize)
    {
        int halfDim = _headDim / 2;
        int totalHalf = (_nHeads + _nHeadsKv) * halfDim;
        int totalAll = totalHalf * batchSize;
        uint blockSize = 256;
        uint gridSize = (uint)((totalAll + (int)blockSize - 1) / (int)blockSize);

        int nHeadsQ = _nHeads;
        int nHeadsKv = _nHeadsKv;
        int headDim = _headDim;

        if (_dYarnInvFreq != IntPtr.Zero)
        {
            IntPtr dInvFreq = _dYarnInvFreq;
            float mscale = _yarnMscale;
            int isNeox = _isNeoxRope ? 1 : 0;

            void** pYarnArgs = stackalloc void*[10];
            pYarnArgs[0] = &dQ;
            pYarnArgs[1] = &dK;
            pYarnArgs[2] = &dInvFreq;
            pYarnArgs[3] = &nHeadsQ;
            pYarnArgs[4] = &nHeadsKv;
            pYarnArgs[5] = &headDim;
            pYarnArgs[6] = &startPos;
            pYarnArgs[7] = &batchSize;
            pYarnArgs[8] = &mscale;
            pYarnArgs[9] = &isNeox;

            CuDriver.Check(CuDriver.LaunchKernel(
                _fnRopeInvFreqBatch,
                gridSize, 1, 1,
                blockSize, 1, 1,
                0, IntPtr.Zero,
                (IntPtr)pYarnArgs,
                IntPtr.Zero), "LaunchKernel(rope_inv_freq_batch)");
            return;
        }

        float freqBase = _weights.RopeFreqBase;
        float freqScale = 1.0f;

        void** pArgs = stackalloc void*[9];
        pArgs[0] = &dQ;
        pArgs[1] = &dK;
        pArgs[2] = &nHeadsQ;
        pArgs[3] = &nHeadsKv;
        pArgs[4] = &headDim;
        pArgs[5] = &startPos;
        pArgs[6] = &batchSize;
        pArgs[7] = &freqBase;
        pArgs[8] = &freqScale;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnRopeBatch,
            gridSize, 1, 1,
            blockSize, 1, 1,
            0, IntPtr.Zero,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(rope_batch)");
    }

    private void LaunchKvCacheStoreBatch(int layer, int startPos, int batchSize)
    {
        uint blockSize = 256;
        uint gridSize;
        uint gridY = 1;
        if (KvPrecision == KvCachePrecision.TurboQuant3)
        {
            blockSize = 128;
            gridSize = (uint)_nHeadsKv;
            gridY = (uint)batchSize;
        }
        else if (KvPrecision == KvCachePrecision.Q4_0)
        {
            int blocksPerHead = (_headDim + 31) / 32;
            int totalBlocks = batchSize * _nHeadsKv * blocksPerHead;
            gridSize = (uint)((totalBlocks + 7) / 8); // 8 warps per 256-thread block
        }
        else
        {
            int total = _nHeadsKv * _headDim * batchSize;
            gridSize = (uint)((total + (int)blockSize - 1) / (int)blockSize);
        }

        IntPtr dKCache = _dKeyCache[layer];
        IntPtr dVCache = _dValCache[layer];
        IntPtr dK = _dKBatch;
        IntPtr dV = _dVBatch;
        int nHeadsKv = _nHeadsKv;
        int headDim = _headDim;
        int maxSeq = _maxSeqLen;

        void** pArgs = stackalloc void*[9];
        pArgs[0] = &dKCache;
        pArgs[1] = &dVCache;
        pArgs[2] = &dK;
        pArgs[3] = &dV;
        pArgs[4] = &nHeadsKv;
        pArgs[5] = &headDim;
        pArgs[6] = &maxSeq;
        pArgs[7] = &startPos;
        pArgs[8] = &batchSize;

        IntPtr fnKvBatch = KvPrecision switch
        {
            KvCachePrecision.Fp16 => _fnKvCacheStoreBatchF16,
            KvCachePrecision.Fp8 => _fnKvCacheStoreBatchFp8,
            KvCachePrecision.Q4_0 => _fnKvCacheStoreBatchQ4_0,
            KvCachePrecision.TurboQuant3 => _fnKvCacheStoreBatchTq3,
            KvCachePrecision.Q8_0 => throw new NotSupportedException("Contiguous GPU KV cache does not support Q8_0."),
            _ => _fnKvCacheStoreBatch
        };

        CuDriver.Check(CuDriver.LaunchKernel(
            fnKvBatch,
            gridSize, gridY, 1,
            blockSize, 1, 1,
            0, IntPtr.Zero,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(kv_cache_store_batch)");
    }

    private void LaunchRmsNormHeads(IntPtr dBuf, IntPtr dWeight, int nHeads, int headDim, float eps, IntPtr hStream = default)
    {
        uint blockSize = (uint)Math.Min(256, Math.Max(32, ((headDim + 31) / 32) * 32));
        uint gridSize = (uint)nHeads;

        void** pArgs = stackalloc void*[5];
        pArgs[0] = &dBuf;
        pArgs[1] = &dWeight;
        pArgs[2] = &nHeads;
        pArgs[3] = &headDim;
        pArgs[4] = &eps;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnRmsNormHeads,
            gridSize, 1, 1,
            blockSize, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(rms_norm_heads)");
    }

    private void LaunchRmsNormBatchHeads(IntPtr dBuf, IntPtr dWeight, int nHeads, int headDim, int batchSize, float eps)
    {
        uint blockSize = (uint)Math.Min(256, Math.Max(32, ((headDim + 31) / 32) * 32));
        uint gridX = (uint)nHeads;
        uint gridY = (uint)batchSize;

        void** pArgs = stackalloc void*[6];
        pArgs[0] = &dBuf;
        pArgs[1] = &dWeight;
        pArgs[2] = &nHeads;
        pArgs[3] = &headDim;
        pArgs[4] = &batchSize;
        pArgs[5] = &eps;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnRmsNormBatchHeads,
            gridX, gridY, 1,
            blockSize, 1, 1,
            0, IntPtr.Zero,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(rms_norm_batch_heads)");
    }

    private void LaunchPagedKvStoreF16(IntPtr dKPool, IntPtr dVPool, IntPtr dBlockTable, int pos, int modelLayer, int numLayers, int kvBlockSize)
    {
        int total = _nHeadsKv * _headDim;
        uint threads = 256;
        uint gridSize = (uint)((total + (int)threads - 1) / (int)threads);

        IntPtr dK = _dK;
        IntPtr dV = _dV;
        int nHeadsKv = _nHeadsKv;
        int headDim = _headDim;
        int vHeadDim = _headDim;

        void** pArgs = stackalloc void*[12];
        pArgs[0] = &dK;
        pArgs[1] = &dV;
        pArgs[2] = &dKPool;
        pArgs[3] = &dVPool;
        pArgs[4] = &dBlockTable;
        pArgs[5] = &pos;
        pArgs[6] = &modelLayer;
        pArgs[7] = &numLayers;
        pArgs[8] = &nHeadsKv;
        pArgs[9] = &headDim;
        pArgs[10] = &vHeadDim;
        pArgs[11] = &kvBlockSize;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnPagedKvStoreF16,
            gridSize, 1, 1,
            threads, 1, 1,
            0, IntPtr.Zero,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(paged_kv_cache_store_f16_kernel)");
    }

    private void LaunchPagedKvStoreBatchF16(IntPtr dKPool, IntPtr dVPool, IntPtr dBlockTable, int startPos, int batchSize, int modelLayer, int numLayers, int kvBlockSize)
    {
        int total = batchSize * _nHeadsKv * _headDim;
        uint threads = 256;
        uint gridSize = (uint)((total + (int)threads - 1) / (int)threads);

        IntPtr dK = _dKBatch;
        IntPtr dV = _dVBatch;
        int nHeadsKv = _nHeadsKv;
        int headDim = _headDim;
        int vHeadDim = _headDim;

        void** pArgs = stackalloc void*[13];
        pArgs[0] = &dK;
        pArgs[1] = &dV;
        pArgs[2] = &dKPool;
        pArgs[3] = &dVPool;
        pArgs[4] = &dBlockTable;
        pArgs[5] = &startPos;
        pArgs[6] = &batchSize;
        pArgs[7] = &modelLayer;
        pArgs[8] = &numLayers;
        pArgs[9] = &nHeadsKv;
        pArgs[10] = &headDim;
        pArgs[11] = &vHeadDim;
        pArgs[12] = &kvBlockSize;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnPagedKvStoreBatchF16,
            gridSize, 1, 1,
            threads, 1, 1,
            0, IntPtr.Zero,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(paged_kv_cache_store_batch_f16_kernel)");
    }

    private void LaunchPagedAttentionF16(IntPtr dKPool, IntPtr dVPool, IntPtr dBlockTable, int pos, int modelLayer, int numLayers, int kvBlockSize)
    {
        uint gridSize = (uint)_nHeads;
        uint threads = GetAttentionBlockSize();

        IntPtr dQ = _dQ;
        IntPtr dOut = _dAttnOut;
        int nHeadsQ = _nHeads;
        int nHeadsKv = _nHeadsKv;
        int headDim = _headDim;
        int vHeadDim = _headDim;
        float attnScale = _attnScale;

        void** pArgs = stackalloc void*[14];
        pArgs[0] = &dQ;
        pArgs[1] = &dKPool;
        pArgs[2] = &dVPool;
        pArgs[3] = &dOut;
        pArgs[4] = &dBlockTable;
        pArgs[5] = &pos;
        pArgs[6] = &modelLayer;
        pArgs[7] = &numLayers;
        pArgs[8] = &nHeadsQ;
        pArgs[9] = &nHeadsKv;
        pArgs[10] = &headDim;
        pArgs[11] = &vHeadDim;
        pArgs[12] = &kvBlockSize;
        pArgs[13] = &attnScale;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnPagedAttnGqaF16,
            gridSize, 1, 1,
            threads, 1, 1,
            0, IntPtr.Zero,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(paged_attention_gqa_f16_kernel)");
    }

    private void LaunchPagedAttentionBatchF16(IntPtr dKPool, IntPtr dVPool, IntPtr dBlockTable, int startPos, int batchSize, int modelLayer, int numLayers, int kvBlockSize)
    {
        uint gridX = (uint)_nHeads;
        uint gridY = (uint)batchSize;
        uint threads = GetAttentionBlockSize();

        IntPtr dQ = _dQBatch;
        IntPtr dOut = _dAttnOutBatch;
        int nHeadsQ = _nHeads;
        int nHeadsKv = _nHeadsKv;
        int headDim = _headDim;
        int vHeadDim = _headDim;
        float attnScale = _attnScale;

        void** pArgs = stackalloc void*[15];
        pArgs[0] = &dQ;
        pArgs[1] = &dKPool;
        pArgs[2] = &dVPool;
        pArgs[3] = &dOut;
        pArgs[4] = &dBlockTable;
        pArgs[5] = &startPos;
        pArgs[6] = &batchSize;
        pArgs[7] = &modelLayer;
        pArgs[8] = &numLayers;
        pArgs[9] = &nHeadsQ;
        pArgs[10] = &nHeadsKv;
        pArgs[11] = &headDim;
        pArgs[12] = &vHeadDim;
        pArgs[13] = &kvBlockSize;
        pArgs[14] = &attnScale;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnPagedAttnGqaBatchF16,
            gridX, gridY, 1,
            threads, 1, 1,
            0, IntPtr.Zero,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(paged_attention_gqa_batch_f16_kernel)");
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static KvCachePrecision ResolvePagedKvPrecision(KvCachePrecision requested) => requested switch
    {
        KvCachePrecision.Auto => KvCachePrecision.Fp16,
        KvCachePrecision.Fp16 or KvCachePrecision.Q8_0 or KvCachePrecision.Q4_0 or KvCachePrecision.TurboQuant3 => requested,
        _ => throw new NotSupportedException($"Unsupported CUDA paged KV cache precision: {requested}. Supported: Fp16, Q8_0, Q4_0, TurboQuant3.")
    };

    private void LaunchPagedKvStore(IntPtr dKPool, IntPtr dVPool, IntPtr dBlockTable, int pos, int modelLayer, int numLayers, int kvBlockSize, KvCachePrecision kvPrecision)
    {
        switch (ResolvePagedKvPrecision(kvPrecision))
        {
            case KvCachePrecision.Fp16:
                LaunchPagedKvStoreF16(dKPool, dVPool, dBlockTable, pos, modelLayer, numLayers, kvBlockSize);
                break;
            case KvCachePrecision.Q8_0:
                LaunchPagedKvStoreQ8_0(dKPool, dVPool, dBlockTable, pos, modelLayer, numLayers, kvBlockSize);
                break;
            case KvCachePrecision.Q4_0:
                LaunchPagedKvStoreQ4_0(dKPool, dVPool, dBlockTable, pos, modelLayer, numLayers, kvBlockSize);
                break;
            case KvCachePrecision.TurboQuant3:
                LaunchPagedKvStoreTq3(dKPool, dVPool, dBlockTable, pos, modelLayer, numLayers, kvBlockSize);
                break;
        }
    }

    private void LaunchPagedKvStoreBatch(IntPtr dKPool, IntPtr dVPool, IntPtr dBlockTable, int startPos, int batchSize, int modelLayer, int numLayers, int kvBlockSize, KvCachePrecision kvPrecision)
    {
        switch (ResolvePagedKvPrecision(kvPrecision))
        {
            case KvCachePrecision.Fp16:
                LaunchPagedKvStoreBatchF16(dKPool, dVPool, dBlockTable, startPos, batchSize, modelLayer, numLayers, kvBlockSize);
                break;
            case KvCachePrecision.Q8_0:
                LaunchPagedKvStoreBatchQ8_0(dKPool, dVPool, dBlockTable, startPos, batchSize, modelLayer, numLayers, kvBlockSize);
                break;
            case KvCachePrecision.Q4_0:
                LaunchPagedKvStoreBatchQ4_0(dKPool, dVPool, dBlockTable, startPos, batchSize, modelLayer, numLayers, kvBlockSize);
                break;
            case KvCachePrecision.TurboQuant3:
                LaunchPagedKvStoreBatchTq3(dKPool, dVPool, dBlockTable, startPos, batchSize, modelLayer, numLayers, kvBlockSize);
                break;
        }
    }

    private void LaunchPagedAttention(IntPtr dKPool, IntPtr dVPool, IntPtr dBlockTable, int pos, int modelLayer, int numLayers, int kvBlockSize, KvCachePrecision kvPrecision, IntPtr dAttnSinks = default, int slidingWindow = 0)
    {
        KvCachePrecision resolved = ResolvePagedKvPrecision(kvPrecision);
        int effectiveSpan = (slidingWindow > 0 && pos >= slidingWindow) ? slidingWindow : (pos + 1);

        // Zero-barrier warp-register single-CTA TQ3 fast path for SWA and short contexts (< 256 tokens)
        if (resolved == KvCachePrecision.TurboQuant3 && (!_useLeanAttnStreamK || effectiveSpan < Math.Min(_leanAttnMinSeq, 256)))
        {
            LaunchPagedAttentionTq3Single(dKPool, dVPool, dBlockTable, pos, modelLayer, numLayers, kvBlockSize, dAttnSinks, slidingWindow);
            return;
        }

        // Milestone I2: True 3-bit TurboQuant + LeanAttention Stream-K Split-Sequence Decode
        if (resolved == KvCachePrecision.TurboQuant3
            || (_useLeanAttnStreamK && resolved is KvCachePrecision.Fp16 or KvCachePrecision.Q8_0 && _headDim <= 512 && effectiveSpan >= _leanAttnMinSeq))
        {
            LaunchPagedAttentionLeanStreamK(resolved, dKPool, dVPool, dBlockTable, pos, modelLayer, numLayers, kvBlockSize, dAttnSinks, slidingWindow);
            return;
        }

        // Use the extended Split-KV / Sink / SWA kernels for Fp16/Q8_0 (faster at long context!) or whenever sinks/SWA are active
        if (dAttnSinks != IntPtr.Zero || slidingWindow > 0 || resolved is KvCachePrecision.Fp16 or KvCachePrecision.Q8_0)
        {
            IntPtr fnExt = resolved switch
            {
                KvCachePrecision.Fp16 => _fnPagedAttnGqaF16Ext,
                KvCachePrecision.Q8_0 => _fnPagedAttnGqaQ8_0Ext,
                KvCachePrecision.Q4_0 => _fnPagedAttnGqaQ4_0Ext,
                _ => throw new NotSupportedException($"Unsupported paged KV precision: {resolved}")
            };

            uint gridSize = (uint)_nHeads;
            uint threads = (resolved is KvCachePrecision.Fp16 or KvCachePrecision.Q8_0 && _headDim <= 128)
                ? 256u
                : GetAttentionBlockSize(_headDim, _headDim);

            IntPtr dQ = _dQ;
            IntPtr dOut = _dAttnOut;
            int nHeadsQ = _nHeads;
            int nHeadsKv = _nHeadsKv;
            int headDim = _headDim;
            int vHeadDim = _headDim;
            float attnScale = _attnScale;

            void** pArgs = stackalloc void*[16];
            pArgs[0] = &dQ;
            pArgs[1] = &dKPool;
            pArgs[2] = &dVPool;
            pArgs[3] = &dOut;
            pArgs[4] = &dBlockTable;
            pArgs[5] = &dAttnSinks;
            pArgs[6] = &pos;
            pArgs[7] = &slidingWindow;
            pArgs[8] = &modelLayer;
            pArgs[9] = &numLayers;
            pArgs[10] = &nHeadsQ;
            pArgs[11] = &nHeadsKv;
            pArgs[12] = &headDim;
            pArgs[13] = &vHeadDim;
            pArgs[14] = &kvBlockSize;
            pArgs[15] = &attnScale;

            CuDriver.Check(CuDriver.LaunchKernel(
                fnExt,
                gridSize, 1, 1,
                threads, 1, 1,
                0, IntPtr.Zero,
                (IntPtr)pArgs,
                IntPtr.Zero), "LaunchKernel(paged_attention_gqa_ext)");
            return;
        }

        switch (resolved)
        {
            case KvCachePrecision.Fp16:
                LaunchPagedAttentionF16(dKPool, dVPool, dBlockTable, pos, modelLayer, numLayers, kvBlockSize);
                break;
            case KvCachePrecision.Q8_0:
                LaunchPagedAttentionQ8_0(dKPool, dVPool, dBlockTable, pos, modelLayer, numLayers, kvBlockSize);
                break;
            case KvCachePrecision.Q4_0:
                LaunchPagedAttentionQ4_0(dKPool, dVPool, dBlockTable, pos, modelLayer, numLayers, kvBlockSize);
                break;
        }
    }

    private void LaunchPagedAttentionBatch(IntPtr dKPool, IntPtr dVPool, IntPtr dBlockTable, int startPos, int batchSize, int modelLayer, int numLayers, int kvBlockSize, KvCachePrecision kvPrecision, IntPtr dAttnSinks = default, int slidingWindow = 0)
    {
        if (CanUseSage2Prefill(startPos, batchSize, dAttnSinks, slidingWindow))
        {
            LaunchSageAttention2PrefillBatch(batchSize);
            return;
        }

        KvCachePrecision resolved = ResolvePagedKvPrecision(kvPrecision);

        if (resolved == KvCachePrecision.TurboQuant3)
        {
            LaunchPagedAttentionBatchTq3(dKPool, dVPool, dBlockTable, startPos, batchSize, modelLayer, numLayers, kvBlockSize, dAttnSinks, slidingWindow);
            return;
        }

        // SM80+ Tensor Core FlashAttention-2 Paged Prefill (64 Q tokens x 32 KV tokens via mma.sync.m16n8k16 -> 30-50x faster at 8K-36K!)
        if (_useFlashAttnMma && _headDim == 128 && kvBlockSize > 0
            && resolved is KvCachePrecision.Fp16 or KvCachePrecision.Q8_0)
        {
            IntPtr fnMma = resolved == KvCachePrecision.Fp16
                ? _fnPagedAttnGqaBatchF16Mma
                : _fnPagedAttnGqaBatchQ8_0Mma;

            uint gridX = (uint)_nHeads;
            uint gridY = (uint)((batchSize + 63) / 64);

            IntPtr dQ = _dQBatch;
            IntPtr dOut = _dAttnOutBatch;
            int nHeadsQ = _nHeads;
            int nHeadsKv = _nHeadsKv;
            int headDim = _headDim;
            float attnScale = _attnScale;

            void** pMmaArgs = stackalloc void*[16];
            pMmaArgs[0] = &dQ;
            pMmaArgs[1] = &dKPool;
            pMmaArgs[2] = &dVPool;
            pMmaArgs[3] = &dOut;
            pMmaArgs[4] = &dBlockTable;
            pMmaArgs[5] = &dAttnSinks;
            pMmaArgs[6] = &startPos;
            pMmaArgs[7] = &batchSize;
            pMmaArgs[8] = &slidingWindow;
            pMmaArgs[9] = &modelLayer;
            pMmaArgs[10] = &numLayers;
            pMmaArgs[11] = &nHeadsQ;
            pMmaArgs[12] = &nHeadsKv;
            pMmaArgs[13] = &headDim;
            pMmaArgs[14] = &kvBlockSize;
            pMmaArgs[15] = &attnScale;

            CuDriver.Check(CuDriver.LaunchKernel(
                fnMma,
                gridX, gridY, 1,
                128u, 1, 1,
                0, IntPtr.Zero,
                (IntPtr)pMmaArgs,
                IntPtr.Zero), "LaunchKernel(paged_attention_gqa_batch_mma)");
            return;
        }

        // Flash-tiled shared-memory KV prefill (8 query warps sharing each <=16-token KV block -> 50-100x faster at 8K-36K!)
        if (_useFlashAttnPrefill && _headDim <= 128 && kvBlockSize > 0 && kvBlockSize <= 16
            && resolved is KvCachePrecision.Fp16 or KvCachePrecision.Q8_0)
        {
            IntPtr fnFlash = resolved == KvCachePrecision.Fp16
                ? _fnPagedAttnGqaBatchF16Flash
                : _fnPagedAttnGqaBatchQ8_0Flash;

            uint gridX = (uint)_nHeads;
            uint gridY = (uint)((batchSize + 7) / 8);

            IntPtr dQ = _dQBatch;
            IntPtr dOut = _dAttnOutBatch;
            int nHeadsQ = _nHeads;
            int nHeadsKv = _nHeadsKv;
            int headDim = _headDim;
            float attnScale = _attnScale;

            void** pFlashArgs = stackalloc void*[16];
            pFlashArgs[0] = &dQ;
            pFlashArgs[1] = &dKPool;
            pFlashArgs[2] = &dVPool;
            pFlashArgs[3] = &dOut;
            pFlashArgs[4] = &dBlockTable;
            pFlashArgs[5] = &dAttnSinks;
            pFlashArgs[6] = &startPos;
            pFlashArgs[7] = &batchSize;
            pFlashArgs[8] = &slidingWindow;
            pFlashArgs[9] = &modelLayer;
            pFlashArgs[10] = &numLayers;
            pFlashArgs[11] = &nHeadsQ;
            pFlashArgs[12] = &nHeadsKv;
            pFlashArgs[13] = &headDim;
            pFlashArgs[14] = &kvBlockSize;
            pFlashArgs[15] = &attnScale;

            CuDriver.Check(CuDriver.LaunchKernel(
                fnFlash,
                gridX, gridY, 1,
                256u, 1, 1,
                0, IntPtr.Zero,
                (IntPtr)pFlashArgs,
                IntPtr.Zero), "LaunchKernel(paged_attention_gqa_batch_flash)");
            return;
        }

        if (dAttnSinks != IntPtr.Zero || slidingWindow > 0)
        {
            IntPtr fnExt = resolved switch
            {
                KvCachePrecision.Fp16 => _fnPagedAttnGqaBatchF16Ext,
                KvCachePrecision.Q8_0 => _fnPagedAttnGqaBatchQ8_0Ext,
                KvCachePrecision.Q4_0 => _fnPagedAttnGqaBatchQ4_0Ext,
                _ => throw new NotSupportedException($"Unsupported paged KV precision: {resolved}")
            };

            uint gridX = (uint)_nHeads;
            uint gridY = (uint)batchSize;
            uint threads = GetAttentionBlockSize(_headDim, _headDim);

            IntPtr dQ = _dQBatch;
            IntPtr dOut = _dAttnOutBatch;
            int nHeadsQ = _nHeads;
            int nHeadsKv = _nHeadsKv;
            int headDim = _headDim;
            int vHeadDim = _headDim;
            float attnScale = _attnScale;

            void** pArgs = stackalloc void*[17];
            pArgs[0] = &dQ;
            pArgs[1] = &dKPool;
            pArgs[2] = &dVPool;
            pArgs[3] = &dOut;
            pArgs[4] = &dBlockTable;
            pArgs[5] = &dAttnSinks;
            pArgs[6] = &startPos;
            pArgs[7] = &batchSize;
            pArgs[8] = &slidingWindow;
            pArgs[9] = &modelLayer;
            pArgs[10] = &numLayers;
            pArgs[11] = &nHeadsQ;
            pArgs[12] = &nHeadsKv;
            pArgs[13] = &headDim;
            pArgs[14] = &vHeadDim;
            pArgs[15] = &kvBlockSize;
            pArgs[16] = &attnScale;

            CuDriver.Check(CuDriver.LaunchKernel(
                fnExt,
                gridX, gridY, 1,
                threads, 1, 1,
                0, IntPtr.Zero,
                (IntPtr)pArgs,
                IntPtr.Zero), "LaunchKernel(paged_attention_gqa_batch_ext)");
            return;
        }

        switch (resolved)
        {
            case KvCachePrecision.Fp16:
                LaunchPagedAttentionBatchF16(dKPool, dVPool, dBlockTable, startPos, batchSize, modelLayer, numLayers, kvBlockSize);
                break;
            case KvCachePrecision.Q8_0:
                LaunchPagedAttentionBatchQ8_0(dKPool, dVPool, dBlockTable, startPos, batchSize, modelLayer, numLayers, kvBlockSize);
                break;
            case KvCachePrecision.Q4_0:
                LaunchPagedAttentionBatchQ4_0(dKPool, dVPool, dBlockTable, startPos, batchSize, modelLayer, numLayers, kvBlockSize);
                break;
        }
    }

    private void LaunchPagedKvStoreQuantized(IntPtr fn, string name, IntPtr dKPool, IntPtr dVPool, IntPtr dBlockTable, int pos, int modelLayer, int numLayers, int kvBlockSize)
    {
        int nHeadsKv = _nHeadsKv;
        int headDim = _headDim;
        int vHeadDim = _headDim;
        int maxBlocksPerHead = Math.Max((headDim + 31) / 32, (vHeadDim + 31) / 32);
        int totalWarps = nHeadsKv * maxBlocksPerHead;
        uint threads = 256;
        uint gridSize = (uint)((totalWarps + 7) / 8);

        IntPtr dK = _dK;
        IntPtr dV = _dV;

        void** pArgs = stackalloc void*[12];
        pArgs[0] = &dK;
        pArgs[1] = &dV;
        pArgs[2] = &dKPool;
        pArgs[3] = &dVPool;
        pArgs[4] = &dBlockTable;
        pArgs[5] = &pos;
        pArgs[6] = &modelLayer;
        pArgs[7] = &numLayers;
        pArgs[8] = &nHeadsKv;
        pArgs[9] = &headDim;
        pArgs[10] = &vHeadDim;
        pArgs[11] = &kvBlockSize;

        CuDriver.Check(CuDriver.LaunchKernel(
            fn,
            gridSize, 1, 1,
            threads, 1, 1,
            0, IntPtr.Zero,
            (IntPtr)pArgs,
            IntPtr.Zero), $"LaunchKernel({name})");
    }

    private void LaunchPagedKvStoreBatchQuantized(IntPtr fn, string name, IntPtr dKPool, IntPtr dVPool, IntPtr dBlockTable, int startPos, int batchSize, int modelLayer, int numLayers, int kvBlockSize)
    {
        int nHeadsKv = _nHeadsKv;
        int headDim = _headDim;
        int vHeadDim = _headDim;
        int maxBlocksPerHead = Math.Max((headDim + 31) / 32, (vHeadDim + 31) / 32);
        int totalWarps = batchSize * nHeadsKv * maxBlocksPerHead;
        uint threads = 256;
        uint gridSize = (uint)((totalWarps + 7) / 8);

        IntPtr dK = _dKBatch;
        IntPtr dV = _dVBatch;

        void** pArgs = stackalloc void*[13];
        pArgs[0] = &dK;
        pArgs[1] = &dV;
        pArgs[2] = &dKPool;
        pArgs[3] = &dVPool;
        pArgs[4] = &dBlockTable;
        pArgs[5] = &startPos;
        pArgs[6] = &batchSize;
        pArgs[7] = &modelLayer;
        pArgs[8] = &numLayers;
        pArgs[9] = &nHeadsKv;
        pArgs[10] = &headDim;
        pArgs[11] = &vHeadDim;
        pArgs[12] = &kvBlockSize;

        CuDriver.Check(CuDriver.LaunchKernel(
            fn,
            gridSize, 1, 1,
            threads, 1, 1,
            0, IntPtr.Zero,
            (IntPtr)pArgs,
            IntPtr.Zero), $"LaunchKernel({name})");
    }

    private void LaunchPagedAttentionQuantized(IntPtr fn, string name, IntPtr dKPool, IntPtr dVPool, IntPtr dBlockTable, int pos, int modelLayer, int numLayers, int kvBlockSize)
    {
        uint gridSize = (uint)_nHeads;
        uint threads = GetAttentionBlockSize(_headDim, _headDim);

        IntPtr dQ = _dQ;
        IntPtr dOut = _dAttnOut;
        int nHeadsQ = _nHeads;
        int nHeadsKv = _nHeadsKv;
        int headDim = _headDim;
        int vHeadDim = _headDim;
        float attnScale = _attnScale;

        void** pArgs = stackalloc void*[14];
        pArgs[0] = &dQ;
        pArgs[1] = &dKPool;
        pArgs[2] = &dVPool;
        pArgs[3] = &dOut;
        pArgs[4] = &dBlockTable;
        pArgs[5] = &pos;
        pArgs[6] = &modelLayer;
        pArgs[7] = &numLayers;
        pArgs[8] = &nHeadsQ;
        pArgs[9] = &nHeadsKv;
        pArgs[10] = &headDim;
        pArgs[11] = &vHeadDim;
        pArgs[12] = &kvBlockSize;
        pArgs[13] = &attnScale;

        CuDriver.Check(CuDriver.LaunchKernel(
            fn,
            gridSize, 1, 1,
            threads, 1, 1,
            0, IntPtr.Zero,
            (IntPtr)pArgs,
            IntPtr.Zero), $"LaunchKernel({name})");
    }

    private void LaunchPagedAttentionBatchQuantized(IntPtr fn, string name, IntPtr dKPool, IntPtr dVPool, IntPtr dBlockTable, int startPos, int batchSize, int modelLayer, int numLayers, int kvBlockSize)
    {
        uint gridX = (uint)_nHeads;
        uint gridY = (uint)batchSize;
        uint threads = GetAttentionBlockSize(_headDim, _headDim);

        IntPtr dQ = _dQBatch;
        IntPtr dOut = _dAttnOutBatch;
        int nHeadsQ = _nHeads;
        int nHeadsKv = _nHeadsKv;
        int headDim = _headDim;
        int vHeadDim = _headDim;
        float attnScale = _attnScale;

        void** pArgs = stackalloc void*[15];
        pArgs[0] = &dQ;
        pArgs[1] = &dKPool;
        pArgs[2] = &dVPool;
        pArgs[3] = &dOut;
        pArgs[4] = &dBlockTable;
        pArgs[5] = &startPos;
        pArgs[6] = &batchSize;
        pArgs[7] = &modelLayer;
        pArgs[8] = &numLayers;
        pArgs[9] = &nHeadsQ;
        pArgs[10] = &nHeadsKv;
        pArgs[11] = &headDim;
        pArgs[12] = &vHeadDim;
        pArgs[13] = &kvBlockSize;
        pArgs[14] = &attnScale;

        CuDriver.Check(CuDriver.LaunchKernel(
            fn,
            gridX, gridY, 1,
            threads, 1, 1,
            0, IntPtr.Zero,
            (IntPtr)pArgs,
            IntPtr.Zero), $"LaunchKernel({name})");
    }

    private void LaunchPagedKvStoreQ4_0(IntPtr dKPool, IntPtr dVPool, IntPtr dBlockTable, int pos, int modelLayer, int numLayers, int kvBlockSize)
        => LaunchPagedKvStoreQuantized(_fnPagedKvStoreQ4_0, "paged_kv_cache_store_q4_0_kernel", dKPool, dVPool, dBlockTable, pos, modelLayer, numLayers, kvBlockSize);

    private void LaunchPagedKvStoreBatchQ4_0(IntPtr dKPool, IntPtr dVPool, IntPtr dBlockTable, int startPos, int batchSize, int modelLayer, int numLayers, int kvBlockSize)
        => LaunchPagedKvStoreBatchQuantized(_fnPagedKvStoreBatchQ4_0, "paged_kv_cache_store_batch_q4_0_kernel", dKPool, dVPool, dBlockTable, startPos, batchSize, modelLayer, numLayers, kvBlockSize);

    private void LaunchPagedAttentionQ4_0(IntPtr dKPool, IntPtr dVPool, IntPtr dBlockTable, int pos, int modelLayer, int numLayers, int kvBlockSize)
        => LaunchPagedAttentionQuantized(_fnPagedAttnGqaQ4_0, "paged_attention_gqa_q4_0_kernel", dKPool, dVPool, dBlockTable, pos, modelLayer, numLayers, kvBlockSize);

    private void LaunchPagedAttentionBatchQ4_0(IntPtr dKPool, IntPtr dVPool, IntPtr dBlockTable, int startPos, int batchSize, int modelLayer, int numLayers, int kvBlockSize)
        => LaunchPagedAttentionBatchQuantized(_fnPagedAttnGqaBatchQ4_0, "paged_attention_gqa_batch_q4_0_kernel", dKPool, dVPool, dBlockTable, startPos, batchSize, modelLayer, numLayers, kvBlockSize);

    private void LaunchPagedKvStoreQ8_0(IntPtr dKPool, IntPtr dVPool, IntPtr dBlockTable, int pos, int modelLayer, int numLayers, int kvBlockSize)
        => LaunchPagedKvStoreQuantized(_fnPagedKvStoreQ8_0, "paged_kv_cache_store_q8_0_kernel", dKPool, dVPool, dBlockTable, pos, modelLayer, numLayers, kvBlockSize);

    private void LaunchPagedKvStoreBatchQ8_0(IntPtr dKPool, IntPtr dVPool, IntPtr dBlockTable, int startPos, int batchSize, int modelLayer, int numLayers, int kvBlockSize)
        => LaunchPagedKvStoreBatchQuantized(_fnPagedKvStoreBatchQ8_0, "paged_kv_cache_store_batch_q8_0_kernel", dKPool, dVPool, dBlockTable, startPos, batchSize, modelLayer, numLayers, kvBlockSize);

    private void LaunchPagedAttentionQ8_0(IntPtr dKPool, IntPtr dVPool, IntPtr dBlockTable, int pos, int modelLayer, int numLayers, int kvBlockSize)
        => LaunchPagedAttentionQuantized(_fnPagedAttnGqaQ8_0, "paged_attention_gqa_q8_0_kernel", dKPool, dVPool, dBlockTable, pos, modelLayer, numLayers, kvBlockSize);

    private void LaunchPagedAttentionBatchQ8_0(IntPtr dKPool, IntPtr dVPool, IntPtr dBlockTable, int startPos, int batchSize, int modelLayer, int numLayers, int kvBlockSize)
        => LaunchPagedAttentionBatchQuantized(_fnPagedAttnGqaBatchQ8_0, "paged_attention_gqa_batch_q8_0_kernel", dKPool, dVPool, dBlockTable, startPos, batchSize, modelLayer, numLayers, kvBlockSize);

    private bool CanUseSage2Prefill(int startPos, int batchSize, IntPtr dAttnSinks, int slidingWindow) =>
        PrefillPrecision == PrefillAttentionPrecision.Sage2
        && startPos == 0
        && batchSize >= 8
        && dAttnSinks == IntPtr.Zero
        && slidingWindow == 0
        && _headDim > 0
        && _headDim <= 512
        && (_headDim & 3) == 0
        && _fnSageSmoothKvMeans != IntPtr.Zero
        && _fnSagePrefillDp4a != IntPtr.Zero;

    private void EnsureSageScratch(int batchSize)
    {
        if (batchSize <= _sageScratchBatchCap && _dSageQPacked != IntPtr.Zero)
            return;

        DisposeSageScratch();

        int cap = Math.Max(batchSize, Math.Min(_effectiveBatchSize, 128));
        int words = _headDim >> 2;
        int kvHeadStride = _nHeadsKv * _headDim;
        _dSageQPacked = _gpu.AllocateDevice((nuint)((long)cap * _nHeads * words * sizeof(int)));
        _dSageQScales = _gpu.AllocateDevice((nuint)((long)cap * _nHeads * sizeof(float)));
        _dSageKPacked = _gpu.AllocateDevice((nuint)((long)cap * _nHeadsKv * words * sizeof(int)));
        _dSageKScales = _gpu.AllocateDevice((nuint)((long)cap * _nHeadsKv * sizeof(float)));
        _dSageMuK = _gpu.AllocateDevice((nuint)((long)kvHeadStride * sizeof(float)));
        _dSageMuV = _gpu.AllocateDevice((nuint)((long)kvHeadStride * sizeof(float)));
        _dSageVCentered = _gpu.AllocateDevice((nuint)((long)cap * kvHeadStride * sizeof(float)));
        _sageScratchBatchCap = cap;
    }

    private void DisposeSageScratch()
    {
        if (_gpu == null || _gpu.Handle == IntPtr.Zero) return;
        if (_dSageQPacked != IntPtr.Zero) { _gpu.FreeDevice(_dSageQPacked); _dSageQPacked = IntPtr.Zero; }
        if (_dSageQScales != IntPtr.Zero) { _gpu.FreeDevice(_dSageQScales); _dSageQScales = IntPtr.Zero; }
        if (_dSageKPacked != IntPtr.Zero) { _gpu.FreeDevice(_dSageKPacked); _dSageKPacked = IntPtr.Zero; }
        if (_dSageKScales != IntPtr.Zero) { _gpu.FreeDevice(_dSageKScales); _dSageKScales = IntPtr.Zero; }
        if (_dSageMuK != IntPtr.Zero) { _gpu.FreeDevice(_dSageMuK); _dSageMuK = IntPtr.Zero; }
        if (_dSageMuV != IntPtr.Zero) { _gpu.FreeDevice(_dSageMuV); _dSageMuV = IntPtr.Zero; }
        if (_dSageVCentered != IntPtr.Zero) { _gpu.FreeDevice(_dSageVCentered); _dSageVCentered = IntPtr.Zero; }
        _sageScratchBatchCap = 0;
    }

    private void DisposeSageAndFlatQuantResources()
    {
        DisposeSageScratch();
        if (_gpu == null || _gpu.Handle == IntPtr.Zero) return;
        if (_dFlatQuantPl != IntPtr.Zero) { _gpu.FreeDevice(_dFlatQuantPl); _dFlatQuantPl = IntPtr.Zero; }
        if (_dFlatQuantPr != IntPtr.Zero) { _gpu.FreeDevice(_dFlatQuantPr); _dFlatQuantPr = IntPtr.Zero; }
        if (_dFlatQuantPlPerLayer != null)
        {
            for (int i = 0; i < _dFlatQuantPlPerLayer.Length; i++)
            {
                if (_dFlatQuantPlPerLayer[i] != IntPtr.Zero)
                {
                    _gpu.FreeDevice(_dFlatQuantPlPerLayer[i]);
                    _dFlatQuantPlPerLayer[i] = IntPtr.Zero;
                }
            }
            _dFlatQuantPlPerLayer = null;
        }
        if (_dFlatQuantPrPerLayer != null)
        {
            for (int i = 0; i < _dFlatQuantPrPerLayer.Length; i++)
            {
                if (_dFlatQuantPrPerLayer[i] != IntPtr.Zero)
                {
                    _gpu.FreeDevice(_dFlatQuantPrPerLayer[i]);
                    _dFlatQuantPrPerLayer[i] = IntPtr.Zero;
                }
            }
            _dFlatQuantPrPerLayer = null;
        }
        _flatQuantPerLayerCount = 0;
        if (_dFlatQuantX != IntPtr.Zero) { _gpu.FreeDevice(_dFlatQuantX); _dFlatQuantX = IntPtr.Zero; }
        if (_dStrixeWhtDim != IntPtr.Zero) { _gpu.FreeDevice(_dStrixeWhtDim); _dStrixeWhtDim = IntPtr.Zero; }
        if (_dStrixeWhtFfn != IntPtr.Zero) { _gpu.FreeDevice(_dStrixeWhtFfn); _dStrixeWhtFfn = IntPtr.Zero; }
    }

    /// <summary>
    /// Executes zero-host-roundtrip GPU SageAttention2++ SmoothK INT8 <c>dp4a</c> + SmoothV causal prefill
    /// directly over <c>_dQBatch</c>, <c>_dKBatch</c>, <c>_dVBatch</c> into <c>_dAttnOutBatch</c>.
    /// </summary>
    private void LaunchSageAttention2PrefillBatch(int batchSize)
    {
        EnsureSageScratch(batchSize);

        IntPtr dQ = _dQBatch;
        IntPtr dK = _dKBatch;
        IntPtr dV = _dVBatch;
        IntPtr dOut = _dAttnOutBatch;
        IntPtr dQPacked = _dSageQPacked;
        IntPtr dQScales = _dSageQScales;
        IntPtr dKPacked = _dSageKPacked;
        IntPtr dKScales = _dSageKScales;
        IntPtr dMuK = _dSageMuK;
        IntPtr dMuV = _dSageMuV;
        IntPtr dVCentered = _dSageVCentered;
        int nHeadsQ = _nHeads;
        int nHeadsKv = _nHeadsKv;
        int headDim = _headDim;
        float attnScale = _attnScale;

        uint meanThreads = (uint)Math.Clamp(headDim, 32, 256);
        void** pMeanArgs = stackalloc void*[8];
        pMeanArgs[0] = &dK;
        pMeanArgs[1] = &dV;
        pMeanArgs[2] = &dMuK;
        pMeanArgs[3] = &dMuV;
        pMeanArgs[4] = &dVCentered;
        pMeanArgs[5] = &batchSize;
        pMeanArgs[6] = &nHeadsKv;
        pMeanArgs[7] = &headDim;
        CuDriver.Check(CuDriver.LaunchKernel(
            _fnSageSmoothKvMeans, (uint)nHeadsKv, 1, 1, meanThreads, 1, 1, 0, IntPtr.Zero, (IntPtr)pMeanArgs, IntPtr.Zero),
            "LaunchKernel(sage_attn2_smooth_kv_means_kernel)");

        void** pQArgs = stackalloc void*[6];
        pQArgs[0] = &dQ;
        pQArgs[1] = &dQPacked;
        pQArgs[2] = &dQScales;
        pQArgs[3] = &batchSize;
        pQArgs[4] = &nHeadsQ;
        pQArgs[5] = &headDim;
        CuDriver.Check(CuDriver.LaunchKernel(
            _fnSageQuantQ, (uint)batchSize, (uint)nHeadsQ, 1, 32u, 1, 1, 0, IntPtr.Zero, (IntPtr)pQArgs, IntPtr.Zero),
            "LaunchKernel(sage_attn2_quant_q_int8_kernel)");

        void** pKArgs = stackalloc void*[7];
        pKArgs[0] = &dK;
        pKArgs[1] = &dMuK;
        pKArgs[2] = &dKPacked;
        pKArgs[3] = &dKScales;
        pKArgs[4] = &batchSize;
        pKArgs[5] = &nHeadsKv;
        pKArgs[6] = &headDim;
        CuDriver.Check(CuDriver.LaunchKernel(
            _fnSageSmoothQuantK, (uint)batchSize, (uint)nHeadsKv, 1, 32u, 1, 1, 0, IntPtr.Zero, (IntPtr)pKArgs, IntPtr.Zero),
            "LaunchKernel(sage_attn2_smooth_quant_k_int8_kernel)");

        int causalInt = 1;
        int queryOffset = 0;
        void** pAttnArgs = stackalloc void*[15];
        pAttnArgs[0] = &dQPacked;
        pAttnArgs[1] = &dQScales;
        pAttnArgs[2] = &dKPacked;
        pAttnArgs[3] = &dKScales;
        pAttnArgs[4] = &dVCentered;
        pAttnArgs[5] = &dMuV;
        pAttnArgs[6] = &dOut;
        pAttnArgs[7] = &batchSize;
        pAttnArgs[8] = &batchSize;
        pAttnArgs[9] = &nHeadsQ;
        pAttnArgs[10] = &nHeadsKv;
        pAttnArgs[11] = &headDim;
        pAttnArgs[12] = &causalInt;
        pAttnArgs[13] = &queryOffset;
        pAttnArgs[14] = &attnScale;
        CuDriver.Check(CuDriver.LaunchKernel(
            _fnSagePrefillDp4a, (uint)batchSize, (uint)nHeadsQ, 1, 128u, 1, 1, 0, IntPtr.Zero, (IntPtr)pAttnArgs, IntPtr.Zero),
            "LaunchKernel(sage_attn2_prefill_int8_dp4a_kernel)");
    }

    private void LaunchFlatQuantKroneckerRotate(IntPtr dXIn, IntPtr dYOut, int localLayer = -1, int batchSize = 1, IntPtr hStream = default)
    {
        int m = _flatQuantM;
        int n = _flatQuantN;
        IntPtr dPl = (_dFlatQuantPlPerLayer != null && (uint)localLayer < (uint)_dFlatQuantPlPerLayer.Length && _dFlatQuantPlPerLayer[localLayer] != IntPtr.Zero)
            ? _dFlatQuantPlPerLayer[localLayer]
            : _dFlatQuantPl;
        IntPtr dPr = (_dFlatQuantPrPerLayer != null && (uint)localLayer < (uint)_dFlatQuantPrPerLayer.Length && _dFlatQuantPrPerLayer[localLayer] != IntPtr.Zero)
            ? _dFlatQuantPrPerLayer[localLayer]
            : _dFlatQuantPr;
        void** pArgs = stackalloc void*[7];
        pArgs[0] = &dXIn;
        pArgs[1] = &dPl;
        pArgs[2] = &dPr;
        pArgs[3] = &dYOut;
        pArgs[4] = &m;
        pArgs[5] = &n;
        pArgs[6] = &batchSize;
        uint sharedBytes = checked((uint)(m * n * sizeof(float)));
        CuDriver.Check(CuDriver.LaunchKernel(
            _fnFlatQuantKroneckerRotate, (uint)batchSize, 1, 1, 256u, 1, 1, sharedBytes, hStream, (IntPtr)pArgs, IntPtr.Zero),
            "LaunchKernel(flatquant_kronecker_rotate_kernel)");
    }

    private void LaunchWht64Transform(IntPtr dXIn, IntPtr dYOut, int kCols, int batchSize = 1, IntPtr hStream = default)
    {
        void** pArgs = stackalloc void*[4];
        pArgs[0] = &dXIn;
        pArgs[1] = &dYOut;
        pArgs[2] = &kCols;
        pArgs[3] = &batchSize;
        uint gridX = (uint)(kCols >> 6);
        CuDriver.Check(CuDriver.LaunchKernel(
            _fnWht64Transform, gridX, (uint)batchSize, 1, 32u, 1, 1, 0, hStream, (IntPtr)pArgs, IntPtr.Zero),
            "LaunchKernel(wht64_transform_f32_kernel)");
    }

    private bool CanUseStrixe2Htq2Dp4a(int kCols) =>
        _fnWht64ToQ8_64 != IntPtr.Zero && _fnGemvStrixe2Htq2Dp4a != IntPtr.Zero && kCols > 0 && (kCols & 63) == 0;

    /// <summary>
    /// Runs fused WHT-64 + Q8_64 quantization into the existing <paramref name="dQ8PackedBuf"/>
    /// (offset 0: <c>int8[batchSize * kCols]</c>; offset <c>batchSize * kCols</c>: <c>float[batchSize * (kCols / 64)]</c>).
    /// Fits cleanly inside the pre-allocated <c>float[kCols]</c> WHT scratch buffer (<c>1.0625 * K &lt; 4 * K</c>).
    /// </summary>
    private void LaunchWht64ToQ8_64(IntPtr dXIn, IntPtr dQ8PackedBuf, int kCols, int batchSize = 1, IntPtr hStream = default)
    {
        IntPtr dXQ8 = dQ8PackedBuf;
        IntPtr dXSc = dQ8PackedBuf + (nint)((long)batchSize * kCols);
        void** pArgs = stackalloc void*[5];
        pArgs[0] = &dXIn;
        pArgs[1] = &dXQ8;
        pArgs[2] = &dXSc;
        pArgs[3] = &kCols;
        pArgs[4] = &batchSize;
        uint gridX = (uint)(kCols >> 6);
        CuDriver.Check(CuDriver.LaunchKernel(
            _fnWht64ToQ8_64, gridX, (uint)batchSize, 1, 32u, 1, 1, 0, hStream, (IntPtr)pArgs, IntPtr.Zero),
            "LaunchKernel(wht64_to_q8_64_kernel)");
    }

    private void LaunchGemvStrixe2Htq2(IntPtr dQ2Plane, IntPtr dScalesPlane, IntPtr dXWht, IntPtr dYOut, int rows, int kCols, IntPtr hStream = default)
    {
        void** pArgs = stackalloc void*[6];
        pArgs[0] = &dQ2Plane;
        pArgs[1] = &dScalesPlane;
        pArgs[2] = &dXWht;
        pArgs[3] = &dYOut;
        pArgs[4] = &rows;
        pArgs[5] = &kCols;
        uint gridX = (uint)((rows + 3) / 4);
        CuDriver.Check(CuDriver.LaunchKernel(
            _fnGemvStrixe2Htq2, gridX, 1, 1, 128u, 1, 1, 0, hStream, (IntPtr)pArgs, IntPtr.Zero),
            "LaunchKernel(gemv_strixe2_htq2_kernel)");
    }

    private void LaunchGemvStrixe2Htq2Dp4a(IntPtr dQ2Plane, IntPtr dScalesPlane, IntPtr dQ8PackedBuf, IntPtr dYOut, int rows, int kCols, IntPtr hStream = default)
    {
        IntPtr dXQ8 = dQ8PackedBuf;
        IntPtr dXSc = dQ8PackedBuf + (nint)kCols;
        void** pArgs = stackalloc void*[7];
        pArgs[0] = &dQ2Plane;
        pArgs[1] = &dScalesPlane;
        pArgs[2] = &dXQ8;
        pArgs[3] = &dXSc;
        pArgs[4] = &dYOut;
        pArgs[5] = &rows;
        pArgs[6] = &kCols;
        uint gridX = (uint)((rows + 7) / 8);
        CuDriver.Check(CuDriver.LaunchKernel(
            _fnGemvStrixe2Htq2Dp4a, gridX, 1, 1, 128u, 1, 1, 0, hStream, (IntPtr)pArgs, IntPtr.Zero),
            "LaunchKernel(gemv_strixe2_htq2_dp4a_kernel)");
    }

    private void EnsureLeanAttnScratch()
    {
        if (_dLeanPartialM != IntPtr.Zero) return;
        int slots = checked(_nHeads * LeanMaxSplits);
        _dLeanPartialM = _gpu.AllocateDevice((nuint)((long)slots * sizeof(float)));
        _dLeanPartialL = _gpu.AllocateDevice((nuint)((long)slots * sizeof(float)));
        _dLeanPartialO = _gpu.AllocateDevice((nuint)((long)slots * _headDim * sizeof(float)));
        _dLeanTaskCounts = _gpu.AllocateDevice((nuint)((long)_nHeads * sizeof(uint)));
    }

    private void LaunchPagedKvStoreTq3(IntPtr dKPool, IntPtr dVPool, IntPtr dBlockTable, int pos, int modelLayer, int numLayers, int kvBlockSize)
    {
        if (!IsTurboQuant3HeadDimSupported(_headDim))
            throw new NotSupportedException($"TurboQuant3 requires head_dim in {{64, 128, 256, 512}} (got {_headDim}).");

        IntPtr dK = _dK;
        IntPtr dV = _dV;
        int nHeadsKv = _nHeadsKv;
        int headDim = _headDim;

        void** pArgs = stackalloc void*[11];
        pArgs[0] = &dK;
        pArgs[1] = &dV;
        pArgs[2] = &dKPool;
        pArgs[3] = &dVPool;
        pArgs[4] = &dBlockTable;
        pArgs[5] = &pos;
        pArgs[6] = &modelLayer;
        pArgs[7] = &numLayers;
        pArgs[8] = &nHeadsKv;
        pArgs[9] = &headDim;
        pArgs[10] = &kvBlockSize;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnPagedKvStoreTq3,
            (uint)_nHeadsKv, 1, 1,
            128u, 1, 1,
            0, IntPtr.Zero,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(paged_kv_cache_store_tq3_kernel)");
    }

    private void LaunchPagedKvStoreBatchTq3(IntPtr dKPool, IntPtr dVPool, IntPtr dBlockTable, int startPos, int batchSize, int modelLayer, int numLayers, int kvBlockSize)
    {
        if (!IsTurboQuant3HeadDimSupported(_headDim))
            throw new NotSupportedException($"TurboQuant3 requires head_dim in {{64, 128, 256, 512}} (got {_headDim}).");

        IntPtr dK = _dKBatch;
        IntPtr dV = _dVBatch;
        int nHeadsKv = _nHeadsKv;
        int headDim = _headDim;

        void** pArgs = stackalloc void*[12];
        pArgs[0] = &dK;
        pArgs[1] = &dV;
        pArgs[2] = &dKPool;
        pArgs[3] = &dVPool;
        pArgs[4] = &dBlockTable;
        pArgs[5] = &startPos;
        pArgs[6] = &batchSize;
        pArgs[7] = &modelLayer;
        pArgs[8] = &numLayers;
        pArgs[9] = &nHeadsKv;
        pArgs[10] = &headDim;
        pArgs[11] = &kvBlockSize;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnPagedKvStoreBatchTq3,
            (uint)_nHeadsKv, (uint)batchSize, 1,
            128u, 1, 1,
            0, IntPtr.Zero,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(paged_kv_cache_store_batch_tq3_kernel)");
    }

    private void LaunchPagedAttentionBatchTq3(IntPtr dKPool, IntPtr dVPool, IntPtr dBlockTable, int startPos, int batchSize, int modelLayer, int numLayers, int kvBlockSize, IntPtr dAttnSinks, int slidingWindow)
    {
        if (!IsTurboQuant3HeadDimSupported(_headDim))
            throw new NotSupportedException($"TurboQuant3 requires head_dim in {{64, 128, 256, 512}} (got {_headDim}).");

        IntPtr dQ = _dQBatch;
        IntPtr dOut = _dAttnOutBatch;
        int nHeadsQ = _nHeads;
        int nHeadsKv = _nHeadsKv;
        int headDim = _headDim;
        float attnScale = _attnScale;

        void** pArgs = stackalloc void*[16];
        pArgs[0] = &dQ;
        pArgs[1] = &dKPool;
        pArgs[2] = &dVPool;
        pArgs[3] = &dOut;
        pArgs[4] = &dBlockTable;
        pArgs[5] = &dAttnSinks;
        pArgs[6] = &startPos;
        pArgs[7] = &batchSize;
        pArgs[8] = &slidingWindow;
        pArgs[9] = &modelLayer;
        pArgs[10] = &numLayers;
        pArgs[11] = &nHeadsQ;
        pArgs[12] = &nHeadsKv;
        pArgs[13] = &headDim;
        pArgs[14] = &kvBlockSize;
        pArgs[15] = &attnScale;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnPagedAttnBatchTq3,
            (uint)_nHeads, (uint)batchSize, 1,
            128u, 1, 1,
            0, IntPtr.Zero,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(paged_attention_gqa_batch_tq3_kernel)");
    }

    private void LaunchPagedAttentionLeanStreamK(
        KvCachePrecision resolved,
        IntPtr dKPool,
        IntPtr dVPool,
        IntPtr dBlockTable,
        int pos,
        int modelLayer,
        int numLayers,
        int kvBlockSize,
        IntPtr dAttnSinks,
        int slidingWindow)
    {
        if (resolved == KvCachePrecision.TurboQuant3 && !IsTurboQuant3HeadDimSupported(_headDim))
            throw new NotSupportedException($"TurboQuant3 requires head_dim in {{64, 128, 256, 512}} (got {_headDim}).");

        EnsureLeanAttnScratch();

        int effectiveSpan = Math.Max(1, (slidingWindow > 0 && pos >= slidingWindow) ? slidingWindow : (pos + 1));
        int kvTile = effectiveSpan >= 2048 ? 256 : (effectiveSpan >= 512 ? 128 : 64);
        int tilesPerHead = (effectiveSpan + kvTile - 1) / kvTile;
        int numCtas;
        bool maySplit = false;
        if (tilesPerHead <= 1 || (!_useLeanAttnStreamK && resolved == KvCachePrecision.TurboQuant3))
        {
            numCtas = _nHeads;
        }
        else
        {
            int splitsPerHead = Math.Min(LeanMaxSplits, Math.Min(tilesPerHead, Math.Max(2, (128 + _nHeads - 1) / _nHeads)));
            numCtas = (int)Math.Min(256L, Math.Min((long)_nHeads * tilesPerHead, (long)_nHeads * splitsPerHead));
            maySplit = numCtas > _nHeads;
        }

        if (maySplit)
        {
            CuDriver.Check(CuDriver.MemsetD8Async(_dLeanTaskCounts, 0, (nuint)((long)_nHeads * sizeof(uint)), IntPtr.Zero), "MemsetD8Async(dLeanTaskCounts)");
        }

        IntPtr dQ = _dQ;
        IntPtr dOut = _dAttnOut;
        IntPtr dPartM = _dLeanPartialM;
        IntPtr dPartL = _dLeanPartialL;
        IntPtr dPartO = _dLeanPartialO;
        IntPtr dCounts = _dLeanTaskCounts;
        int nHeadsQ = _nHeads;
        int nHeadsKv = _nHeadsKv;
        int headDim = _headDim;
        int maxSplits = LeanMaxSplits;
        float attnScale = _attnScale;

        void** pArgs = stackalloc void*[22];
        pArgs[0] = &dQ;
        pArgs[1] = &dKPool;
        pArgs[2] = &dVPool;
        pArgs[3] = &dOut;
        pArgs[4] = &dBlockTable;
        pArgs[5] = &dAttnSinks;
        pArgs[6] = &dPartM;
        pArgs[7] = &dPartL;
        pArgs[8] = &dPartO;
        pArgs[9] = &dCounts;
        pArgs[10] = &pos;
        pArgs[11] = &slidingWindow;
        pArgs[12] = &modelLayer;
        pArgs[13] = &numLayers;
        pArgs[14] = &nHeadsQ;
        pArgs[15] = &nHeadsKv;
        pArgs[16] = &headDim;
        pArgs[17] = &kvBlockSize;
        pArgs[18] = &numCtas;
        pArgs[19] = &kvTile;
        pArgs[20] = &maxSplits;
        pArgs[21] = &attnScale;

        IntPtr fnStreamK = resolved switch
        {
            KvCachePrecision.TurboQuant3 => _fnPagedAttnTq3StreamK,
            KvCachePrecision.Q8_0 => _fnPagedAttnLeanStreamKQ8_0,
            _ => _fnPagedAttnLeanStreamKF16
        };

        CuDriver.Check(CuDriver.LaunchKernel(
            fnStreamK,
            (uint)numCtas, 1, 1,
            128u, 1, 1,
            0, IntPtr.Zero,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(paged_attention_lean_streamk)");

        if (maySplit)
        {
            int applyTq3Inv = resolved == KvCachePrecision.TurboQuant3 ? 1 : 0;
            void** pMergeArgs = stackalloc void*[10];
            pMergeArgs[0] = &dOut;
            pMergeArgs[1] = &dPartM;
            pMergeArgs[2] = &dPartL;
            pMergeArgs[3] = &dPartO;
            pMergeArgs[4] = &dCounts;
            pMergeArgs[5] = &dAttnSinks;
            pMergeArgs[6] = &nHeadsQ;
            pMergeArgs[7] = &headDim;
            pMergeArgs[8] = &maxSplits;
            pMergeArgs[9] = &applyTq3Inv;

            CuDriver.Check(CuDriver.LaunchKernel(
                _fnPagedAttnLeanMerge,
                (uint)_nHeads, 1, 1,
                128u, 1, 1,
                0, IntPtr.Zero,
                (IntPtr)pMergeArgs,
                IntPtr.Zero), "LaunchKernel(paged_attention_lean_merge_kernel)");
        }

        System.Threading.Interlocked.Increment(ref _leanAttnStreamKDispatches);
    }

    private void LaunchPagedAttentionTq3Single(
        IntPtr dKPool,
        IntPtr dVPool,
        IntPtr dBlockTable,
        int pos,
        int modelLayer,
        int numLayers,
        int kvBlockSize,
        IntPtr dAttnSinks,
        int slidingWindow,
        IntPtr hStream = default)
    {
        if (!IsTurboQuant3HeadDimSupported(_headDim))
            throw new NotSupportedException($"TurboQuant3 requires head_dim in {{64, 128, 256, 512}} (got {_headDim}).");

        IntPtr dQ = _dQ;
        IntPtr dOut = _dAttnOut;
        int nHeadsQ = _nHeads;
        int nHeadsKv = _nHeadsKv;
        int headDim = _headDim;
        float attnScale = _attnScale;

        void** pArgs = stackalloc void*[15];
        pArgs[0] = &dQ;
        pArgs[1] = &dKPool;
        pArgs[2] = &dVPool;
        pArgs[3] = &dOut;
        pArgs[4] = &dBlockTable;
        pArgs[5] = &dAttnSinks;
        pArgs[6] = &pos;
        pArgs[7] = &slidingWindow;
        pArgs[8] = &modelLayer;
        pArgs[9] = &numLayers;
        pArgs[10] = &nHeadsQ;
        pArgs[11] = &nHeadsKv;
        pArgs[12] = &headDim;
        pArgs[13] = &kvBlockSize;
        pArgs[14] = &attnScale;

        CuDriver.Check(CuDriver.LaunchKernel(
            _fnPagedAttnTq3Single,
            (uint)_nHeads, 1, 1,
            128u, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(paged_attention_tq3_single_kernel)");
    }

    private void LaunchPagedKvStoreDpos(
        IntPtr dKPool,
        IntPtr dVPool,
        IntPtr dBlockTable,
        IntPtr dPos,
        int modelLayer,
        int numLayers,
        int kvBlockSize,
        KvCachePrecision resolvedPrecision,
        IntPtr hStream)
    {
        IntPtr dK = _dK;
        IntPtr dV = _dV;
        int nHeadsKv = _nHeadsKv;
        int headDim = _headDim;
        int vHeadDim = _headDim;

        switch (resolvedPrecision)
        {
            case KvCachePrecision.Fp16:
            {
                int total = nHeadsKv * headDim;
                uint threads = 256;
                uint gridSize = (uint)((total + (int)threads - 1) / (int)threads);
                void** pArgs = stackalloc void*[12];
                pArgs[0] = &dK;
                pArgs[1] = &dV;
                pArgs[2] = &dKPool;
                pArgs[3] = &dVPool;
                pArgs[4] = &dBlockTable;
                pArgs[5] = &dPos;
                pArgs[6] = &modelLayer;
                pArgs[7] = &numLayers;
                pArgs[8] = &nHeadsKv;
                pArgs[9] = &headDim;
                pArgs[10] = &vHeadDim;
                pArgs[11] = &kvBlockSize;
                CuDriver.Check(CuDriver.LaunchKernel(
                    _fnPagedKvStoreF16Dpos, gridSize, 1, 1, threads, 1, 1, 0, hStream, (IntPtr)pArgs, IntPtr.Zero),
                    "LaunchKernel(paged_kv_cache_store_f16_dpos)");
                break;
            }
            case KvCachePrecision.Q8_0:
            case KvCachePrecision.Q4_0:
            {
                int maxBlocksPerHead = (headDim + 31) / 32;
                int totalWarps = nHeadsKv * maxBlocksPerHead;
                uint threads = 256;
                uint gridSize = (uint)((totalWarps + 7) / 8);
                void** pArgs = stackalloc void*[12];
                pArgs[0] = &dK;
                pArgs[1] = &dV;
                pArgs[2] = &dKPool;
                pArgs[3] = &dVPool;
                pArgs[4] = &dBlockTable;
                pArgs[5] = &dPos;
                pArgs[6] = &modelLayer;
                pArgs[7] = &numLayers;
                pArgs[8] = &nHeadsKv;
                pArgs[9] = &headDim;
                pArgs[10] = &vHeadDim;
                pArgs[11] = &kvBlockSize;
                IntPtr fn = resolvedPrecision == KvCachePrecision.Q8_0 ? _fnPagedKvStoreQ8_0Dpos : _fnPagedKvStoreQ4_0Dpos;
                CuDriver.Check(CuDriver.LaunchKernel(
                    fn, gridSize, 1, 1, threads, 1, 1, 0, hStream, (IntPtr)pArgs, IntPtr.Zero),
                    "LaunchKernel(paged_kv_cache_store_quant_dpos)");
                break;
            }
            case KvCachePrecision.TurboQuant3:
            {
                if (!IsTurboQuant3HeadDimSupported(_headDim))
                    throw new NotSupportedException($"TurboQuant3 requires head_dim in {{64, 128, 256, 512}} (got {_headDim}).");
                void** pArgs = stackalloc void*[11];
                pArgs[0] = &dK;
                pArgs[1] = &dV;
                pArgs[2] = &dKPool;
                pArgs[3] = &dVPool;
                pArgs[4] = &dBlockTable;
                pArgs[5] = &dPos;
                pArgs[6] = &modelLayer;
                pArgs[7] = &numLayers;
                pArgs[8] = &nHeadsKv;
                pArgs[9] = &headDim;
                pArgs[10] = &kvBlockSize;
                CuDriver.Check(CuDriver.LaunchKernel(
                    _fnPagedKvStoreTq3Dpos, (uint)nHeadsKv, 1, 1, 128u, 1, 1, 0, hStream, (IntPtr)pArgs, IntPtr.Zero),
                    "LaunchKernel(paged_kv_cache_store_tq3_dpos)");
                break;
            }
            default:
                throw new NotSupportedException($"Unsupported paged KV precision: {resolvedPrecision}");
        }
    }

    private void LaunchPagedAttentionDpos(
        IntPtr dKPool,
        IntPtr dVPool,
        IntPtr dBlockTable,
        IntPtr dPos,
        int modelLayer,
        int numLayers,
        int kvBlockSize,
        KvCachePrecision resolvedPrecision,
        IntPtr dAttnSinks,
        int slidingWindow,
        bool useStreamK,
        int streamKTile,
        int streamKCtas,
        IntPtr hStream)
    {
        IntPtr dQ = _dQ;
        IntPtr dOut = _dAttnOut;
        int nHeadsQ = _nHeads;
        int nHeadsKv = _nHeadsKv;
        int headDim = _headDim;
        int vHeadDim = _headDim;
        float attnScale = _attnScale;

        // SWA layers with bounded window <= threshold always use lean single-CTA _dpos kernels
        int streamKMinWindow = resolvedPrecision == KvCachePrecision.TurboQuant3 ? Math.Min(_leanAttnMinSeq, 256) : _leanAttnMinSeq;
        bool layerUsesStreamK = useStreamK
            && (slidingWindow <= 0 || slidingWindow > streamKMinWindow)
            && resolvedPrecision is KvCachePrecision.TurboQuant3 or KvCachePrecision.Fp16 or KvCachePrecision.Q8_0
            && _headDim <= 512;

        if (layerUsesStreamK)
        {
            if (resolvedPrecision == KvCachePrecision.TurboQuant3 && !IsTurboQuant3HeadDimSupported(_headDim))
                throw new NotSupportedException($"TurboQuant3 requires head_dim in {{64, 128, 256, 512}} (got {_headDim}).");

            EnsureLeanAttnScratch();
            int numCtas = Math.Max(_nHeads, streamKCtas);
            int kvTile = Math.Max(64, streamKTile);
            bool maySplit = numCtas > _nHeads;

            if (maySplit)
            {
                CuDriver.Check(CuDriver.MemsetD8Async(_dLeanTaskCounts, 0, (nuint)((long)_nHeads * sizeof(uint)), hStream), "MemsetD8Async(dLeanTaskCounts_graph)");
            }

            IntPtr dPartM = _dLeanPartialM;
            IntPtr dPartL = _dLeanPartialL;
            IntPtr dPartO = _dLeanPartialO;
            IntPtr dCounts = _dLeanTaskCounts;
            int maxSplits = LeanMaxSplits;

            void** pArgs = stackalloc void*[22];
            pArgs[0] = &dQ;
            pArgs[1] = &dKPool;
            pArgs[2] = &dVPool;
            pArgs[3] = &dOut;
            pArgs[4] = &dBlockTable;
            pArgs[5] = &dAttnSinks;
            pArgs[6] = &dPartM;
            pArgs[7] = &dPartL;
            pArgs[8] = &dPartO;
            pArgs[9] = &dCounts;
            pArgs[10] = &dPos;
            pArgs[11] = &slidingWindow;
            pArgs[12] = &modelLayer;
            pArgs[13] = &numLayers;
            pArgs[14] = &nHeadsQ;
            pArgs[15] = &nHeadsKv;
            pArgs[16] = &headDim;
            pArgs[17] = &kvBlockSize;
            pArgs[18] = &numCtas;
            pArgs[19] = &kvTile;
            pArgs[20] = &maxSplits;
            pArgs[21] = &attnScale;

            IntPtr fnStreamK = resolvedPrecision switch
            {
                KvCachePrecision.TurboQuant3 => _fnPagedAttnTq3StreamKDpos,
                KvCachePrecision.Q8_0 => _fnPagedAttnLeanStreamKQ8_0Dpos,
                _ => _fnPagedAttnLeanStreamKF16Dpos
            };

            CuDriver.Check(CuDriver.LaunchKernel(
                fnStreamK, (uint)numCtas, 1, 1, 128u, 1, 1, 0, hStream, (IntPtr)pArgs, IntPtr.Zero),
                "LaunchKernel(paged_attention_lean_streamk_dpos)");

            if (maySplit)
            {
                int applyTq3Inv = resolvedPrecision == KvCachePrecision.TurboQuant3 ? 1 : 0;
                void** pMergeArgs = stackalloc void*[10];
                pMergeArgs[0] = &dOut;
                pMergeArgs[1] = &dPartM;
                pMergeArgs[2] = &dPartL;
                pMergeArgs[3] = &dPartO;
                pMergeArgs[4] = &dCounts;
                pMergeArgs[5] = &dAttnSinks;
                pMergeArgs[6] = &nHeadsQ;
                pMergeArgs[7] = &headDim;
                pMergeArgs[8] = &maxSplits;
                pMergeArgs[9] = &applyTq3Inv;

                CuDriver.Check(CuDriver.LaunchKernel(
                    _fnPagedAttnLeanMerge, (uint)_nHeads, 1, 1, 128u, 1, 1, 0, hStream, (IntPtr)pMergeArgs, IntPtr.Zero),
                    "LaunchKernel(paged_attention_lean_merge_graph)");
            }
            return;
        }

        if (resolvedPrecision == KvCachePrecision.TurboQuant3)
        {
            if (!IsTurboQuant3HeadDimSupported(_headDim))
                throw new NotSupportedException($"TurboQuant3 requires head_dim in {{64, 128, 256, 512}} (got {_headDim}).");

            void** pTqArgs = stackalloc void*[15];
            pTqArgs[0] = &dQ;
            pTqArgs[1] = &dKPool;
            pTqArgs[2] = &dVPool;
            pTqArgs[3] = &dOut;
            pTqArgs[4] = &dBlockTable;
            pTqArgs[5] = &dAttnSinks;
            pTqArgs[6] = &dPos;
            pTqArgs[7] = &slidingWindow;
            pTqArgs[8] = &modelLayer;
            pTqArgs[9] = &numLayers;
            pTqArgs[10] = &nHeadsQ;
            pTqArgs[11] = &nHeadsKv;
            pTqArgs[12] = &headDim;
            pTqArgs[13] = &kvBlockSize;
            pTqArgs[14] = &attnScale;

            CuDriver.Check(CuDriver.LaunchKernel(
                _fnPagedAttnTq3SingleDpos, (uint)_nHeads, 1, 1, 128u, 1, 1, 0, hStream, (IntPtr)pTqArgs, IntPtr.Zero),
                "LaunchKernel(paged_attention_tq3_single_dpos)");
            return;
        }

        IntPtr fnExt = resolvedPrecision switch
        {
            KvCachePrecision.Fp16 => _fnPagedAttnGqaF16ExtDpos,
            KvCachePrecision.Q8_0 => _fnPagedAttnGqaQ8_0ExtDpos,
            KvCachePrecision.Q4_0 => _fnPagedAttnGqaQ4_0ExtDpos,
            _ => throw new NotSupportedException($"Unsupported paged KV precision: {resolvedPrecision}")
        };

        uint threads = (resolvedPrecision is KvCachePrecision.Fp16 or KvCachePrecision.Q8_0 && _headDim <= 128)
            ? 256u
            : GetAttentionBlockSize(_headDim, _headDim);

        void** pExtArgs = stackalloc void*[16];
        pExtArgs[0] = &dQ;
        pExtArgs[1] = &dKPool;
        pExtArgs[2] = &dVPool;
        pExtArgs[3] = &dOut;
        pExtArgs[4] = &dBlockTable;
        pExtArgs[5] = &dAttnSinks;
        pExtArgs[6] = &dPos;
        pExtArgs[7] = &slidingWindow;
        pExtArgs[8] = &modelLayer;
        pExtArgs[9] = &numLayers;
        pExtArgs[10] = &nHeadsQ;
        pExtArgs[11] = &nHeadsKv;
        pExtArgs[12] = &headDim;
        pExtArgs[13] = &vHeadDim;
        pExtArgs[14] = &kvBlockSize;
        pExtArgs[15] = &attnScale;

        CuDriver.Check(CuDriver.LaunchKernel(
            fnExt, (uint)_nHeads, 1, 1, threads, 1, 1, 0, hStream, (IntPtr)pExtArgs, IntPtr.Zero),
            "LaunchKernel(paged_attention_gqa_ext_dpos)");
    }
}
