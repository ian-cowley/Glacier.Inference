// Glacier.Inference Native AMD ROCm / HIP Compatibility Header (RDNA 3.5 gfx1150 Wave32)
// Maps CUDA wave-level intrinsics and headers cleanly to wave32 HIP without altering CUDA builds.
#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <string.h>

#ifndef __GLACIER_HIP_SHFL_COMPAT__
#define __GLACIER_HIP_SHFL_COMPAT__
#define __shfl_down_sync(mask, val, delta) __shfl_down((val), (delta), 32)
#define __shfl_xor_sync(mask, val, laneMask) __shfl_xor((val), (laneMask), 32)
#define __shfl_sync(mask, val, srcLane) __shfl((val), (srcLane), 32)
#endif
