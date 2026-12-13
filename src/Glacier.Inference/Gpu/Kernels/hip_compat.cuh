// Glacier.Inference Native AMD ROCm / HIP Compatibility Header (Multi-Arch Wave32 + Wave64)
// Maps CUDA wave-level intrinsics and ISA guards cleanly to RDNA2/RDNA3/RDNA3.5/RDNA4/CDNA without altering CUDA builds.
#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <string.h>

#if defined(__AMDGCN_WAVEFRONT_SIZE__)
#define GLACIER_HIP_WAVEFRONT_SIZE __AMDGCN_WAVEFRONT_SIZE__
#elif defined(__AMDGCN_WAVEFRONT_SIZE)
#define GLACIER_HIP_WAVEFRONT_SIZE __AMDGCN_WAVEFRONT_SIZE
#elif defined(__GFX9__)
#define GLACIER_HIP_WAVEFRONT_SIZE 64
#else
#define GLACIER_HIP_WAVEFRONT_SIZE 32
#endif

// RDNA 3 / 3.5 (gfx11xx) Wave32 WMMA ISA guard; RDNA2/RDNA4/CDNA fall back cleanly.
#if defined(__GFX11__) || defined(__gfx11__)
#define GLACIER_HIP_HAS_RDNA3_WMMA 1
#else
#define GLACIER_HIP_HAS_RDNA3_WMMA 0
#endif

// RDNA 3 / 3.5 / 4 (gfx11xx, gfx12xx) support dot8 (__builtin_amdgcn_sudot4).
#if defined(__GFX11__) || defined(__GFX12__) || defined(__gfx11__) || defined(__gfx12__)
#define GLACIER_HIP_HAS_SUDOT4 1
#else
#define GLACIER_HIP_HAS_SUDOT4 0
#endif

// CDNA / RDNA 2 (gfx906+, gfx90a, gfx942, gfx1030) support signed dot4 (__builtin_amdgcn_sdot4).
#if defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__) || defined(__gfx942__) || defined(__gfx1030__)
#define GLACIER_HIP_HAS_SDOT4 1
#else
#define GLACIER_HIP_HAS_SDOT4 0
#endif

__device__ __forceinline__ int glacier_wave_size() {
    return (int)warpSize;
}

template <typename T>
__device__ __forceinline__ T glacier_wave_shfl_down(T val, unsigned int delta) {
    return __shfl_down(val, delta, (int)warpSize);
}

template <typename T>
__device__ __forceinline__ T glacier_wave_shfl_xor(T val, int lane_mask) {
    return __shfl_xor(val, lane_mask, (int)warpSize);
}

template <typename T>
__device__ __forceinline__ T glacier_wave_shfl(T val, int src_lane) {
    return __shfl(val, src_lane, (int)warpSize);
}

template <typename T>
__device__ __forceinline__ T glacier_subwarp_shfl_down(T val, unsigned int delta, int width) {
    return __shfl_down(val, delta, width);
}

template <typename T>
__device__ __forceinline__ T glacier_subwarp_shfl_xor(T val, int lane_mask, int width) {
    return __shfl_xor(val, lane_mask, width);
}

template <typename T>
__device__ __forceinline__ T glacier_subwarp_shfl(T val, int src_lane, int width) {
    return __shfl(val, src_lane, width);
}

#ifndef __GLACIER_HIP_SHFL_COMPAT__
#define __GLACIER_HIP_SHFL_COMPAT__
#define __shfl_down_sync(mask, val, delta) glacier_wave_shfl_down((val), (delta))
#define __shfl_xor_sync(mask, val, laneMask) glacier_wave_shfl_xor((val), (laneMask))
#define __shfl_sync(mask, val, srcLane) glacier_wave_shfl((val), (srcLane))
#endif
