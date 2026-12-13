#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

echo "==================================================="
echo "Glacier.Inference AMD HIP Multi-Arch Bundle Builder"
echo "==================================================="

if ! command -v hipcc &> /dev/null; then
    echo "[ERROR] hipcc not found in PATH."
    exit 1
fi

ARCHES=(gfx1150 gfx1100 gfx1200 gfx90a gfx942)
OFFLOAD_FLAGS=()
for arch in "${ARCHES[@]}"; do
    OFFLOAD_FLAGS+=("--offload-arch=${arch}")
done

echo "[INFO] Verifying per-target Wave32 (gfx1150/gfx1100/gfx1200) & Wave64 (gfx90a/gfx942) compilation..."
for arch in "${ARCHES[@]}"; do
    echo "  -> Checking ${arch}..."
    hipcc --genco --offload-arch="${arch}" -mcode-object-version=5 -O3 -D__HIP_PLATFORM_AMD__ -I. kernels_hip.cpp -o "/tmp/glacier_inf_${arch}.hsaco"
    rm -f "/tmp/glacier_inf_${arch}.hsaco"
done

echo "[INFO] Building unified multi-arch .hsaco offload bundle (Code Object V5 for Windows + Linux compatibility)..."
hipcc --genco "${OFFLOAD_FLAGS[@]}" -mcode-object-version=5 -O3 -D__HIP_PLATFORM_AMD__ -I. kernels_hip.cpp -o kernels_gfx1150.hsaco

echo "[SUCCESS] Successfully built kernels_gfx1150.hsaco ($(wc -c < kernels_gfx1150.hsaco) bytes)."
