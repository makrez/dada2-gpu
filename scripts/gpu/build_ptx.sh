#!/usr/bin/env bash
set -euo pipefail

# Compile crates/dada2-cuda/kernels/homo_align.cu into prebuilt PTX files
# under crates/dada2-cuda/ptx/ using the same flags as build.rs (-O3, no fast-math).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
CU_FILE="$REPO_DIR/crates/dada2-cuda/kernels/homo_align.cu"
PTX_DIR="$REPO_DIR/crates/dada2-cuda/ptx"

if [ ! -f "$CU_FILE" ]; then
  echo "ERROR: Kernel source not found: $CU_FILE" >&2
  exit 1
fi

if [ -n "${NVCC:-}" ]; then
  NVCC_CMD=("$NVCC")
elif command -v nvcc >/dev/null 2>&1; then
  NVCC_CMD=(nvcc)
elif command -v mamba >/dev/null 2>&1 && mamba env list | awk '!/^#/ && NF {print $1}' | grep -Fxq "cuda-dev"; then
  NVCC_CMD=(mamba run -n cuda-dev nvcc)
else
  echo "ERROR: nvcc not found on PATH and 'cuda-dev' mamba environment not available." >&2
  exit 1
fi

NVCC_VER_OUT="$("${NVCC_CMD[@]}" --version)"
NVCC_VER="$(printf '%s\n' "$NVCC_VER_OUT" | grep -oE 'release [0-9]+\.[0-9]+' | head -n1 | grep -oE '[0-9]+\.[0-9]+' || true)"
if [ -z "$NVCC_VER" ]; then
  echo "ERROR: Could not parse CUDA release version from nvcc --version." >&2
  exit 1
fi

mkdir -p "$PTX_DIR"

TARGETS=(
  "sm_70:homo_align_sm70.ptx"
  "sm_75:homo_align_sm75.ptx"
  "sm_80:homo_align_sm80.ptx"
  "sm_86:homo_align_sm86.ptx"
  "sm_89:homo_align_sm89.ptx"
  "compute_80:homo_align_compute80.ptx"
)

echo "Building prebuilt PTX with ${NVCC_CMD[*]} (CUDA $NVCC_VER)..."
for entry in "${TARGETS[@]}"; do
  arch="${entry%%:*}"
  name="${entry#*:}"
  echo "  -> $name (-arch=$arch)"
  "${NVCC_CMD[@]}" -O3 -ptx "-arch=$arch" "$CU_FILE" -o "$PTX_DIR/$name"
done

sha256sum "$CU_FILE" | awk '{print $1}' > "$PTX_DIR/SOURCE_SHA256"
printf '%s\n' "$NVCC_VER" > "$PTX_DIR/NVCC_VERSION"
(
  cd "$PTX_DIR"
  LC_ALL=C sha256sum homo_align_*.ptx > SHA256SUMS
)

echo "Done. Wrote PTX files, SOURCE_SHA256, NVCC_VERSION ($NVCC_VER), and SHA256SUMS to $PTX_DIR"
