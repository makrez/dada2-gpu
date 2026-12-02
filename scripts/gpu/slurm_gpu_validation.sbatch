#!/usr/bin/env bash
# ==============================================================================
# SLURM GPU validation job for dada2-gpu (configured for pgputest / NVIDIA L40S)
#
# Before running:
#   1. Default ENV_MODE="system" uses the system Rust toolchain (`cargo`) and
#      prebuilt PTX if `nvcc` is missing or < 11.8 (no CUDA toolkit/conda/module
#      needed). Optional ENV_MODE="conda" or ENV_MODE="module" are still supported.
#   2. For batch submission, create the SLURM log directory first (required by
#      #SBATCH --output=logs/%x_%j.out):
#        mkdir -p logs
#   3. Submit from repo root:
#        sbatch scripts/gpu/slurm_gpu_validation.sbatch
#      Or run interactively inside an `srun --pty` allocation:
#        bash scripts/gpu/slurm_gpu_validation.sbatch
# ==============================================================================

#SBATCH --job-name=dada2gpu-val
#SBATCH --partition=pgputest
#SBATCH --gres=gpu:nvidia_l40s:1         # Validation uses 1 GPU (4 is possible on pgputest, but unnecessary)
#SBATCH --cpus-per-task=20
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
# #SBATCH --account=<ACCOUNT>            # OPTIONAL: uncomment and replace <ACCOUNT> if your cluster requires an account

set -euo pipefail

# ------------------------------------------------------------------------------
# User-editable configuration
# ------------------------------------------------------------------------------
# Select environment setup mode: "system" (default), "conda", or "module"
ENV_MODE="${ENV_MODE:-system}"

# Used when ENV_MODE=module (replace placeholders with cluster module names; requires CUDA >= 11.8)
CUDA_MODULE="${CUDA_MODULE:-<CUDA_12_MODULE>}"   # e.g. cuda/12.6 or cudatoolkit/12.6
RUST_MODULE="${RUST_MODULE:-}"                   # OPTIONAL: e.g. rust/1.82 (leave empty if using rustup in $HOME)

# Used when ENV_MODE=conda
CONDA_ENV="${CONDA_ENV:-cuda-dev}"
CREATE_ENV="${CREATE_ENV:-0}"                    # Set to 1 to auto-create CONDA_ENV if missing
CUDA_VERSION="${CUDA_VERSION:-}"                 # Optional X.Y override; defaults to driver CUDA version capped at 12.6

# Repository directory (defaults to SLURM_SUBMIT_DIR, else repo root resolved from script path)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_REPO_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR:-$DEFAULT_REPO_DIR}}"

# Optional: place Cargo build artifacts in node-local scratch ($TMPDIR) when available.
# Set to 0 to always build in $REPO_DIR/target.
USE_SCRATCH_TARGET="${USE_SCRATCH_TARGET:-1}"

# ------------------------------------------------------------------------------
# Job metadata & GPU diagnostics
# ------------------------------------------------------------------------------
JOB_ID="${SLURM_JOB_ID:-interactive_$(date +%Y%m%d_%H%M%S)}"
cd "$REPO_DIR"

RESULT_DIR="$REPO_DIR/results_gpu/$JOB_ID"
mkdir -p "$RESULT_DIR"

{
  echo "=== Job & Host Info ==="
  echo "Hostname: $(hostname)"
  echo "Date:     $(date -Iseconds)"
  echo "Job ID:   $JOB_ID"
  echo "Partition:${SLURM_JOB_PARTITION:-n/a}"
  echo "Nodelist: ${SLURM_NODELIST:-n/a}"
  echo "CPUs:     ${SLURM_CPUS_PER_TASK:-n/a}"
  echo "ENV_MODE: $ENV_MODE"
  echo "REPO_DIR: $REPO_DIR"
  echo ""
  echo "=== nvidia-smi ==="
  nvidia-smi
  echo ""
  echo "=== nvidia-smi CSV ==="
  nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv
} | tee "$RESULT_DIR/env_and_gpu.txt"

ver_to_int() {
  local v="$1"
  local maj min
  maj="${v%%.*}"
  min="${v#*.}"
  min="${min%%.*}"
  echo $(( 10#$maj * 1000 + 10#$min ))
}

DRIVER_CUDA_VERSION="$(grep -oE 'CUDA (UMD )?Version:[[:space:]]*[0-9]+\.[0-9]+' "$RESULT_DIR/env_and_gpu.txt" | head -n1 | grep -oE '[0-9]+\.[0-9]+' || true)"
if [ -z "$DRIVER_CUDA_VERSION" ]; then
  echo "WARNING: Could not parse 'CUDA Version: X.Y' or 'CUDA UMD Version: X.Y' from nvidia-smi output; skipping driver CUDA version check." >&2
fi

# Default CUDA_VERSION (used only when ENV_MODE=conda and CREATE_ENV=1) to driver version capped at 12.6
if [ -z "${CUDA_VERSION:-}" ]; then
  if [ -n "$DRIVER_CUDA_VERSION" ] && [ "$(ver_to_int "$DRIVER_CUDA_VERSION")" -le "$(ver_to_int "12.6")" ]; then
    CUDA_VERSION="$DRIVER_CUDA_VERSION"
  else
    CUDA_VERSION="12.6"
  fi
fi

# ------------------------------------------------------------------------------
# Environment setup (system, conda, or module) + Rust fallback
# ------------------------------------------------------------------------------
case "$ENV_MODE" in
  system)
    ;;
  module)
    if ! command -v module >/dev/null 2>&1; then
      if [ -f /etc/profile.d/modules.sh ]; then
        # shellcheck disable=SC1091
        source /etc/profile.d/modules.sh
      elif [ -f /usr/share/Modules/init/bash ]; then
        # shellcheck disable=SC1091
        source /usr/share/Modules/init/bash
      fi
    fi
    if [ "$CUDA_MODULE" = "<CUDA_12_MODULE>" ]; then
      echo "ERROR: ENV_MODE=module selected, but CUDA_MODULE is still '<CUDA_12_MODULE>'." >&2
      echo "Edit CUDA_MODULE in $REPO_DIR/scripts/gpu/slurm_gpu_validation.sbatch (or pass --export=ALL,CUDA_MODULE=cuda/12.6)." >&2
      exit 2
    fi
    module load "$CUDA_MODULE"
    if [ -n "$RUST_MODULE" ] && [ "$RUST_MODULE" != "<RUST_MODULE>" ]; then
      module load "$RUST_MODULE"
    fi
    ;;
  conda)
    CONDA_CMD=""
    if command -v mamba >/dev/null 2>&1; then
      eval "$(mamba shell hook --shell bash)"
      CONDA_CMD="mamba"
    elif command -v conda >/dev/null 2>&1; then
      eval "$(conda shell.bash hook)"
      CONDA_CMD="conda"
    elif [ -f "$HOME/miniforge3/etc/profile.d/conda.sh" ]; then
      # shellcheck disable=SC1091
      source "$HOME/miniforge3/etc/profile.d/conda.sh"
      if [ -f "$HOME/miniforge3/etc/profile.d/mamba.sh" ]; then
        # shellcheck disable=SC1091
        source "$HOME/miniforge3/etc/profile.d/mamba.sh"
      fi
      CONDA_CMD="$(command -v mamba >/dev/null 2>&1 && echo mamba || echo conda)"
    elif [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
      # shellcheck disable=SC1091
      source "$HOME/miniconda3/etc/profile.d/conda.sh"
      CONDA_CMD="conda"
    else
      echo "ERROR: ENV_MODE=conda selected, but neither mamba nor conda was found." >&2
      echo "Install Miniforge in \$HOME on a login node (with internet access):" >&2
      echo "  curl -L -O https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh" >&2
      echo "  bash Miniforge3-Linux-x86_64.sh -b -p \"\$HOME/miniforge3\"" >&2
      exit 2
    fi

    if ! "$CONDA_CMD" env list | awk '!/^#/ && NF {print $1}' | grep -Fxq "$CONDA_ENV"; then
      if [ "$CREATE_ENV" = "1" ]; then
        echo "Conda env '$CONDA_ENV' not found; creating with cuda-version=$CUDA_VERSION via $CONDA_CMD..."
        "$CONDA_CMD" create -y -n "$CONDA_ENV" -c conda-forge \
          cuda-nvcc cuda-cudart-dev "cuda-version=${CUDA_VERSION}" rust
      else
        echo "ERROR: Conda env '$CONDA_ENV' does not exist." >&2
        echo "Create it on a login node:" >&2
        echo "  $CONDA_CMD create -n $CONDA_ENV -c conda-forge cuda-nvcc cuda-cudart-dev cuda-version=$CUDA_VERSION rust" >&2
        echo "Or re-submit with CREATE_ENV=1 (e.g. sbatch --export=ALL,CREATE_ENV=1 ...)." >&2
        exit 2
      fi
    fi

    if [ "$CONDA_CMD" = "mamba" ]; then
      mamba activate "$CONDA_ENV"
    else
      conda activate "$CONDA_ENV"
    fi
    ;;
  *)
    echo "ERROR: Unsupported ENV_MODE='$ENV_MODE'. Expected 'system', 'conda', or 'module'." >&2
    exit 2
    ;;
esac

# Ensure cargo is available (fallback: rustup in $HOME)
if ! command -v cargo >/dev/null 2>&1; then
  if [ -f "$HOME/.cargo/env" ]; then
    # shellcheck disable=SC1091
    source "$HOME/.cargo/env"
  elif [ -d "$HOME/.cargo/bin" ]; then
    export PATH="$HOME/.cargo/bin:$PATH"
  fi
fi

if ! command -v cargo >/dev/null 2>&1; then
  echo "ERROR: 'cargo' not found in PATH (even after checking \$HOME/.cargo/env)." >&2
  echo "Install Rust via rustup (https://rustup.rs) or load a Rust module / conda env." >&2
  exit 2
fi

# Decide whether to compile CUDA kernels from source or use prebuilt PTX
NVCC_VERSION=""
if [ "${DADA2_CUDA_USE_PREBUILT_PTX:-0}" = "1" ]; then
  echo "DADA2_CUDA_USE_PREBUILT_PTX=1 already set; using prebuilt PTX." | tee -a "$RESULT_DIR/env_and_gpu.txt"
elif ! command -v nvcc >/dev/null 2>&1; then
  export DADA2_CUDA_USE_PREBUILT_PTX=1
  echo "nvcc not found on PATH; exporting DADA2_CUDA_USE_PREBUILT_PTX=1 (using prebuilt PTX)." | tee -a "$RESULT_DIR/env_and_gpu.txt"
else
  NVCC_VERSION="$(nvcc --version | grep -oE 'release [0-9]+\.[0-9]+' | head -n1 | grep -oE '[0-9]+\.[0-9]+' || true)"
  if [ -z "$NVCC_VERSION" ]; then
    export DADA2_CUDA_USE_PREBUILT_PTX=1
    echo "WARNING: Could not parse 'nvcc --version'; exporting DADA2_CUDA_USE_PREBUILT_PTX=1 (using prebuilt PTX)." | tee -a "$RESULT_DIR/env_and_gpu.txt"
  elif [ "$(ver_to_int "$NVCC_VERSION")" -lt "$(ver_to_int "11.8")" ]; then
    export DADA2_CUDA_USE_PREBUILT_PTX=1
    echo "nvcc $NVCC_VERSION (< 11.8) does not support sm_89; exporting DADA2_CUDA_USE_PREBUILT_PTX=1 (using prebuilt PTX)." | tee -a "$RESULT_DIR/env_and_gpu.txt"
  fi
fi

# Verify driver CUDA compatibility (if nvidia-smi version was parsed)
if [ -n "$DRIVER_CUDA_VERSION" ]; then
  if [ "${DADA2_CUDA_USE_PREBUILT_PTX:-0}" = "1" ]; then
    PTX_NVCC_VERSION_FILE="$REPO_DIR/crates/dada2-cuda/ptx/NVCC_VERSION"
    if [ -f "$PTX_NVCC_VERSION_FILE" ]; then
      PTX_NVCC_VERSION="$(tr -d '[:space:]' < "$PTX_NVCC_VERSION_FILE")"
    else
      PTX_NVCC_VERSION="12.6"
    fi
    if [ "$(ver_to_int "$DRIVER_CUDA_VERSION")" -lt "$(ver_to_int "$PTX_NVCC_VERSION")" ]; then
      echo "ERROR: GPU driver CUDA version ($DRIVER_CUDA_VERSION) is older than prebuilt PTX nvcc version ($PTX_NVCC_VERSION)." >&2
      echo "Prebuilt PTX cannot be JIT-loaded by an older NVIDIA driver." >&2
      exit 2
    fi
  elif [ -n "$NVCC_VERSION" ] && [ "$(ver_to_int "$NVCC_VERSION")" -gt "$(ver_to_int "$DRIVER_CUDA_VERSION")" ]; then
    echo "ERROR: nvcc version ($NVCC_VERSION) is newer than the GPU driver's max supported CUDA version ($DRIVER_CUDA_VERSION)." >&2
    echo "PTX compiled by a newer nvcc cannot be JIT-loaded by an older NVIDIA driver." >&2
    echo "Set DADA2_CUDA_USE_PREBUILT_PTX=1 (if driver >= 12.6) or use a matching CUDA toolkit (<= $DRIVER_CUDA_VERSION)." >&2
    exit 2
  fi
fi

# ------------------------------------------------------------------------------
# Git-less version info & source tree checksum
# ------------------------------------------------------------------------------
{
  echo ""
  echo "=== Toolchain Versions ==="
  cargo --version
  rustc --version || true
  if command -v nvcc >/dev/null 2>&1; then
    nvcc --version
  else
    echo "nvcc: not found"
  fi
  echo "DADA2_CUDA_USE_PREBUILT_PTX=${DADA2_CUDA_USE_PREBUILT_PTX:-0}"
} | tee -a "$RESULT_DIR/env_and_gpu.txt"

(
  cd "$REPO_DIR"
  {
    sha256sum Cargo.lock Cargo.toml
    find crates -type f -name '*.rs' | LC_ALL=C sort | xargs sha256sum
  } > "$RESULT_DIR/tree_checksum.sha256"
)

# ------------------------------------------------------------------------------
# Optional node-local scratch for Cargo target/
# Note: run_gpu_validation.sh expects binaries at $REPO_DIR/target/release/,
# so we symlink $REPO_DIR/target -> $CARGO_TARGET_DIR when target is not an
# existing real directory.
# ------------------------------------------------------------------------------
if [ "$USE_SCRATCH_TARGET" = "1" ] && [ -n "${TMPDIR:-}" ]; then
  if [ ! -e "$REPO_DIR/target" ] || [ -L "$REPO_DIR/target" ]; then
    export CARGO_TARGET_DIR="$TMPDIR/dada2-gpu-target-$JOB_ID"
    mkdir -p "$CARGO_TARGET_DIR"
    ln -sfn "$CARGO_TARGET_DIR" "$REPO_DIR/target"
    echo "Using node-local CARGO_TARGET_DIR=$CARGO_TARGET_DIR" | tee -a "$RESULT_DIR/env_and_gpu.txt"
  else
    echo "Note: $REPO_DIR/target is an existing directory; using it instead of \$TMPDIR." | tee -a "$RESULT_DIR/env_and_gpu.txt"
  fi
fi

# ------------------------------------------------------------------------------
# Run GPU validation suite
# ------------------------------------------------------------------------------
export DADA2_GPU_SCRATCH_MB="${DADA2_GPU_SCRATCH_MB:-1024}"
export THREADS="${THREADS:-${SLURM_CPUS_PER_TASK:-$(nproc)}}"
export OUT_ROOT="${OUT_ROOT:-${TMPDIR:-/tmp}/dada2_gpu_validation_${JOB_ID}}"
export RESULT_DIR

echo ""
echo "=== Running scripts/gpu/run_gpu_validation.sh (THREADS=$THREADS, DADA2_GPU_SCRATCH_MB=$DADA2_GPU_SCRATCH_MB) ==="

set +e
bash scripts/gpu/run_gpu_validation.sh 2>&1 | tee "$RESULT_DIR/validation.log"
VAL_RC=${PIPESTATUS[0]}
set -e

# Hard requirement: this job exists to exercise the GPU, so a binary without
# cuda support must never be reported as a success. run_gpu_validation.sh
# already fails hard on this, but assert it here too (same detection as
# run_bench.sh) so the sbatch exit status can never mask a cuda-less binary.
GPU_VAL_BIN="$REPO_DIR/target/release/dada2-gpu"
if [ ! -x "$GPU_VAL_BIN" ] || ! "$GPU_VAL_BIN" dada --help 2>&1 | grep -qE '\[possible values:[^]]*\bcuda\b'; then
  echo "ERROR: $GPU_VAL_BIN does not advertise the cuda backend in 'dada --help'; GPU validation cannot be considered successful." >&2
  echo "ERROR: check the cuda toolchain/feature wiring and $RESULT_DIR/validation.log." >&2
  if [ "$VAL_RC" -eq 0 ]; then
    VAL_RC=1
  fi
fi

# Extract timing table and summary into a concise file
{
  echo "=== Validation Exit Code: $VAL_RC ==="
  grep -E '^(Case |-----+|baseline/|opts/|SUMMARY:)' "$RESULT_DIR/validation.log" || true
} > "$RESULT_DIR/timing_and_summary.txt"

echo ""
echo "=== Results saved to $RESULT_DIR ==="
cat "$RESULT_DIR/timing_and_summary.txt"

exit "$VAL_RC"
