#!/usr/bin/env bash
# ==============================================================================
# SLURM task-level benchmark job for dada2-gpu (configured for pgputest / L40S)
#
# Usage (batch):
#   mkdir -p logs
#   sbatch --export=ALL,RUNS_DIR=/path/to/runs scripts/bench/slurm_bench.sbatch
#
# Usage (interactive inside `srun --pty`):
#   RUNS_DIR=/path/to/runs bash scripts/bench/slurm_bench.sbatch
#   # or:
#   bash scripts/bench/slurm_bench.sbatch /path/to/runs
# ==============================================================================

#SBATCH --job-name=dada2gpu-bench
#SBATCH --partition=pgputest
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --cpus-per-task=20
#SBATCH --mem=40G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
# #SBATCH --account=<ACCOUNT>            # OPTIONAL: uncomment if cluster requires an account

set -euo pipefail

# ------------------------------------------------------------------------------
# User-editable / env configuration
# ------------------------------------------------------------------------------
ENV_MODE="${ENV_MODE:-system}"
CUDA_MODULE="${CUDA_MODULE:-<CUDA_12_MODULE>}"
RUST_MODULE="${RUST_MODULE:-}"
CONDA_ENV="${CONDA_ENV:-cuda-dev}"
CREATE_ENV="${CREATE_ENV:-0}"
CUDA_VERSION="${CUDA_VERSION:-}"

RUNS_DIR="${RUNS_DIR:-${1:-}}"
IMG="${IMG:-}"
TIMEOUT="${TIMEOUT:-7200}"
USE_SCRATCH_TARGET="${USE_SCRATCH_TARGET:-1}"
SINGULARITY_EXTRA_ARGS="${SINGULARITY_EXTRA_ARGS:-}"

if [ -z "$RUNS_DIR" ]; then
  echo "ERROR: RUNS_DIR is required (pass via RUNS_DIR=/path/to/runs or as \$1)." >&2
  exit 2
fi
if [ ! -d "$RUNS_DIR" ]; then
  echo "ERROR: RUNS_DIR does not exist or is not a directory: $RUNS_DIR" >&2
  exit 2
fi
RUNS_DIR="$(cd "$RUNS_DIR" && pwd)"
# Export so downstream stages (prepare_reference.R, run_bench.sh) run the same
# RUNS_DIR/output-containment guard against the identical read-only tree.
export RUNS_DIR

if [ -z "$IMG" ]; then
  echo "ERROR: IMG is required (pass via IMG=/path/to/dada2.img)." >&2
  echo "ERROR: point IMG at a Singularity/Apptainer image containing R with dada2;" >&2
  echo "ERROR: the pipeline's own image is the natural choice:" >&2
  echo "ERROR:   quay.io/biocontainers/bioconductor-dada2:1.38.0--r45ha27e39d_0" >&2
  echo "ERROR: e.g. sbatch --export=ALL,RUNS_DIR=/path/to/runs,IMG=/path/to/dada2.img scripts/bench/slurm_bench.sbatch" >&2
  exit 2
fi

# Repository directory (handles both sbatch spool script and srun --pty direct run)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_REPO_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
if [ -n "${REPO_DIR:-}" ]; then
  :
elif [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -f "$SLURM_SUBMIT_DIR/Cargo.toml" ]; then
  REPO_DIR="$SLURM_SUBMIT_DIR"
else
  REPO_DIR="$DEFAULT_REPO_DIR"
fi

if [ ! -f "$REPO_DIR/Cargo.toml" ]; then
  echo "ERROR: Could not locate repo root (Cargo.toml missing in REPO_DIR='$REPO_DIR'). Set REPO_DIR explicitly." >&2
  exit 2
fi

# ------------------------------------------------------------------------------
# Safety guard: benchmark output must never land inside the read-only RUNS_DIR.
# Runs BEFORE any output directory is created, so a misconfigured path cannot
# create a single directory under RUNS_DIR.
# ------------------------------------------------------------------------------
# Resolve the guard from the repo, NOT from SCRIPT_DIR: under sbatch the script
# is copied to /var/spool/slurmd/job<id>/slurm_script, so BASH_SOURCE/SCRIPT_DIR
# point at the spool dir where lib_guard.sh does not exist.
LIB_GUARD="$REPO_DIR/scripts/bench/lib_guard.sh"
if [ ! -f "$LIB_GUARD" ]; then
  echo "ERROR: lib_guard.sh not found at $LIB_GUARD; is REPO_DIR correct / did the rsync include scripts/bench/?" >&2
  exit 2
fi
# shellcheck source=scripts/bench/lib_guard.sh
. "$LIB_GUARD"

JOB_ID="${SLURM_JOB_ID:-interactive_$(date +%Y%m%d_%H%M%S)}"
RESULT_DIR="$REPO_DIR/results_bench/$JOB_ID"

if ! bench_guard_output_dir "$RUNS_DIR" "$RESULT_DIR"; then
  exit 2
fi

mkdir -p "$RESULT_DIR"
cd "$REPO_DIR"

# Singularity / Apptainer detection
if command -v singularity >/dev/null 2>&1; then
  SINGULARITY_BIN="singularity"
elif command -v apptainer >/dev/null 2>&1; then
  SINGULARITY_BIN="apptainer"
else
  echo "ERROR: Neither 'singularity' nor 'apptainer' found on PATH." >&2
  exit 2
fi

if [ ! -f "$IMG" ]; then
  echo "ERROR: Singularity image not found: $IMG" >&2
  exit 2
fi

# ------------------------------------------------------------------------------
# Job metadata & GPU diagnostics
# ------------------------------------------------------------------------------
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
  echo "RUNS_DIR: $RUNS_DIR"
  echo "IMG:      $IMG"
  echo "TIMEOUT:  $TIMEOUT"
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
      exit 2
    fi

    if ! "$CONDA_CMD" env list | awk '!/^#/ && NF {print $1}' | grep -Fxq "$CONDA_ENV"; then
      if [ "$CREATE_ENV" = "1" ]; then
        "$CONDA_CMD" create -y -n "$CONDA_ENV" -c conda-forge \
          cuda-nvcc cuda-cudart-dev "cuda-version=${CUDA_VERSION}" rust
      else
        echo "ERROR: Conda env '$CONDA_ENV' does not exist (or pass CREATE_ENV=1)." >&2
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
  exit 2
fi

# Prebuilt PTX fallback when nvcc is missing or < 11.8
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
      exit 2
    fi
  elif [ -n "$NVCC_VERSION" ] && [ "$(ver_to_int "$NVCC_VERSION")" -gt "$(ver_to_int "$DRIVER_CUDA_VERSION")" ]; then
    echo "ERROR: nvcc version ($NVCC_VERSION) is newer than driver CUDA version ($DRIVER_CUDA_VERSION)." >&2
    exit 2
  fi
fi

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
  echo "Singularity: $("$SINGULARITY_BIN" --version 2>&1 || true)"
} | tee -a "$RESULT_DIR/env_and_gpu.txt"

(
  cd "$REPO_DIR"
  {
    sha256sum Cargo.lock Cargo.toml
    find crates -type f -name '*.rs' | LC_ALL=C sort | xargs sha256sum
  } > "$RESULT_DIR/tree_checksum.sha256"
)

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
# Build release binaries
# ------------------------------------------------------------------------------
echo ""
echo "=== Building dada2-cli (cuda) and dada2-validate (release) ==="
# `cargo ... | tee` hides cargo's exit status behind tee's, so check
# ${PIPESTATUS[0]} explicitly and abort hard: a failed build must never let the
# job continue and silently bench a stale/partial binary. (pipefail happens to
# cover this today, but the explicit check is what guarantees it.) The
# set +e / set -e bracket is only around the pipeline so the next statement can
# read ${PIPESTATUS[0]} before errexit fires.
set +e
cargo build --release -p dada2-cli --features cuda 2>&1 | tee "$RESULT_DIR/build.log"
BUILD_RC=${PIPESTATUS[0]}
set -e
if [ "$BUILD_RC" -ne 0 ]; then
  echo "ERROR: 'cargo build --release -p dada2-cli --features cuda' failed (exit $BUILD_RC)." >&2
  echo "ERROR: aborting before the benchmark so a stale/partial binary is never used." >&2
  echo "ERROR: see the full build log: $RESULT_DIR/build.log" >&2
  exit 1
fi

set +e
cargo build --release -p dada2-validate 2>&1 | tee -a "$RESULT_DIR/build.log"
BUILD_RC=${PIPESTATUS[0]}
set -e
if [ "$BUILD_RC" -ne 0 ]; then
  echo "ERROR: 'cargo build --release -p dada2-validate' failed (exit $BUILD_RC)." >&2
  echo "ERROR: aborting before the benchmark so a stale/partial binary is never used." >&2
  echo "ERROR: see the full build log: $RESULT_DIR/build.log" >&2
  exit 1
fi

export BIN="$REPO_DIR/target/release/dada2-gpu"
export VAL_BIN="$REPO_DIR/target/release/dada2-validate"

# Hard requirement: this job exists to exercise the GPU, so a binary without
# cuda support must be a failure, not a benchmark with no GPU arm. Detect it
# exactly the way run_bench.sh does: the cuda backend must appear in the
# `dada --help` "[possible values: ...]" list.
if [ ! -x "$BIN" ]; then
  echo "ERROR: built CLI binary not found or not executable: $BIN" >&2
  echo "ERROR: see the full build log: $RESULT_DIR/build.log" >&2
  exit 1
fi
if ! "$BIN" dada --help 2>&1 | grep -qE '\[possible values:[^]]*\bcuda\b'; then
  echo "ERROR: $BIN was built WITHOUT cuda support (no 'cuda' in the 'dada --help' possible values)." >&2
  echo "ERROR: this benchmark job exists to measure the GPU arm; refusing to continue." >&2
  echo "ERROR: check the cuda toolchain/feature wiring and the build log: $RESULT_DIR/build.log" >&2
  exit 1
fi
export DADA2_GPU_SCRATCH_MB="${DADA2_GPU_SCRATCH_MB:-1024}"
export THREADS="${THREADS:-${SLURM_CPUS_PER_TASK:-$(nproc)}}"
export TIMEOUT

# ------------------------------------------------------------------------------
# Stage 1: discover tasks
# ------------------------------------------------------------------------------
echo ""
echo "=== Stage 1: discover_tasks.sh ==="
TASKS_TSV="$RESULT_DIR/tasks.tsv"
# Redirect stderr to the discovery log (deterministically complete before we
# read the summary below), then replay it to the console so diagnostics still
# appear in the SLURM log exactly as before.
bash "$REPO_DIR/scripts/bench/discover_tasks.sh" "$RUNS_DIR" \
  > "$TASKS_TSV" 2> "$RESULT_DIR/discover.log"
cat "$RESULT_DIR/discover.log" >&2

# discover_tasks.sh always prints one header line; data rows are the rest.
# A sweep with zero tasks measures nothing, so abort BEFORE Stage 2/3 rather
# than running empty prepare/bench stages that would otherwise "succeed".
if [ ! -f "$TASKS_TSV" ]; then
  echo "ERROR: discover_tasks.sh did not produce $TASKS_TSV; see $RESULT_DIR/discover.log" >&2
  exit 1
fi
TASK_DATA_ROWS=$(( $(wc -l < "$TASKS_TSV") - 1 ))
if [ "$TASK_DATA_ROWS" -lt 0 ]; then
  TASK_DATA_ROWS=0
fi
if [ "$TASK_DATA_ROWS" -eq 0 ]; then
  echo "ERROR: discover_tasks.sh emitted 0 data rows into $TASKS_TSV; refusing to run an empty Stage 2/3." >&2
  echo "ERROR: discover summary counters:" >&2
  grep -E 'discover_tasks summary:' "$RESULT_DIR/discover.log" >&2 || true
  echo "ERROR: likely cause: the staged input FASTQ for each denoise task no longer exists in the" >&2
  echo "ERROR: Nextflow work dirs (see skipped_missing_fastq above). Replaying a dada() task requires" >&2
  echo "ERROR: that exact input FASTQ; only outputs (*.dada.rds/*.denoise_stats.tsv) and tmp/ remain." >&2
  echo "ERROR: For future runs, publish the filtered FASTQ from dada2_filter_ccs so task inputs are retained." >&2
  exit 1
fi

# ------------------------------------------------------------------------------
# Stage 2: prepare reference TSVs + provenance via Singularity R
# ------------------------------------------------------------------------------
echo ""
echo "=== Stage 2: prepare_reference.R (Singularity) ==="
REF_DIR="$RESULT_DIR/ref"
SING_ARGS=()
if [ -n "$SINGULARITY_EXTRA_ARGS" ]; then
  # shellcheck disable=SC2206
  SING_ARGS=($SINGULARITY_EXTRA_ARGS)
fi
# Defence-in-depth: expose RUNS_DIR read-only inside the container so the R
# reference-prep stage physically cannot write to it. This bind is appended
# AFTER any user-supplied SINGULARITY_EXTRA_ARGS so it takes precedence:
# Singularity/Apptainer honour the LAST bind registered for a destination, so a
# user bind that also targets $RUNS_DIR cannot silently downgrade the ":ro"
# flag. (Empty SINGULARITY_EXTRA_ARGS -> SING_ARGS is just this one bind.)
SING_ARGS+=(--bind "$RUNS_DIR:$RUNS_DIR:ro")

"$SINGULARITY_BIN" exec "${SING_ARGS[@]}" "$IMG" \
  Rscript "$REPO_DIR/scripts/bench/prepare_reference.R" "$TASKS_TSV" "$REF_DIR" \
  2>&1 | tee "$RESULT_DIR/prepare.log"

# ------------------------------------------------------------------------------
# Stage 3: run CPU vs CUDA benchmark & validation
# ------------------------------------------------------------------------------
echo ""
echo "=== Stage 3: run_bench.sh (THREADS=$THREADS, DADA2_GPU_SCRATCH_MB=$DADA2_GPU_SCRATCH_MB) ==="
BENCH_DIR="$RESULT_DIR/bench"
set +e
bash "$REPO_DIR/scripts/bench/run_bench.sh" "$TASKS_TSV" "$REF_DIR" "$BENCH_DIR" \
  2>&1 | tee "$RESULT_DIR/bench.log"
BENCH_RC=${PIPESTATUS[0]}
set -e

echo ""
echo "=== Benchmark Results Saved to $RESULT_DIR ==="
echo "  tasks.tsv:          $TASKS_TSV"
echo "  provenance.tsv:     $REF_DIR/provenance.tsv"
echo "  bench_results.tsv:  $BENCH_DIR/bench_results.tsv"
echo "  summary.txt:        $BENCH_DIR/summary.txt"

exit "$BENCH_RC"
