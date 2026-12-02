#!/usr/bin/env bash
set -uo pipefail

# GPU validation & benchmark script for dada2-gpu (run on an NVIDIA GPU machine).
# Runs every stage without aborting on first failure, saves per-stage logs and
# summary to RESULT_DIR, prints the summary tables at the end, and exits
# non-zero if any stage or case check failed.
#
# Stages:
#   1. cargo test --release -p dada2-core
#   2. cargo test --release -p dada2-validate
#   3. cargo test --release -p dada2-cuda --features cuda
#   4. cargo build --release -p dada2-cli --features cuda
#   5. cargo build --release -p dada2-validate
#   6. CLI runs for tests/baseline/* and tests/baseline_opts/* (cpu-1t, cpu-Nt, cuda):
#      - diff cpu-Nt and cuda against cpu-1t (must be bitwise-identical)
#      - validate cuda against R baseline via dada2-validate (project rule)

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

THREADS="${THREADS:-$(nproc)}"
OUT_ROOT="${OUT_ROOT:-/tmp/opencode/gpu_validation}"
RESULT_DIR="${RESULT_DIR:-$OUT_ROOT}"
LOG_DIR="$RESULT_DIR/logs"
CASE_LOG_DIR="$LOG_DIR/cases"
SUMMARY_FILE="$RESULT_DIR/summary.txt"

mkdir -p "$OUT_ROOT" "$RESULT_DIR" "$LOG_DIR" "$CASE_LOG_DIR"
: > "$SUMMARY_FILE"

CARGO_CMD=(cargo)
if command -v mamba >/dev/null 2>&1 && mamba env list | grep -qE '^cuda-dev\b'; then
  CARGO_CMD=(mamba run -n cuda-dev cargo)
fi

stage_failures=0
case_failures=0
total_cases=0
STAGE_ROWS=()
CASE_ROWS=()

LAST_RC=0
LAST_TIME="0.000"

run_timed_to_log() {
  local log_file="$1"
  shift
  local start end
  start="$(date +%s.%N)"
  "$@" >"$log_file" 2>&1
  LAST_RC=$?
  end="$(date +%s.%N)"
  LAST_TIME="$(awk -v s="$start" -v e="$end" 'BEGIN { printf "%.3f", e - s }')"
}

run_stage() {
  local name="$1"
  local log_file="$2"
  shift 2
  echo "=== Stage: $name ==="
  local start end rc elapsed status
  start="$(date +%s.%N)"
  "$@" 2>&1 | tee "$log_file"
  rc=${PIPESTATUS[0]}
  end="$(date +%s.%N)"
  elapsed="$(awk -v s="$start" -v e="$end" 'BEGIN { printf "%.3f", e - s }')"
  if [ "$rc" -eq 0 ]; then
    status="PASS"
  else
    status="FAIL(rc=$rc)"
    stage_failures=$((stage_failures + 1))
  fi
  STAGE_ROWS+=("$(printf "%-24s | %-12s | %-9s | %s" "$name" "$status" "$elapsed" "$log_file")")
}

run_stage "test_dada2_core"     "$LOG_DIR/test_dada2_core.log"     cargo test --release -p dada2-core
run_stage "test_dada2_validate" "$LOG_DIR/test_dada2_validate.log" cargo test --release -p dada2-validate
run_stage "test_dada2_cuda"     "$LOG_DIR/test_dada2_cuda.log"     "${CARGO_CMD[@]}" test --release -p dada2-cuda --features cuda
run_stage "build_dada2_cli"     "$LOG_DIR/build_dada2_cli.log"     "${CARGO_CMD[@]}" build --release -p dada2-cli --features cuda
run_stage "build_dada2_validate" "$LOG_DIR/build_dada2_validate.log" cargo build --release -p dada2-validate

BIN="$ROOT_DIR/target/release/dada2-gpu"
VAL_BIN="$ROOT_DIR/target/release/dada2-validate"

# Hard requirement: this suite exists to exercise the GPU backend. Detect cuda
# support the same way run_bench.sh does (the cuda backend must appear in the
# `dada --help` "[possible values: ...]" list) so a cuda-less binary fails
# early and loudly instead of masquerading as a passing sweep.
CUDA_SUPPORTED=0
if [ -x "$BIN" ] && "$BIN" dada --help 2>&1 | grep -qE '\[possible values:[^]]*\bcuda\b'; then
  CUDA_SUPPORTED=1
fi

SAMPLES=(
  ctr_EB
  ctr_MM
  ctr_msa_3001
  ctr_zymo_com
  ctr_zymo_log
  18S_mock_sample
  18S_sample1
  18S_sample2
  ctrl_1010
  ctrl2_1010
)

FILES=(
  denoised.tsv
  clustering.tsv
  birth_subs.tsv
  map.tsv
  pval.tsv
  trans.tsv
  clusterquals.tsv
)

extract_priors_arg() {
  local sdir="$1"
  local tmp_priors="$2"
  rm -f "$tmp_priors"
  if [ -f "$sdir/priors.txt" ]; then
    cp "$sdir/priors.txt" "$tmp_priors"
    echo "$tmp_priors"
    return 0
  fi
  if [ -f "$sdir/opts.json" ] && grep -q '"priors"' "$sdir/opts.json"; then
    if python3 - "$sdir/opts.json" "$tmp_priors" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    data = json.load(f)
priors = data.get("priors")
seqs = []
if isinstance(priors, str) and priors.strip():
    seqs = [priors.strip()]
elif isinstance(priors, list):
    seqs = [str(x).strip() for x in priors if str(x).strip()]
if seqs:
    with open(sys.argv[2], "w") as out:
        for s in seqs:
            out.write(s + "\n")
    sys.exit(0)
sys.exit(1)
PY
    then
      if [ -s "$tmp_priors" ]; then
        echo "$tmp_priors"
        return 0
      fi
    fi
  fi
  echo ""
}

diff_dirs() {
  local d1="$1"
  local d2="$2"
  for f in "${FILES[@]}"; do
    if ! diff -q "$d1/$f" "$d2/$f" >/dev/null 2>&1; then
      echo "DIFF:$f"
      return 1
    fi
  done
  echo "PASS"
  return 0
}

run_case() {
  local label="$1"
  local sdir="$2"
  local safe_name="${label//\//_}"
  local out_cpu1="$OUT_ROOT/${safe_name}_cpu1"
  local out_cpun="$OUT_ROOT/${safe_name}_cpun"
  local out_cuda="$OUT_ROOT/${safe_name}_cuda"
  local tmp_priors="$OUT_ROOT/${safe_name}_priors.txt"
  local log_cpu1="$CASE_LOG_DIR/${safe_name}_cpu1.log"
  local log_cpun="$CASE_LOG_DIR/${safe_name}_cpun.log"
  local log_cuda="$CASE_LOG_DIR/${safe_name}_cuda.log"
  local log_val="$CASE_LOG_DIR/${safe_name}_validate.log"
  rm -rf "$out_cpu1" "$out_cpun" "$out_cuda"

  local priors_file
  priors_file="$(extract_priors_arg "$sdir" "$tmp_priors")"
  local extra_args=()
  if [ -n "$priors_file" ]; then
    extra_args=(--priors "$priors_file")
  fi

  local t_cpu1 t_cpun t_cuda
  local rc_cpu1 rc_cpun rc_cuda

  run_timed_to_log "$log_cpu1" "$BIN" dada --fastq "$sdir/filtered.fastq.gz" --err "$sdir/err_in.tsv" --opts "$sdir/opts.json" --out "$out_cpu1" --backend cpu --threads 1 "${extra_args[@]}"
  rc_cpu1=$LAST_RC
  t_cpu1="$LAST_TIME"
  if [ "$rc_cpu1" -ne 0 ]; then
    t_cpu1="ERR($rc_cpu1)"
    case_failures=$((case_failures + 1))
  fi

  run_timed_to_log "$log_cpun" "$BIN" dada --fastq "$sdir/filtered.fastq.gz" --err "$sdir/err_in.tsv" --opts "$sdir/opts.json" --out "$out_cpun" --backend cpu --threads "$THREADS" "${extra_args[@]}"
  rc_cpun=$LAST_RC
  t_cpun="$LAST_TIME"
  if [ "$rc_cpun" -ne 0 ]; then
    t_cpun="ERR($rc_cpun)"
    case_failures=$((case_failures + 1))
  fi

  run_timed_to_log "$log_cuda" "$BIN" dada --fastq "$sdir/filtered.fastq.gz" --err "$sdir/err_in.tsv" --opts "$sdir/opts.json" --out "$out_cuda" --backend cuda "${extra_args[@]}"
  rc_cuda=$LAST_RC
  t_cuda="$LAST_TIME"
  if [ "$rc_cuda" -ne 0 ]; then
    t_cuda="ERR($rc_cuda)"
    case_failures=$((case_failures + 1))
  fi

  local r_cpun r_cuda r_base
  if [ "$rc_cpu1" -ne 0 ] || [ "$rc_cpun" -ne 0 ]; then
    r_cpun="SKIP"
  elif r_cpun="$(diff_dirs "$out_cpu1" "$out_cpun")"; then
    :
  else
    case_failures=$((case_failures + 1))
  fi

  if [ "$rc_cpu1" -ne 0 ] || [ "$rc_cuda" -ne 0 ]; then
    r_cuda="SKIP"
  elif r_cuda="$(diff_dirs "$out_cpu1" "$out_cuda")"; then
    :
  else
    case_failures=$((case_failures + 1))
  fi

  if [ "$rc_cuda" -ne 0 ]; then
    r_base="SKIP"
  elif [ ! -x "$VAL_BIN" ]; then
    r_base="NO_VAL_BIN"
    case_failures=$((case_failures + 1))
  elif "$VAL_BIN" --got "$out_cuda" --expected "$sdir" >"$log_val" 2>&1; then
    r_base="PASS"
  else
    r_base="FAIL"
    case_failures=$((case_failures + 1))
  fi

  total_cases=$((total_cases + 1))
  local row
  row="$(printf "%-22s | %-9s | %-9s | %-9s | %-10s | %-10s | %-10s" \
    "$label" "$t_cpu1" "$t_cpun" "$t_cuda" "$r_cpun" "$r_cuda" "$r_base")"
  CASE_ROWS+=("$row")
  echo "$row"
}

echo ""
echo "=== Running CLI validation & benchmarks ==="
if [ ! -x "$BIN" ]; then
  echo "ERROR: $BIN not found or not executable; skipping CLI runs." >&2
  STAGE_ROWS+=("$(printf "%-24s | %-12s | %-9s | %s" "cli_runs" "FAIL(no_bin)" "0.000" "$LOG_DIR/build_dada2_cli.log")")
  stage_failures=$((stage_failures + 1))
elif [ "$CUDA_SUPPORTED" -ne 1 ]; then
  echo "ERROR: $BIN was built WITHOUT cuda support (no 'cuda' in the 'dada --help' possible values)." >&2
  echo "ERROR: refusing to run the GPU validation sweep; see $LOG_DIR/build_dada2_cli.log." >&2
  STAGE_ROWS+=("$(printf "%-24s | %-12s | %-9s | %s" "cli_runs" "FAIL(no_cuda)" "0.000" "$LOG_DIR/build_dada2_cli.log")")
  stage_failures=$((stage_failures + 1))
else
  cli_start="$(date +%s.%N)"
  printf "%-22s | %-9s | %-9s | %-9s | %-10s | %-10s | %-10s\n" \
    "Case" "CPU-1t(s)" "CPU-Nt(s)" "CUDA(s)" "CPUNt-vs1t" "CUDA-vs1t" "CUDA-Baseline"
  printf "%-22s-+-%-9s-+-%-9s-+-%-9s-+-%-10s-+-%-10s-+-%-10s\n" \
    "----------------------" "---------" "---------" "---------" "----------" "----------" "----------"

  for s in "${SAMPLES[@]}"; do
    run_case "baseline/$s" "$ROOT_DIR/tests/baseline/$s"
  done

  for cdir in "$ROOT_DIR"/tests/baseline_opts/*/; do
    [ -d "$cdir" ] || continue
    cname="$(basename "$cdir")"
    run_case "opts/$cname" "$cdir"
  done

  cli_end="$(date +%s.%N)"
  cli_elapsed="$(awk -v s="$cli_start" -v e="$cli_end" 'BEGIN { printf "%.3f", e - s }')"
  if [ "$case_failures" -eq 0 ]; then
    STAGE_ROWS+=("$(printf "%-24s | %-12s | %-9s | %s" "cli_runs" "PASS" "$cli_elapsed" "$CASE_LOG_DIR")")
  else
    STAGE_ROWS+=("$(printf "%-24s | %-12s | %-9s | %s" "cli_runs" "FAIL($case_failures)" "$cli_elapsed" "$CASE_LOG_DIR")")
  fi
fi

{
  echo "=== Stage Summary ==="
  printf "%-24s | %-12s | %-9s | %s\n" "Stage" "Status" "Time(s)" "Log"
  printf "%-24s-+-%-12s-+-%-9s-+-%s\n" "------------------------" "------------" "---------" "------------------------------"
  for r in "${STAGE_ROWS[@]}"; do
    echo "$r"
  done
  echo ""
  echo "=== CLI Case Summary ==="
  printf "%-22s | %-9s | %-9s | %-9s | %-10s | %-10s | %-10s\n" \
    "Case" "CPU-1t(s)" "CPU-Nt(s)" "CUDA(s)" "CPUNt-vs1t" "CUDA-vs1t" "CUDA-Baseline"
  printf "%-22s-+-%-9s-+-%-9s-+-%-9s-+-%-10s-+-%-10s-+-%-10s\n" \
    "----------------------" "---------" "---------" "---------" "----------" "----------" "----------"
  for r in "${CASE_ROWS[@]}"; do
    echo "$r"
  done
  echo ""
  if [ "$stage_failures" -eq 0 ] && [ "$case_failures" -eq 0 ] && [ "$total_cases" -gt 0 ]; then
    echo "SUMMARY: PASS (all stages passed; $total_cases CLI cases: CPU-Nt == CPU-1t, CUDA == CPU-1t, CUDA == R baseline)."
  elif [ "$total_cases" -eq 0 ]; then
    echo "SUMMARY: FAIL (no CLI cases were executed; a validation run that measured nothing is not a success)!"
  else
    echo "SUMMARY: FAIL ($stage_failures stage failure(s), $case_failures case check failure(s) across $total_cases cases)!"
  fi
} > "$SUMMARY_FILE"

echo ""
cat "$SUMMARY_FILE"

if [ "$stage_failures" -ne 0 ] || [ "$case_failures" -ne 0 ] || [ "$total_cases" -eq 0 ]; then
  exit 1
fi
