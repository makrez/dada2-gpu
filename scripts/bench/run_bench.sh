#!/usr/bin/env bash
# READ-ONLY CONTRACT: RUNS_DIR (when set) contains real Nextflow pipeline outputs
# and is treated strictly read-only. This script only reads task/ref inputs and
# writes exclusively under <bench_outdir>; see lib_guard.sh for the enforcement.
set -uo pipefail

usage() {
  cat >&2 <<'EOF'
Usage: scripts/bench/run_bench.sh <tasks.tsv> <ref_dir> <bench_outdir>

Run task-level CPU vs CUDA benchmarks and correctness validation for discovered
DADA2 tasks prepared by prepare_reference.R.

Environment variables:
  BIN       Path to dada2-gpu binary (default: <repo>/target/release/dada2-gpu)
  VAL_BIN   Path to dada2-validate binary (default: <repo>/target/release/dada2-validate)
  THREADS   CPU threads for --backend cpu (and passed to --threads on cuda)
            (default: SLURM_CPUS_PER_TASK or nproc)
  TIMEOUT   Per-backend task timeout in seconds (default: 7200)
  USE_CUDA  auto | 1 | 0 (default: auto; runs cuda iff binary supports cuda and GPU is usable)
EOF
}

if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
  usage
  exit 0
fi

if [ "$#" -ne 3 ]; then
  usage
  exit 2
fi

TASKS_TSV="$1"
REF_DIR="$2"
BENCH_OUT="$3"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"

# shellcheck source=scripts/bench/lib_guard.sh
. "$SCRIPT_DIR/lib_guard.sh"

BIN="${BIN:-$REPO_DIR/target/release/dada2-gpu}"
VAL_BIN="${VAL_BIN:-$REPO_DIR/target/release/dada2-validate}"
THREADS="${THREADS:-${SLURM_CPUS_PER_TASK:-$(nproc)}}"
TIMEOUT="${TIMEOUT:-7200}"
USE_CUDA="${USE_CUDA:-auto}"

if [ ! -f "$TASKS_TSV" ]; then
  echo "ERROR: tasks TSV does not exist: $TASKS_TSV" >&2
  exit 2
fi
if [ ! -d "$REF_DIR" ]; then
  echo "ERROR: reference directory does not exist: $REF_DIR" >&2
  exit 2
fi
if [ ! -x "$BIN" ]; then
  echo "ERROR: dada2-gpu binary not found or not executable: $BIN" >&2
  exit 2
fi
if [ ! -x "$VAL_BIN" ]; then
  echo "ERROR: dada2-validate binary not found or not executable: $VAL_BIN" >&2
  exit 2
fi

PROV_TSV="$REF_DIR/provenance.tsv"
if [ ! -f "$PROV_TSV" ]; then
  echo "ERROR: provenance.tsv not found in $REF_DIR (run prepare_reference.R first)" >&2
  exit 2
fi

# --- Safety guard: never write benchmark output inside the read-only RUNS_DIR --
# RUNS_DIR (if provided) is treated strictly read-only; abort if the requested
# output directory and RUNS_DIR overlap. This runs before mkdir so a bad path
# cannot even create a directory under RUNS_DIR.
if [ -n "${RUNS_DIR:-}" ]; then
  if ! bench_guard_output_dir "$RUNS_DIR" "$BENCH_OUT"; then
    exit 2
  fi
else
  echo "WARNING [bench-guard]: RUNS_DIR is not set; skipping RUNS_DIR/output mutual-containment check." >&2
fi

mkdir -p "$BENCH_OUT" "$BENCH_OUT/runs" "$BENCH_OUT/logs" "$BENCH_OUT/stats"

# Determine whether CUDA backend should run
CUDA_AVAILABLE=0
CUDA_SKIP_REASON=""
if [ "$USE_CUDA" = "0" ]; then
  CUDA_SKIP_REASON="USE_CUDA=0"
elif [ "$USE_CUDA" = "1" ]; then
  if "$BIN" dada --help 2>&1 | grep -qE '\[possible values:[^]]*\bcuda\b'; then
    CUDA_AVAILABLE=1
  else
    echo "ERROR: USE_CUDA=1 requested, but $BIN was built without CUDA support." >&2
    exit 2
  fi
elif [ "$USE_CUDA" = "auto" ]; then
  if ! "$BIN" dada --help 2>&1 | grep -qE '\[possible values:[^]]*\bcuda\b'; then
    CUDA_SKIP_REASON="binary built without cuda feature"
  elif [ "${CUDA_VISIBLE_DEVICES:-unset}" = "" ]; then
    CUDA_SKIP_REASON="CUDA_VISIBLE_DEVICES is empty"
  elif ! command -v nvidia-smi >/dev/null 2>&1; then
    CUDA_SKIP_REASON="nvidia-smi not found"
  elif ! nvidia-smi -L >/dev/null 2>&1; then
    CUDA_SKIP_REASON="no usable NVIDIA GPU reported by nvidia-smi"
  else
    CUDA_AVAILABLE=1
  fi
else
  echo "ERROR: Invalid USE_CUDA='$USE_CUDA' (expected auto, 1, or 0)" >&2
  exit 2
fi

echo "=== Benchmark Configuration ==="
echo "BIN:        $BIN"
echo "VAL_BIN:    $VAL_BIN"
echo "THREADS:    $THREADS"
echo "TIMEOUT:    ${TIMEOUT}s"
echo "CUDA:       $([ "$CUDA_AVAILABLE" -eq 1 ] && echo "enabled" || echo "disabled ($CUDA_SKIP_REASON)")"
echo "TASKS_TSV:  $TASKS_TSV"
echo "REF_DIR:    $REF_DIR"
echo "BENCH_OUT:  $BENCH_OUT"
echo ""

RESULTS_TSV="$BENCH_OUT/bench_results.tsv"
SUMMARY_TXT="$BENCH_OUT/summary.txt"

# Defensive assertion: every write target must canonicalize under BENCH_OUT
# (which bench_guard_output_dir has already proven to be outside RUNS_DIR).
if ! bench_assert_under "$BENCH_OUT" \
      "$BENCH_OUT" \
      "$BENCH_OUT/runs" \
      "$BENCH_OUT/logs" \
      "$BENCH_OUT/stats" \
      "$RESULTS_TSV" \
      "$SUMMARY_TXT" \
      "$BENCH_OUT/.joined_tasks.tsv"; then
  exit 2
fi

TSV_FILES=(
  denoised.tsv
  clustering.tsv
  birth_subs.tsv
  map.tsv
  pval.tsv
  trans.tsv
  clusterquals.tsv
)

run_with_timeout() {
  if command -v timeout >/dev/null 2>&1; then
    timeout -k 10s "$TIMEOUT" "$@"
  else
    "$@"
  fi
}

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

cmp_outputs() {
  local d1="$1"
  local d2="$2"
  local f
  for f in "${TSV_FILES[@]}"; do
    if [ ! -f "$d1/$f" ] || [ ! -f "$d2/$f" ]; then
      echo "FAIL(missing:$f)"
      return 1
    fi
    if ! cmp -s "$d1/$f" "$d2/$f"; then
      echo "FAIL(diff:$f)"
      return 1
    fi
  done
  echo "PASS"
  return 0
}

parse_stats_json() {
  local json_path="$1"
  python3 - "$json_path" <<'PY'
import json, sys
with open(sys.argv[1], "r", encoding="utf-8") as f:
    d = json.load(f)
wt = d.get("wall_times_sec", {})
fields = [
    str(d.get("nraw", "NA")),
    str(d.get("total_reads", "NA")),
    str(d.get("nclust", "NA")),
    str(d.get("rounds", "NA")),
    str(d.get("est_dp_cells_round1", "NA")),
    str(d.get("actual_dp_cells", "NA")),
    f"{float(wt['total']):.6f}" if "total" in wt and wt["total"] is not None else "NA",
    str(d.get("gpu_device") or "NA"),
]
print("\t".join(fields))
PY
}

# Build normalized task list joined with provenance.tsv via python3
JOINED_TSV="$BENCH_OUT/.joined_tasks.tsv"
python3 - "$TASKS_TSV" "$PROV_TSV" "$REF_DIR" > "$JOINED_TSV" <<'PY'
import csv, os, re, sys

tasks_path, prov_path, ref_root = sys.argv[1], sys.argv[2], sys.argv[3]

def sanitize(s):
    s = re.sub(r"[/\\\s]+", "_", s)
    return s if s else "unknown"

prov = {}
with open(prov_path, "r", encoding="utf-8") as f:
    reader = csv.DictReader(f, delimiter="\t")
    for row in reader:
        prov[(row["run"], row["sample"])] = row

with open(tasks_path, "r", encoding="utf-8") as f:
    reader = csv.DictReader(f, delimiter="\t")
    for row in reader:
        key = (row["run"], row["sample"])
        p = prov.get(key, {})
        ref_dir = p.get("ref_dir") or os.path.join(ref_root, "refs", sanitize(row["run"]), sanitize(row["sample"]))
        ref_nraw = p.get("nraw", "NA")
        prep_status = p.get("status", "UNKNOWN")
        prov_notes = p.get("notes", "")
        print("\t".join([
            row["run"],
            row["sample"],
            row["fastq"],
            ref_dir,
            ref_nraw,
            prep_status,
            prov_notes.replace("\t", " "),
        ]))
PY

printf "run\tsample\tnraw\treads\tnclust\trounds\test_dp_cells_round1\tactual_dp_cells\tt_cpu_s\tt_cuda_s\tspeedup\tvalidate_cpu\tvalidate_cuda\tcuda_eq_cpu\tnotes\n" > "$RESULTS_TSV"

total_tasks=0
correctness_failures=0
nraw_pass=0
nraw_fail=0
val_cpu_pass=0
val_cpu_fail=0
val_cuda_pass=0
val_cuda_fail=0
val_cuda_skip=0
eq_pass=0
eq_fail=0
eq_skip=0
gpu_device_seen=""
empty_tasks=0

while IFS=$'\t' read -r run sample fastq task_ref_dir ref_nraw prep_status prov_notes; do
  [ -n "$run" ] || continue
  total_tasks=$((total_tasks + 1))
  safe_id="$(printf '%s__%s' "$run" "$sample" | tr '/ \\' '___')"

  out_cpu="$BENCH_OUT/runs/${safe_id}_cpu"
  out_cuda="$BENCH_OUT/runs/${safe_id}_cuda"
  stats_cpu="$BENCH_OUT/stats/${safe_id}_cpu.json"
  stats_cuda="$BENCH_OUT/stats/${safe_id}_cuda.json"
  log_cpu="$BENCH_OUT/logs/${safe_id}_cpu.log"
  log_cuda="$BENCH_OUT/logs/${safe_id}_cuda.log"
  log_val_cpu="$BENCH_OUT/logs/${safe_id}_val_cpu.log"
  log_val_cuda="$BENCH_OUT/logs/${safe_id}_val_cuda.log"
  tmp_priors="$BENCH_OUT/runs/${safe_id}_priors.txt"
  rm -rf "$out_cpu" "$out_cuda"
  rm -f "$stats_cpu" "$stats_cuda" "$tmp_priors"

  notes_list=()
  if [ -n "$prov_notes" ] && [ "$prov_notes" != "OK" ]; then
    notes_list+=("$prov_notes")
  fi

  nraw_col="$ref_nraw"
  reads_col="NA"
  nclust_col="NA"
  rounds_col="NA"
  est_cells_col="NA"
  actual_cells_col="NA"
  t_cpu_col="NA"
  t_cuda_col="NA"
  speedup_col="NA"
  validate_cpu="FAIL"
  validate_cuda="SKIP"
  cuda_eq_cpu="SKIP"

  if [ "$prep_status" != "OK" ] && [ "$prep_status" != "UNKNOWN" ]; then
    notes_list+=("prepare_status=$prep_status")
  fi

  if [ ! -f "$fastq" ] || [ ! -f "$task_ref_dir/err_in.tsv" ] || [ ! -f "$task_ref_dir/opts.json" ]; then
    echo "FAIL [missing_inputs] run=$run sample=$sample fastq=$fastq ref_dir=$task_ref_dir" >&2
    notes_list+=("missing_inputs")
    validate_cpu="ERR(inputs)"
    val_cpu_fail=$((val_cpu_fail + 1))
    correctness_failures=$((correctness_failures + 1))
    if [ "$CUDA_AVAILABLE" -eq 1 ]; then
      validate_cuda="SKIP"
      val_cuda_skip=$((val_cuda_skip + 1))
    else
      val_cuda_skip=$((val_cuda_skip + 1))
    fi
    eq_skip=$((eq_skip + 1))
    notes_joined="$(IFS='; '; echo "${notes_list[*]:-OK}")"
    printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
      "$run" "$sample" "$nraw_col" "$reads_col" "$nclust_col" "$rounds_col" \
      "$est_cells_col" "$actual_cells_col" "$t_cpu_col" "$t_cuda_col" "$speedup_col" \
      "$validate_cpu" "$validate_cuda" "$cuda_eq_cpu" "$notes_joined" >> "$RESULTS_TSV"
    continue
  fi

  priors_file="$(extract_priors_arg "$task_ref_dir" "$tmp_priors")"
  extra_args=()
  if [ -n "$priors_file" ]; then
    extra_args=(--priors "$priors_file")
  fi

  # --- CPU run ---
  set +e
  run_with_timeout "$BIN" dada \
    --fastq "$fastq" \
    --err "$task_ref_dir/err_in.tsv" \
    --opts "$task_ref_dir/opts.json" \
    --out "$out_cpu" \
    --backend cpu \
    --threads "$THREADS" \
    --stats-json "$stats_cpu" \
    "${extra_args[@]}" >"$log_cpu" 2>&1
  rc_cpu=$?
  set -e

  cpu_nraw_checked=0
  if [ "$rc_cpu" -eq 124 ]; then
    validate_cpu="TIMEOUT"
    val_cpu_fail=$((val_cpu_fail + 1))
    correctness_failures=$((correctness_failures + 1))
    notes_list+=("cpu_timeout(${TIMEOUT}s)")
    echo "FAIL [cpu_timeout] run=$run sample=$sample after ${TIMEOUT}s" >&2
  elif [ "$rc_cpu" -ne 0 ]; then
    validate_cpu="ERR($rc_cpu)"
    val_cpu_fail=$((val_cpu_fail + 1))
    correctness_failures=$((correctness_failures + 1))
    notes_list+=("cpu_err($rc_cpu)")
    echo "FAIL [cpu_err] run=$run sample=$sample rc=$rc_cpu (see $log_cpu)" >&2
  else
    if [ -f "$stats_cpu" ]; then
      IFS=$'\t' read -r cli_nraw cli_reads cli_nclust cli_rounds cli_est cli_actual cli_tcpu _gpu_dev \
        <<< "$(parse_stats_json "$stats_cpu")"
      reads_col="$cli_reads"
      nclust_col="$cli_nclust"
      rounds_col="$cli_rounds"
      est_cells_col="$cli_est"
      actual_cells_col="$cli_actual"
      t_cpu_col="$cli_tcpu"

      if [ "$ref_nraw" != "NA" ] && [ "$cli_nraw" != "$ref_nraw" ]; then
        echo "ERROR [nraw_mismatch] run=$run sample=$sample cli_nraw=$cli_nraw ref_nraw=$ref_nraw" >&2
        notes_list+=("nraw_mismatch(cpu=$cli_nraw,ref=$ref_nraw)")
        nraw_fail=$((nraw_fail + 1))
        correctness_failures=$((correctness_failures + 1))
      else
        nraw_col="$cli_nraw"
        nraw_pass=$((nraw_pass + 1))
      fi
      cpu_nraw_checked=1
    else
      notes_list+=("missing_cpu_stats_json")
      correctness_failures=$((correctness_failures + 1))
    fi

    if "$VAL_BIN" --got "$out_cpu" --expected "$task_ref_dir" >"$log_val_cpu" 2>&1; then
      validate_cpu="PASS"
      val_cpu_pass=$((val_cpu_pass + 1))
    else
      validate_cpu="FAIL"
      val_cpu_fail=$((val_cpu_fail + 1))
      correctness_failures=$((correctness_failures + 1))
      notes_list+=("validate_cpu_fail")
      echo "FAIL [validate_cpu] run=$run sample=$sample: $(cat "$log_val_cpu")" >&2
    fi
  fi

  # --- CUDA run (if available) ---
  rc_cuda=999
  if [ "$CUDA_AVAILABLE" -eq 1 ]; then
    set +e
    run_with_timeout "$BIN" dada \
      --fastq "$fastq" \
      --err "$task_ref_dir/err_in.tsv" \
      --opts "$task_ref_dir/opts.json" \
      --out "$out_cuda" \
      --backend cuda \
      --threads "$THREADS" \
      --stats-json "$stats_cuda" \
      "${extra_args[@]}" >"$log_cuda" 2>&1
    rc_cuda=$?
    set -e

    if [ "$rc_cuda" -eq 124 ]; then
      validate_cuda="TIMEOUT"
      val_cuda_fail=$((val_cuda_fail + 1))
      correctness_failures=$((correctness_failures + 1))
      notes_list+=("cuda_timeout(${TIMEOUT}s)")
      echo "FAIL [cuda_timeout] run=$run sample=$sample after ${TIMEOUT}s" >&2
    elif [ "$rc_cuda" -ne 0 ]; then
      validate_cuda="ERR($rc_cuda)"
      val_cuda_fail=$((val_cuda_fail + 1))
      correctness_failures=$((correctness_failures + 1))
      notes_list+=("cuda_err($rc_cuda)")
      echo "FAIL [cuda_err] run=$run sample=$sample rc=$rc_cuda (see $log_cuda)" >&2
    else
      if [ -f "$stats_cuda" ]; then
        IFS=$'\t' read -r cu_nraw cu_reads cu_nclust cu_rounds cu_est cu_actual cu_tcuda cu_dev \
          <<< "$(parse_stats_json "$stats_cuda")"
        t_cuda_col="$cu_tcuda"
        if [ -n "$cu_dev" ] && [ "$cu_dev" != "NA" ] && [ -z "$gpu_device_seen" ]; then
          gpu_device_seen="$cu_dev"
        fi
        # Populate counts if CPU failed
        if [ "$reads_col" = "NA" ]; then
          reads_col="$cu_reads"
          nclust_col="$cu_nclust"
          rounds_col="$cu_rounds"
          est_cells_col="$cu_est"
          actual_cells_col="$cu_actual"
        fi
        if [ "$ref_nraw" != "NA" ] && [ "$cu_nraw" != "$ref_nraw" ]; then
          echo "ERROR [nraw_mismatch] run=$run sample=$sample cuda_nraw=$cu_nraw ref_nraw=$ref_nraw" >&2
          notes_list+=("nraw_mismatch(cuda=$cu_nraw,ref=$ref_nraw)")
          if [ "$cpu_nraw_checked" -eq 0 ]; then
            nraw_fail=$((nraw_fail + 1))
          fi
          correctness_failures=$((correctness_failures + 1))
        elif [ "$cpu_nraw_checked" -eq 0 ]; then
          nraw_col="$cu_nraw"
          nraw_pass=$((nraw_pass + 1))
        fi
      else
        notes_list+=("missing_cuda_stats_json")
        correctness_failures=$((correctness_failures + 1))
      fi

      if "$VAL_BIN" --got "$out_cuda" --expected "$task_ref_dir" >"$log_val_cuda" 2>&1; then
        validate_cuda="PASS"
        val_cuda_pass=$((val_cuda_pass + 1))
      else
        validate_cuda="FAIL"
        val_cuda_fail=$((val_cuda_fail + 1))
        correctness_failures=$((correctness_failures + 1))
        notes_list+=("validate_cuda_fail")
        echo "FAIL [validate_cuda] run=$run sample=$sample: $(cat "$log_val_cuda")" >&2
      fi
    fi

    if [ "$rc_cpu" -eq 0 ] && [ "$rc_cuda" -eq 0 ]; then
      if cuda_eq_cpu="$(cmp_outputs "$out_cpu" "$out_cuda")"; then
        eq_pass=$((eq_pass + 1))
      else
        eq_fail=$((eq_fail + 1))
        correctness_failures=$((correctness_failures + 1))
        notes_list+=("cuda_neq_cpu($cuda_eq_cpu)")
        echo "FAIL [cuda_eq_cpu] run=$run sample=$sample: $cuda_eq_cpu" >&2
      fi
    else
      cuda_eq_cpu="SKIP"
      eq_skip=$((eq_skip + 1))
    fi
  else
    validate_cuda="SKIP"
    cuda_eq_cpu="SKIP"
    val_cuda_skip=$((val_cuda_skip + 1))
    eq_skip=$((eq_skip + 1))
  fi

  if [ "$t_cpu_col" != "NA" ] && [ "$t_cuda_col" != "NA" ]; then
    speedup_col="$(awk -v c="$t_cpu_col" -v g="$t_cuda_col" 'BEGIN { if (g > 0) printf "%.3f", c / g; else print "NA" }')"
  fi

  notes_joined="$(IFS='; '; echo "${notes_list[*]:-OK}")"
  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
    "$run" "$sample" "$nraw_col" "$reads_col" "$nclust_col" "$rounds_col" \
    "$est_cells_col" "$actual_cells_col" "$t_cpu_col" "$t_cuda_col" "$speedup_col" \
    "$validate_cpu" "$validate_cuda" "$cuda_eq_cpu" "$notes_joined" >> "$RESULTS_TSV"

  echo "TASK $run/$sample: nraw=$nraw_col reads=$reads_col nclust=$nclust_col t_cpu=${t_cpu_col}s t_cuda=${t_cuda_col}s speedup=${speedup_col} val_cpu=$validate_cpu val_cuda=$validate_cuda eq=$cuda_eq_cpu"
done < "$JOINED_TSV"

rm -f "$JOINED_TSV"

# A sweep that executed no tasks measured nothing and must not report success.
if [ "$total_tasks" -eq 0 ]; then
  empty_tasks=1
  echo "" >&2
  echo "ERROR: no benchmark tasks were executed: '$TASKS_TSV' yielded 0 data rows." >&2
  echo "ERROR: likely causes:" >&2
  echo "ERROR:   * discover_tasks.sh found no dada2_denoise_independent tasks (check its diagnostics), or" >&2
  echo "ERROR:   * every discovered task was skipped because the exact dada() input FASTQ no longer" >&2
  echo "ERROR:     exists in the Nextflow work dirs (skipped_missing_fastq). Replaying a dada() task" >&2
  echo "ERROR:     requires that input FASTQ; only outputs (*.dada.rds/*.denoise_stats.tsv) and tmp/ remain." >&2
  echo "ERROR:     For future runs, publish the filtered FASTQ from dada2_filter_ccs so inputs are retained." >&2
fi

# Generate readable summary.txt
python3 - "$RESULTS_TSV" "$THREADS" "$TIMEOUT" "$CUDA_AVAILABLE" "$CUDA_SKIP_REASON" "$gpu_device_seen" \
  "$total_tasks" "$nraw_pass" "$nraw_fail" "$val_cpu_pass" "$val_cpu_fail" \
  "$val_cuda_pass" "$val_cuda_fail" "$val_cuda_skip" "$eq_pass" "$eq_fail" "$eq_skip" "$correctness_failures" \
  "$empty_tasks" \
  > "$SUMMARY_TXT" <<'PY'
import csv, sys

(
    results_tsv, threads, timeout_s, cuda_avail, cuda_skip_reason, gpu_dev,
    total_tasks, nraw_pass, nraw_fail, val_cpu_pass, val_cpu_fail,
    val_cuda_pass, val_cuda_fail, val_cuda_skip, eq_pass, eq_fail, eq_skip, corr_fail,
    empty_tasks
) = sys.argv[1:]

rows = []
with open(results_tsv, "r", encoding="utf-8") as f:
    reader = csv.DictReader(f, delimiter="\t")
    rows = list(reader)

print("=== Task-Level Benchmark Summary ===")
print(f"Tasks:        {total_tasks}")
print(f"CPU threads:  {threads}")
print(f"Timeout:      {timeout_s}s per backend")
if cuda_avail == "1":
    print(f"CUDA:         enabled (GPU: {gpu_dev or 'unknown'})")
else:
    print(f"CUDA:         disabled ({cuda_skip_reason})")
print("Timing note:  t_cpu_s and t_cuda_s are task-level CLI wall_times_sec.total (not Nextflow realtime).")
print("")

cols = [
    ("run", "run"),
    ("sample", "sample"),
    ("nraw", "nraw"),
    ("reads", "reads"),
    ("nclust", "nclust"),
    ("rounds", "rounds"),
    ("actual_dp_cells", "dp_cells"),
    ("t_cpu_s", "t_cpu(s)"),
    ("t_cuda_s", "t_cuda(s)"),
    ("speedup", "speedup"),
    ("validate_cpu", "val_cpu"),
    ("validate_cuda", "val_cuda"),
    ("cuda_eq_cpu", "cuda==cpu"),
    ("notes", "notes"),
]

widths = {}
for k, hdr in cols:
    w = len(hdr)
    for r in rows:
        w = max(w, len(r.get(k, "")))
    widths[k] = w

header_line = " | ".join(hdr.ljust(widths[k]) for k, hdr in cols)
sep_line = "-+-".join("-" * widths[k] for k, _ in cols)
print(header_line)
print(sep_line)
for r in rows:
    print(" | ".join(r.get(k, "").ljust(widths[k]) for k, _ in cols))

def sum_int(field):
    tot = 0
    cnt = 0
    for r in rows:
        v = r.get(field, "NA")
        if v not in ("", "NA"):
            try:
                tot += int(v)
                cnt += 1
            except ValueError:
                pass
    return tot, cnt

def sum_float(field):
    tot = 0.0
    cnt = 0
    for r in rows:
        v = r.get(field, "NA")
        if v not in ("", "NA"):
            try:
                tot += float(v)
                cnt += 1
            except ValueError:
                pass
    return tot, cnt

tot_nraw, n_nraw = sum_int("nraw")
tot_reads, n_reads = sum_int("reads")
tot_cells, n_cells = sum_int("actual_dp_cells")
tot_cpu, n_cpu = sum_float("t_cpu_s")
tot_cuda, n_cuda = sum_float("t_cuda_s")

agg_speedup = "NA"
if n_cpu > 0 and n_cuda > 0 and n_cpu == n_cuda and tot_cuda > 0:
    agg_speedup = f"{tot_cpu / tot_cuda:.3f}x"

print("")
print("=== Totals & Checks ===")
print(f"Total nraw (observed):        {tot_nraw} (across {n_nraw} tasks)")
print(f"Total reads (observed):       {tot_reads} (across {n_reads} tasks)")
print(f"Total actual DP cells:        {tot_cells} (across {n_cells} tasks)")
print(f"Total CPU time (s):           {tot_cpu:.3f} ({n_cpu} tasks)")
if n_cuda > 0:
    print(f"Total CUDA time (s):          {tot_cuda:.3f} ({n_cuda} tasks)")
    print(f"Aggregate speedup (CPU/CUDA): {agg_speedup}")
print(f"nraw == ref_nraw:             PASS={nraw_pass} FAIL={nraw_fail}")
print(f"validate_cpu:                 PASS={val_cpu_pass} FAIL={val_cpu_fail}")
print(f"validate_cuda:                PASS={val_cuda_pass} FAIL={val_cuda_fail} SKIP={val_cuda_skip}")
print(f"cuda_eq_cpu:                  PASS={eq_pass} FAIL={eq_fail} SKIP={eq_skip}")
if int(empty_tasks) != 0:
    print("SUMMARY: FAIL (no tasks were discovered/executed; tasks.tsv yielded 0 data rows)")
elif int(corr_fail) == 0:
    print("SUMMARY: PASS (all executed correctness checks passed)")
else:
    print(f"SUMMARY: FAIL ({corr_fail} correctness/execution failure(s))")
PY

echo ""
cat "$SUMMARY_TXT"

if [ "$correctness_failures" -ne 0 ] || [ "$empty_tasks" -ne 0 ]; then
  exit 1
fi
