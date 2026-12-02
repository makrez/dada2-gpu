#!/usr/bin/env bash
# READ-ONLY CONTRACT: RUNS_DIR (the first argument) contains real Nextflow
# pipeline outputs and is treated strictly read-only. This script only READS
# from it (discovered tasks are printed to stdout) and never writes into it;
# all benchmark output belongs in a parallel directory (e.g. results_bench/<jobid>/).
set -euo pipefail

usage() {
  cat >&2 <<'EOF'
Usage: scripts/bench/discover_tasks.sh <RUNS_DIR> [> tasks.tsv]

Discover Nextflow `dada2_denoise_independent` tasks under <RUNS_DIR>.
Expects <RUNS_DIR>/<run>/{results,work} (or a single run dir containing work/).
Scans work/*/*/.command.sh for `denoise_independent.R`, resolves fastq,
errorfun.rds, and <sample>.dada.rds (falling back to
<run>/results/dada2/denoised/<sample>.dada.rds), deduplicates retried/cached
tasks by preferring newest existing ref_rds, and prints TSV to stdout.
Diagnostics and skip/duplicate counts are printed to stderr.
EOF
}

if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
  usage
  exit 0
fi

if [ "$#" -ne 1 ]; then
  usage
  exit 2
fi

RUNS_DIR="$1"
if [ ! -d "$RUNS_DIR" ]; then
  echo "ERROR: RUNS_DIR does not exist or is not a directory: $RUNS_DIR" >&2
  exit 2
fi

python3 - "$RUNS_DIR" <<'PY'
import os
import re
import shlex
import sys
from collections import defaultdict

runs_root = os.path.realpath(sys.argv[1])

run_dirs = []
if os.path.isdir(os.path.join(runs_root, "work")):
    run_dirs.append((os.path.basename(runs_root), runs_root))
else:
    for entry in sorted(os.listdir(runs_root)):
        cand = os.path.join(runs_root, entry)
        if os.path.isdir(cand) and os.path.isdir(os.path.join(cand, "work")):
            run_dirs.append((entry, cand))

if not run_dirs:
    print(f"WARNING: No <run>/work directories found under {runs_root}", file=sys.stderr)


def find_command_sh_files(work_dir):
    # Nextflow work layout: work/<hh>/<hash>/.command.sh
    matches = []
    try:
        hh_entries = sorted(os.listdir(work_dir))
    except OSError:
        return matches
    for hh in hh_entries:
        hh_path = os.path.join(work_dir, hh)
        if not os.path.isdir(hh_path):
            continue
        try:
            hash_entries = sorted(os.listdir(hh_path))
        except OSError:
            continue
        for h in hash_entries:
            cmd_path = os.path.join(hh_path, h, ".command.sh")
            if os.path.isfile(cmd_path):
                matches.append(cmd_path)
    return matches


def parse_denoise_args(cmd_path):
    with open(cmd_path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()
    if "denoise_independent.R" not in text:
        return None  # Not a denoise task

    # Join shell line continuations
    joined = re.sub(r"\\\r?\n", " ", text)
    for raw_line in joined.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "denoise_independent.R" not in line:
            continue
        try:
            tokens = shlex.split(line, comments=True, posix=True)
        except ValueError:
            tokens = line.split()
        # Split on common shell command separators if multiple commands on one line
        segments = []
        cur = []
        for tok in tokens:
            if tok in (";", "&&", "||", "|"):
                if cur:
                    segments.append(cur)
                    cur = []
            else:
                cur.append(tok)
        if cur:
            segments.append(cur)

        for seg in segments:
            for idx, tok in enumerate(seg):
                if os.path.basename(tok) == "denoise_independent.R":
                    args = seg[idx + 1 :]
                    if len(args) >= 6:
                        return args[:6]
                    return ("PARSE_ERROR", f"expected 6 args after denoise_independent.R, got {len(args)}")
    return ("PARSE_ERROR", "denoise_independent.R found in file but invocation could not be parsed")


def resolve_in_dir(task_dir, rel_or_abs):
    p = rel_or_abs if os.path.isabs(rel_or_abs) else os.path.join(task_dir, rel_or_abs)
    return os.path.realpath(p)


total_cmd_sh = 0
matched_denoise = 0
skipped_parse = 0
skipped_missing_fastq = 0
skipped_missing_ref = 0
missing_errorfun_count = 0

candidates = defaultdict(list)

for run_name, run_dir in run_dirs:
    work_dir = os.path.join(run_dir, "work")
    cmd_files = find_command_sh_files(work_dir)
    total_cmd_sh += len(cmd_files)
    for cmd_path in cmd_files:
        parsed = parse_denoise_args(cmd_path)
        if parsed is None:
            continue
        matched_denoise += 1
        task_dir = os.path.realpath(os.path.dirname(cmd_path))
        if isinstance(parsed, tuple) and parsed[0] == "PARSE_ERROR":
            skipped_parse += 1
            print(f"SKIP [parse_error] run={run_name} task_dir={task_dir}: {parsed[1]}", file=sys.stderr)
            continue

        arg_fastq, arg_err, arg_out_rds, omega_c, band_size, hp_gap = parsed
        out_base = os.path.basename(arg_out_rds)
        if out_base.endswith(".dada.rds"):
            sample = out_base[: -len(".dada.rds")]
        elif out_base.endswith(".rds"):
            sample = out_base[: -len(".rds")]
        else:
            sample = out_base

        fastq_path = resolve_in_dir(task_dir, arg_fastq)
        if not os.path.isfile(fastq_path):
            skipped_missing_fastq += 1
            print(
                f"SKIP [missing_fastq] run={run_name} sample={sample} task_dir={task_dir} fastq={fastq_path}",
                file=sys.stderr,
            )
            continue

        ref_in_task = resolve_in_dir(task_dir, arg_out_rds)
        ref_fallback = os.path.realpath(os.path.join(run_dir, "results", "dada2", "denoised", f"{sample}.dada.rds"))
        if os.path.isfile(ref_in_task):
            ref_rds = ref_in_task
            in_task_dir = True
        elif os.path.isfile(ref_fallback):
            ref_rds = ref_fallback
            in_task_dir = False
        else:
            skipped_missing_ref += 1
            print(
                f"SKIP [missing_ref_rds] run={run_name} sample={sample} task_dir={task_dir} "
                f"checked=({ref_in_task}, {ref_fallback})",
                file=sys.stderr,
            )
            continue

        err_path = resolve_in_dir(task_dir, arg_err)
        if not os.path.isfile(err_path):
            err_fallback = os.path.realpath(os.path.join(run_dir, "results", "dada2", "error_model", "errorfun.rds"))
            if os.path.isfile(err_fallback):
                err_path = err_fallback
            else:
                missing_errorfun_count += 1
                err_path = "MISSING"
                print(
                    f"WARN [missing_errorfun] run={run_name} sample={sample} task_dir={task_dir}",
                    file=sys.stderr,
                )

        ref_mtime = os.stat(ref_rds).st_mtime_ns
        cmd_mtime = os.stat(cmd_path).st_mtime_ns
        candidates[(run_name, sample)].append(
            {
                "run": run_name,
                "sample": sample,
                "task_dir": task_dir,
                "fastq": fastq_path,
                "errorfun": err_path,
                "ref_rds": ref_rds,
                "omega_c": omega_c,
                "band_size": band_size,
                "hp_gap": hp_gap,
                "in_task_dir": in_task_dir,
                "ref_mtime": ref_mtime,
                "cmd_mtime": cmd_mtime,
            }
        )

dup_groups = 0
dup_dropped = 0
selected = []

for (run_name, sample), items in sorted(candidates.items()):
    if len(items) > 1:
        dup_groups += 1
        dup_dropped += len(items) - 1
        items_sorted = sorted(
            items,
            key=lambda x: (x["in_task_dir"], x["ref_mtime"], x["cmd_mtime"], x["task_dir"]),
            reverse=True,
        )
        chosen = items_sorted[0]
        dropped_dirs = [x["task_dir"] for x in items_sorted[1:]]
        print(
            f"DEDUP run={run_name} sample={sample} count={len(items)} "
            f"kept={chosen['task_dir']} (in_task_dir={chosen['in_task_dir']}, ref={chosen['ref_rds']}) "
            f"dropped={','.join(dropped_dirs)}",
            file=sys.stderr,
        )
        selected.append(chosen)
    else:
        selected.append(items[0])

header = ["run", "sample", "task_dir", "fastq", "errorfun", "ref_rds", "omega_c", "band_size", "hp_gap"]
print("\t".join(header))
for row in selected:
    print(
        "\t".join(
            [
                row["run"],
                row["sample"],
                row["task_dir"],
                row["fastq"],
                row["errorfun"],
                row["ref_rds"],
                row["omega_c"],
                row["band_size"],
                row["hp_gap"],
            ]
        )
    )

print(
    f"discover_tasks summary: runs={len(run_dirs)} work_cmds={total_cmd_sh} "
    f"denoise_cmds={matched_denoise} emitted={len(selected)} "
    f"skipped_parse={skipped_parse} skipped_missing_fastq={skipped_missing_fastq} "
    f"skipped_missing_ref={skipped_missing_ref} missing_errorfun={missing_errorfun_count} "
    f"dup_groups={dup_groups} dup_dropped={dup_dropped}",
    file=sys.stderr,
)
PY