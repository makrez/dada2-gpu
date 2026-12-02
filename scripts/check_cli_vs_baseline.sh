#!/usr/bin/env bash
set -uo pipefail

# Run release dada2-gpu CLI (CPU backend, 1 thread) on all tests/baseline/* and
# tests/baseline_opts/* cases and validate outputs against R baseline directories
# using dada2-validate. Catch CLI writer / validator regressions without a GPU.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

OUT_ROOT="${OUT_ROOT:-/tmp/opencode/cli_vs_baseline}"
mkdir -p "$OUT_ROOT"

cargo build --release -p dada2-cli -p dada2-validate || exit 1

BIN="$ROOT_DIR/target/release/dada2-gpu"
VAL_BIN="$ROOT_DIR/target/release/dada2-validate"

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

total=0
failures=0

run_case() {
  local label="$1"
  local sdir="$2"
  local safe_name="${label//\//_}"
  local out_dir="$OUT_ROOT/${safe_name}"
  local tmp_priors="$OUT_ROOT/${safe_name}_priors.txt"
  rm -rf "$out_dir"

  local priors_file
  priors_file="$(extract_priors_arg "$sdir" "$tmp_priors")"
  local extra_args=()
  if [ -n "$priors_file" ]; then
    extra_args=(--priors "$priors_file")
  fi

  total=$((total + 1))
  if ! "$BIN" dada \
      --fastq "$sdir/filtered.fastq.gz" \
      --err "$sdir/err_in.tsv" \
      --opts "$sdir/opts.json" \
      --out "$out_dir" \
      --backend cpu \
      --threads 1 \
      "${extra_args[@]}" >/dev/null 2>&1; then
    echo "FAIL [cli]      $label"
    failures=$((failures + 1))
    return
  fi

  local val_out
  if val_out="$("$VAL_BIN" --got "$out_dir" --expected "$sdir" 2>&1)"; then
    echo "PASS            $label ($val_out)"
  else
    echo "FAIL [validate] $label: $val_out"
    failures=$((failures + 1))
  fi
}

for sdir in "$ROOT_DIR"/tests/baseline/*/; do
  [ -d "$sdir" ] || continue
  [ -f "$sdir/filtered.fastq.gz" ] || continue
  run_case "baseline/$(basename "$sdir")" "${sdir%/}"
done

for cdir in "$ROOT_DIR"/tests/baseline_opts/*/; do
  [ -d "$cdir" ] || continue
  run_case "opts/$(basename "$cdir")" "${cdir%/}"
done

echo ""
echo "Summary: $((total - failures))/$total passed, $failures failed."
if [ "$failures" -ne 0 ]; then
  exit 1
fi
