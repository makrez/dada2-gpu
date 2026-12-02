#!/usr/bin/env bash
# ==============================================================================
# lib_guard.sh — shared safety guards for the task-level benchmark kit.
#
# RUNS_DIR points at the user's real Nextflow pipeline outputs and MUST be
# treated as strictly READ-ONLY. All benchmark output belongs in a parallel
# directory (e.g. results_bench/<jobid>/), never under RUNS_DIR. These helpers
# enforce that invariant so it cannot regress or happen by accident.
#
# This file only defines functions; sourcing it has no side effects and never
# writes anywhere. It is sourced by slurm_bench.sbatch and run_bench.sh;
# prepare_reference.R carries an equivalent check implemented in R.
# ==============================================================================

# bench_canon <path>
#   Canonicalize a path that may not exist yet, without creating anything.
#   Resolves symlinks and "." / ".." components. python3's os.path.realpath is
#   preferred because (unlike `readlink -f`) it also canonicalizes paths whose
#   final components (or parents) do not exist yet; `readlink -f` and a
#   `cd`/`pwd -P` fallback are used otherwise. Returns non-zero (fail closed)
#   if no canonicalizer is available so callers can refuse to proceed.
bench_canon() {
  local path="$1"
  if [ -z "$path" ]; then
    return 2
  fi
  if command -v python3 >/dev/null 2>&1; then
    python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "$path"
    return $?
  fi
  if command -v readlink >/dev/null 2>&1 && readlink -f "$path" >/dev/null 2>&1; then
    readlink -f "$path"
    return 0
  fi
  if [ -d "$path" ]; then
    (cd "$path" && pwd -P)
    return 0
  fi
  return 2
}

# bench_guard_output_dir <runs_dir> <out_dir>
#   Abort (non-zero) if <out_dir> is inside <runs_dir>, or if <runs_dir> is
#   inside <out_dir>, after canonicalizing both. Read-only: never creates or
#   modifies anything. Returns 0 only when the two trees are disjoint.
bench_guard_output_dir() {
  local runs_dir="$1"
  local out_dir="$2"

  if [ -z "$runs_dir" ] || [ -z "$out_dir" ]; then
    echo "ERROR [bench-guard]: RUNS_DIR and output dir must both be non-empty (got RUNS_DIR='$runs_dir', out_dir='$out_dir')." >&2
    return 2
  fi
  if [ ! -d "$runs_dir" ]; then
    echo "ERROR [bench-guard]: RUNS_DIR does not exist or is not a directory: $runs_dir" >&2
    return 2
  fi

  local runs_canon out_canon
  if ! runs_canon="$(bench_canon "$runs_dir")" || [ -z "$runs_canon" ]; then
    echo "ERROR [bench-guard]: could not canonicalize RUNS_DIR: $runs_dir" >&2
    return 2
  fi
  if ! out_canon="$(bench_canon "$out_dir")" || [ -z "$out_canon" ]; then
    echo "ERROR [bench-guard]: could not canonicalize output dir: $out_dir" >&2
    return 2
  fi

  # NB: the leading parts of these case patterns are double-quoted, so the
  # expanded paths are matched literally (only the trailing * is a wildcard).
  # Equality (out == runs) is caught too, because * also matches the empty string.
  case "$out_canon/" in
    "$runs_canon"/*)
      echo "ERROR [bench-guard]: output dir is INSIDE the read-only RUNS_DIR; refusing to continue." >&2
      echo "ERROR [bench-guard]:   RUNS_DIR = $runs_canon" >&2
      echo "ERROR [bench-guard]:   out_dir  = $out_canon" >&2
      echo "ERROR [bench-guard]: write benchmark output to a parallel directory (e.g. results_bench/<jobid>)." >&2
      return 1
      ;;
  esac
  case "$runs_canon/" in
    "$out_canon"/*)
      echo "ERROR [bench-guard]: RUNS_DIR is INSIDE the output dir; refusing to write into a tree containing RUNS_DIR." >&2
      echo "ERROR [bench-guard]:   RUNS_DIR = $runs_canon" >&2
      echo "ERROR [bench-guard]:   out_dir  = $out_canon" >&2
      return 1
      ;;
  esac
  return 0
}

# bench_assert_under <out_dir> <path> [<path> ...]
#   Defensive assertion that every write target lives under <out_dir>.
#   Abort (non-zero) on the first path that is not under <out_dir>.
bench_assert_under() {
  local out_dir="$1"
  shift
  if [ -z "$out_dir" ] || [ "$#" -eq 0 ]; then
    echo "ERROR [bench-guard]: bench_assert_under needs an output dir and at least one path." >&2
    return 2
  fi

  local out_canon
  if ! out_canon="$(bench_canon "$out_dir")" || [ -z "$out_canon" ]; then
    echo "ERROR [bench-guard]: could not canonicalize output dir: $out_dir" >&2
    return 2
  fi

  local p p_canon
  for p in "$@"; do
    if ! p_canon="$(bench_canon "$p")" || [ -z "$p_canon" ]; then
      echo "ERROR [bench-guard]: could not canonicalize write path: $p" >&2
      return 2
    fi
    case "$p_canon/" in
      "$out_canon"/*) ;;
      *)
        echo "ERROR [bench-guard]: refusing to write outside the output dir." >&2
        echo "ERROR [bench-guard]:   out_dir = $out_canon" >&2
        echo "ERROR [bench-guard]:   path    = $p_canon" >&2
        return 1
        ;;
    esac
  done
  return 0
}
