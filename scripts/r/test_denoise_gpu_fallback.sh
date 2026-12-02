#!/usr/bin/env bash
#
# Focused acceptance test for the CPU-fallback policy in scripts/r/denoise_gpu.R.
#
# On a host without a usable GPU, requesting DADA2_GPU_BACKEND=cuda must:
#   (a) ABORT non-zero when DADA2_GPU_ALLOW_CPU_FALLBACK is unset,
#   (b) warn and succeed via the cpu backend when it is set to 1,
#   (c) succeed silently when DADA2_GPU_BACKEND=cpu is requested explicitly.
#
# Inputs are the published tests/baseline/ctr_EB files, so this runs on a fresh
# clone: the error-model rds is built from err_in.tsv (read with read_err_tsv(),
# the reader matching write_err_tsv()) and omega_c / band_size /
# homopolymer_gap_penalty are read from opts.json.
#
# Exits 0 on pass, 1 on failure, 0 with "SKIP" when prerequisites are absent.
set -uo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/../.." && pwd)"
wrapper="${script_dir}/denoise_gpu.R"
fastq="${repo_root}/tests/baseline/ctr_EB/filtered.fastq.gz"
err_in_tsv="${repo_root}/tests/baseline/ctr_EB/err_in.tsv"
opts_json="${repo_root}/tests/baseline/ctr_EB/opts.json"
bin="${DADA2_GPU_BIN:-${repo_root}/target/release/dada2-gpu}"
rscript="$(command -v Rscript || true)"

[ -n "${rscript}" ]   || { echo "SKIP: Rscript not found"; exit 0; }
[ -f "${fastq}" ]     || { echo "SKIP: missing ${fastq}"; exit 0; }
[ -f "${err_in_tsv}" ] || { echo "SKIP: missing ${err_in_tsv}"; exit 0; }
[ -f "${opts_json}" ]  || { echo "SKIP: missing ${opts_json}"; exit 0; }
[ -x "${bin}" ]       || { echo "SKIP: dada2-gpu binary not found at ${bin}"; exit 0; }

base_tmp="/tmp/opencode"
[ -d "${base_tmp}" ] || base_tmp="${TMPDIR:-/tmp}"
work="${base_tmp}/test_denoise_gpu_fallback_$$"
mkdir -p "${work}"
trap 'rm -r "${work}" 2>/dev/null' EXIT

export WORK="${work}" REPO="${repo_root}" ERR_TSV="${err_in_tsv}" OPTS_JSON="${opts_json}"
"${rscript}" -e '
suppressWarnings(suppressMessages(library(jsonlite)))
source(file.path(Sys.getenv("REPO"), "scripts", "r", "dada_export_lib.R"))
saveRDS(read_err_tsv(Sys.getenv("ERR_TSV")), file.path(Sys.getenv("WORK"), "err.rds"))
o <- jsonlite::fromJSON(Sys.getenv("OPTS_JSON"), simplifyVector = TRUE)
writeLines(c(as.character(o$OMEGA_C), as.character(o$BAND_SIZE),
             as.character(o$HOMOPOLYMER_GAP_PENALTY)),
           file.path(Sys.getenv("WORK"), "args.txt"))
' >/dev/null 2>&1 || { echo "SKIP: could not build error-model rds"; exit 0; }

readarray -t pargs < "${work}/args.txt"
omega="${pargs[0]}"; band="${pargs[1]}"; homo="${pargs[2]}"
errmdl="${work}/err.rds"

run_case() {  # <log> <expected_status:zero|nonzero> <env...>
  local log="$1"; shift
  local expect="$1"; shift
  env "$@" "${rscript}" "${wrapper}" "${fastq}" "${errmdl}" \
      "${work}/out.dada.rds" "${omega}" "${band}" "${homo}" \
      >"${log}" 2>&1
  local st=$?
  case "${expect}" in
    zero)    [ "${st}" -eq 0 ] ;;
    nonzero) [ "${st}" -ne 0 ] ;;
  esac
}

fail=0

# (a) cuda, fallback unset -> non-zero, clear message, no output
rm -f "${work}/out.dada.rds"
if run_case "${work}/a.log" nonzero -u DADA2_GPU_ALLOW_CPU_FALLBACK DADA2_GPU_BACKEND=cuda; then
  echo "PASS (a): cuda without fallback aborted non-zero"
else
  echo "FAIL (a): expected non-zero exit"; fail=1
fi
grep -q "no usable GPU is available" "${work}/a.log" \
  && echo "PASS (a): message names the unavailable GPU" \
  || { echo "FAIL (a): abort message missing"; fail=1; }
grep -q "DADA2_GPU_ALLOW_CPU_FALLBACK=1" "${work}/a.log" \
  && echo "PASS (a): message documents the opt-in env var" \
  || { echo "FAIL (a): env-var hint missing"; fail=1; }
[ -f "${work}/out.dada.rds" ] \
  && { echo "FAIL (a): output should not exist on abort"; fail=1; } \
  || echo "PASS (a): no output written on abort"

# (b) cuda + fallback=1 -> warn, succeed via cpu
rm -f "${work}/out.dada.rds"
if run_case "${work}/b.log" zero DADA2_GPU_BACKEND=cuda DADA2_GPU_ALLOW_CPU_FALLBACK=1; then
  echo "PASS (b): cuda with fallback=1 succeeded"
else
  echo "FAIL (b): expected zero exit"; fail=1
fi
grep -q "falling back to backend = \"cpu\"" "${work}/b.log" \
  && echo "PASS (b): fallback warning emitted" \
  || { echo "FAIL (b): fallback warning missing"; fail=1; }
[ -f "${work}/out.dada.rds" ] \
  && echo "PASS (b): output written via cpu" \
  || { echo "FAIL (b): output missing"; fail=1; }

# (c) cpu only -> zero exit, silent
rm -f "${work}/out.dada.rds"
if run_case "${work}/c.log" zero -u DADA2_GPU_ALLOW_CPU_FALLBACK DADA2_GPU_BACKEND=cpu; then
  echo "PASS (c): cpu backend succeeded"
else
  echo "FAIL (c): expected zero exit"; fail=1
fi
if [ ! -s "${work}/c.log" ]; then
  echo "PASS (c): cpu backend silent"
else
  echo "FAIL (c): cpu backend produced output:"; sed 's/^/    /' "${work}/c.log"; fail=1
fi
[ -f "${work}/out.dada.rds" ] \
  && echo "PASS (c): output written" \
  || { echo "FAIL (c): output missing"; fail=1; }

[ "${fail}" -eq 0 ] && echo "ALL FALLBACK CHECKS PASSED"
exit "${fail}"
