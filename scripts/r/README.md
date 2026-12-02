# R baseline-fixture generators

These scripts emit the baseline fixtures consumed by `crates/dada2-core/tests/`.
They require the `dada2` R package and must be run from the repository root.

## Which scripts run on a clone

The committed `tests/baseline/` and `tests/baseline_opts/` outputs are enough to
run these verification scripts from a fresh clone; they read only committed files:

- `validate_denoise_gpu.R` — compares the `denoise_gpu.R` wrapper against a fresh
  R `dada()` reference for all 10 baseline samples, using each sample's committed
  `tests/baseline/<sample>/{filtered.fastq.gz,err_in.tsv,opts.json}`. Run it with
  `DADA2_GPU_BACKEND=cpu Rscript scripts/r/validate_denoise_gpu.R`. If a
  maintainer checkout happens to have `results_test/`, it additionally prints an
  informational comparison against those stored objects; otherwise that section
  is skipped with a note.
- `test_denoise_gpu_fallback.sh` — checks the CUDA→CPU fallback policy on the
  committed `tests/baseline/ctr_EB` inputs.

The scripts below are **maintainer-only**: they regenerate committed fixtures
from the source pipeline and require the source pipeline outputs in
`results_test/`, which are **not distributed**. Each exits with a clear error if
`results_test/` is missing. Users do not need to run them because their outputs
are committed.

- `export_baseline.R` — regenerates `tests/baseline/`.
- `export_baseline_opts.R` — regenerates `tests/baseline_opts/`.
- `repro_check.R` — historical development check; its recorded output is in
  `repro_check.out.txt`.

`export_align_baseline.R` and `export_unit_baseline.R` (below) generate the
large gitignored fixtures and do not need `results_test/`.

## Full fixtures (large, gitignored)

The full sweep writes uncompressed files and is the default when the subset
environment variables are unset:

```sh
Rscript scripts/r/export_align_baseline.R
Rscript scripts/r/export_unit_baseline.R
```

Outputs:

- `tests/baseline/unit/align.tsv` — 16,632 rows (2,772 pairs × 6 parameter sets)
- `tests/baseline/unit/kmer_dist.tsv` — 5,000 rows
- `tests/baseline/unit/ppois.tsv` — committed, unchanged (~0.3 MB)

`align.tsv` and `kmer_dist.tsv` are **gitignored**: they stay on disk for local
full-rigour runs but are never committed (see `.gitignore`).

## Committed subsets (small, gzipped)

Set the environment variable to select a deterministic subset and write a
gzipped fixture instead:

```sh
ALIGN_SUBSET_PAIRS=100 Rscript scripts/r/export_align_baseline.R
KMER_SUBSET_ROWS=1000 Rscript scripts/r/export_unit_baseline.R
```

Outputs:

- `tests/baseline/unit/align_subset.tsv.gz` — 600 rows (100 pairs × 6 parameter sets)
- `tests/baseline/unit/kmer_dist_subset.tsv.gz` — 1,000 rows

Selection is deterministic (no RNG in the subset path) and spans all 10 samples,
covering equal- and unequal-length pairs plus the long 18S alignments (3.0–5.7 kb).
The subset is held to the same bitwise-identity standard as the full fixture,
just on fewer rows. `export_unit_baseline.R` also rewrites `ppois.tsv` on every run.

## Fixture precedence in the Rust tests

`baseline_align` and `baseline_kmers` resolve fixtures in this order:

1. full uncompressed `tests/baseline/unit/align.tsv` / `kmer_dist.tsv` if present;
2. else the committed `*_subset.tsv.gz`;
3. else the test skips (it does not fail).
