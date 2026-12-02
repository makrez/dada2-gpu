# dada2-gpu

A Rust reimplementation of the DADA2 amplicon denoising algorithm (`dada()`),
with a CUDA backend, built to reproduce the output of R dada2 1.40.0. It is a
drop-in replacement for the single `dada()` denoising step: hand it the same
filtered FASTQs and error model, get back the same `"dada"` object(s) and the
same sequence table.

This is **not a wrapper** around dada2. It is an independent port of the
algorithm, derived from reading the upstream C++/R sources in
`upstream/dada2-1.40.0/`. It is not affiliated with or endorsed by the dada2
authors. 

## Quickstart in R

Install the R package,then swap in the one GPU call:

```r
remotes::install_github("makrez/dada2-gpu", subdir = "r-package")
library(dada2); library(dada2gpu)

filtFs <- file.path("filtered", paste0(sample.names, "_F_filt.fastq.gz"))
errF   <- learnErrors(filtFs, multithread = TRUE)               # R, unchanged
dadaFs <- dada_gpu(filtFs, err = errF, multithread = TRUE)      # <- the GPU step
seqtab <- makeSequenceTable(dadaFs)                             # R, unchanged
```

Everything is the standard DADA2 tutorial except `dada()` becomes `dada_gpu()`.
The package returns the same S4 `"dada"` object(s) `dada2::dada()` would have,
so `makeSequenceTable()` and every downstream step work unchanged.

**Prerequisite:** the `dada2-gpu` binary must be on `PATH`, or pointed to by
`DADA2_GPU_BIN`. See [Install](#install).

## Running it in a Nextflow pipeline

A Nextflow integration exists for the [HiFi-16S-workflow pipeline](https://github.com/makrez/HiFi-16S-workflow) process
`dada2_denoise_gpu`, selected with `--denoise_backend gpu`, running the
container `makrezdocker/dada2-gpu:0.1.2`.

The container needs Singularity/Apptainer `--nv` to expose the host NVIDIA
driver (see [docs/container.md](docs/container.md)).

## Install

### Build

```sh
# CPU only — no CUDA toolkit needed
cargo build --release

# GPU (CUDA feature)
cargo build --release -p dada2-cli --features cuda
```

No `nvcc` is required for the CUDA build: the PTX is prebuilt and committed in
`crates/dada2-cuda/ptx/`, and `build.rs` falls back to it automatically (or set
`DADA2_CUDA_USE_PREBUILT_PTX=1` to force the committed PTX). Regenerate the PTX
with `scripts/gpu/build_ptx.sh` whenever the kernel changes.

### Container

A prebuilt image is published as `makrezdocker/dada2-gpu:0.1.2`
(digest `sha256:e36781e324aefdd16723eb16ce7bdae5288a7eea0b9f790183d9461142fdf425`,
1.69 GB). It needs Singularity/Apptainer `--nv` to expose the host NVIDIA
driver. See [docs/container.md](docs/container.md) for coordinates, environment
variables, and Docker/Apptainer examples.

### GPU requirements

NVIDIA GPU with compute capability **≥ 7.0**. PTX is embedded for sm_70/75/80/86/89
plus a compute_80 fallback.

## Limitations

- **No `pool=TRUE` / pseudo-pooling.** Per-sample denoising only; the
  `PSEUDO_*` options are inert.
- **No `selfConsist` and no `learnErrors`.** The error matrix must be supplied
  (`MAX_CONSIST` is inert). Learn errors in R.
- **`USE_QUALS=FALSE` is rejected** with a clear error, because R dada2's own
  behaviour there is undefined (it indexes a possibly-absent quality array).
- **Options only partly verified.** All 23 `getDadaOpt()` options are parsed and
  honoured, but only 13 have been verified at non-default values. The following
  are honoured yet have only ever been tested at their defaults: `MATCH`,
  `MISMATCH`, `GAP_PENALTY`, `KDIST_CUTOFF`, `USE_KMERS`, `MAX_CONSIST`,
  `PSEUDO_ABUNDANCE`, `PSEUDO_PREVALENCE`. Changing the scoring parameters or
  the k-mer screen would exercise untested code.
- **GPU requires NVIDIA**, compute capability ≥ 7.0 (PTX embedded for
  sm_70/75/80/86/89 plus a compute_80 fallback).
- **`dada_gpu()` rejects a directory path.** `dada2::dada()` accepts a directory
  and expands it via `parseFastqDirectory()`; `dada_gpu()` requires explicit
  FASTQ file paths and errors on a directory.
- **`dada_gpu()` takes FASTQ paths, not `derep` objects.** `dada2::dada()`
  denoises dereplicated objects (e.g. from `derepFastq()`); `dada_gpu()` accepts
  filtered FASTQ paths and dereplicates internally.

## Command-line use

Two binaries are produced: `dada2-gpu` (denoising) and `dada2-validate`
(comparison).

### `dada2-gpu derep`

```
dada2-gpu derep <fastq> --out <dir>
```

`<fastq>` is plain or `.fastq.gz`. Writes `derep_uniques.tsv`,
`derep_quals.tsv`, `derep_map.tsv` into `<dir>`.

### `dada2-gpu dada`

```
dada2-gpu dada \
  --fastq <file> --err <err.tsv> --opts <opts.json> --out <dir> \
  [--priors <file>] [--backend cpu|emu|cuda] [--threads N] \
  [--stats-json <file>] [--gpu-scratch-mb N]
```

| Flag | Meaning |
|------|---------|
| `--fastq <file>` | Input FASTQ (plain or `.fastq.gz`). |
| `--err <err.tsv>` | Input 16×N error matrix TSV. |
| `--opts <opts.json>` | DADA options JSON. |
| `--out <dir>` | Output directory (`denoised.tsv`, `clustering.tsv`, `birth_subs.tsv`, `map.tsv`, `pval.tsv`, `trans.tsv`, `clusterquals.tsv`). |
| `--priors <file>` | Optional prior sequences (FASTA, or one sequence per line). |
| `--backend <b>` | `cpu` (default; reference, multithreaded), `emu` (CPU emulation of the exact GPU kernel, to validate the kernel without hardware), or `cuda` (GPU; only present when built with `--features cuda`). |
| `--threads N` | Thread count for CPU backends (default 1). Also passed to the CUDA backend. |
| `--stats-json <file>` | Write run statistics JSON (counts, DP cells, wall times, GPU device). |
| `--gpu-scratch-mb N` | GPU scratch memory budget in MiB (default 1024, or `DADA2_GPU_SCRATCH_MB`). Only present when built with the `cuda` feature. |

The three backends: `cpu` is the reference multithreaded implementation, `emu`
is a CPU emulation of the exact GPU kernel (so the kernel can be validated
without hardware), and `cuda` is the actual GPU path — available only when the
binary is built with `--features cuda`.

### `dada2-validate`

```
dada2-validate --got <dir> --expected <dir>
```

Compares a generated output directory against a baseline reference directory and
prints `PASS (...)` with float statistics, or fails.

### Worked example

```sh
# 1. Dereplicate
target/release/dada2-gpu derep sample.fastq.gz --out derep_out/

# 2. Denoise (example inputs as used by the baseline cases)
target/release/dada2-gpu dada \
  --fastq tests/baseline/ctr_EB/filtered.fastq.gz \
  --err   tests/baseline/ctr_EB/err_in.tsv \
  --opts  tests/baseline/ctr_EB/opts.json \
  --out   denoised_out/ \
  --backend cuda --threads 1

# 3. Validate the produced TSVs against the R reference directory
target/release/dada2-validate --got denoised_out/ --expected tests/baseline/ctr_EB/
```

`tests/baseline/<sample>/` and `tests/baseline_opts/<case>/` are worked examples of
every input and output file format (see below).

### R wrapper

```
Rscript scripts/r/denoise_gpu.R <fastq> <errorfun.rds> <out.dada.rds> \
  <omega_c> <band_size> <homopolymer_gap_penalty>
```

A drop-in replacement for the pipeline's denoise step that writes a real S4
`dada` object (and a `<out>.denoise_stats.tsv`). The last two arguments accept
`NA`/`NULL`/`""`/`null` to mean "do not override".

Environment variables:

| Variable | Default | Meaning |
|----------|---------|---------|
| `DADA2_GPU_BIN` | `<repo>/target/release/dada2-gpu` | Path to the CLI. |
| `DADA2_GPU_BACKEND` | `cuda` | `cuda`, `cpu`, or `emu`. |
| `DADA2_GPU_ALLOW_CPU_FALLBACK` | unset | Opt-in (`1`/`true`/`TRUE`). Without it, a missing/failed GPU is a **hard error** rather than a silent CPU run. |

### Input file formats

- **`err.tsv`** — a 16-row substitution-error matrix. First column `transition`
  (`A2A`, `A2C`, …, `T2T`); remaining columns are named by quality score
  (`0`, `1`, …) and hold the error probability. See
  `tests/baseline/ctr_EB/err_in.tsv`.
- **`opts.json`** — a flat JSON object of `getDadaOpt()` option names to values,
  e.g. `BAND_SIZE`, `OMEGA_A`, `GAP_PENALTY`, `SSE`, `USE_QUALS`, etc. See
  `tests/baseline/ctr_EB/opts.json`.

## How it is verified

Correctness is claimed against R dada2 1.40.0 `dada()`, where *equality* means:

> all discrete fields are bit-identical (ASV sequences, abundances, n0/n1/nunq,
> birth_from, birth_ham, map, trans), and floating-point fields are equal within
> **1e-12 relative difference**, with values below **1e-300** treated as zero.

Floating-point fields are deliberately *not* required to be bit-identical.
R itself is not bitwise reproducible across platforms in the subnormal range and
for libm-dependent values: `exp`/`log` in the Poisson p-value path differ by
about 1 ULP between glibc versions. The 1e-12 tolerance is the same standard R
would have to meet against itself on another machine.

### Measured results

All of the following were measured; none are projections.

| # | Result | Detail |
|---|--------|--------|
| 1 | Baseline suite, NVIDIA L40S cluster | **31 configurations pass**, each with three simultaneous checks: CPU multithreaded == CPU single-threaded; CUDA == CPU (byte-identical output files); CUDA == R dada2 (under the rule above). The 31 cases cover all four aligners (homopolymer, vectorized, unbanded, gapless), priors, SSE modes 0/1/2, `BAND_SIZE` 16/0/-1, and non-default `OMEGA_A`/`OMEGA_C`/`OMEGA_P`/`MIN_FOLD`/`MIN_HAMMING`/`MIN_ABUNDANCE`/`MAX_CLUST`/`GREEDY`/`GAPLESS`/`DETECT_SINGLETONS`. |
| 2 | R `ppois` port | **5,200 values bit-identical** to R 4.6.2's `ppois`. |
| 3 | `denoise_gpu.R` wrapper | **10/10 samples**, all **11 `dada` object fields**, versus a freshly computed R `dada()` reference — verified both on the host (R 4.6.2 / dada2 1.40.0) and inside the container (R 4.5.2 / dada2 1.38.0). |
| 4 | Real production data | 32 PacBio HiFi 16S samples via the Nextflow pipeline: **352 field comparisons, 0 failures** — 256 bit-identical, 96 within tolerance. Every discrete field exactly equal. `clustering` differed only in `birth_fold` (8 samples) and `birth_pval` (1 sample), at a maximum relative difference of **1.8e-16**. Per-sample ASV and read-count tables identical. |
| 5 | Performance, same 32-sample run | Denoising total **157.7 min CPU** (mean 296 s/sample, mean 2806 %cpu ≈ 28 cores) vs **51.7 min GPU** (mean 97 s/sample, mean 110 %cpu ≈ 1 core) → **3.05× faster wall-clock** and roughly **78× less CPU time**. |
| 6 | Baseline-suite timings (small test samples, L40S) | Long 18S samples: 13.7 s on 1 CPU thread, 3.79 s on 20 threads, **0.59 s on GPU**. |

### Measured caveats

Only the homopolymer aligner has a CUDA kernel; the vectorized and unbanded
aligner paths run on CPU. Configurations using those aligners are therefore
**slower on GPU** than on CPU. Typical PacBio settings (`BAND_SIZE=16`,
`HOMOPOLYMER_GAP_PENALTY=-1`) use the fast homopolymer path.

### Testing / reproducing the claim

```sh
cargo test --release
```

This runs the baseline suites. Two large fixtures are gitignored and regenerable;
the committed compressed subsets are used automatically, and the tests skip with
instructions if neither is present. See
[scripts/r/README.md](scripts/r/README.md) for regeneration.

```sh
./scripts/check_cli_vs_baseline.sh
```

Runs the CLI over all 31 cases and validates against the R references.

**What a clone can and cannot reproduce.** The committed baseline outputs for the
10 samples (`tests/baseline/`) and the 31 option cases (`tests/baseline_opts/`)
**are** included, so `cargo test --release` and
`./scripts/check_cli_vs_baseline.sh` work from a fresh clone. The raw input data
(`data/`) and the source pipeline outputs (`results_test/`) are **not** currently
distributed, so the baseline outputs cannot be regenerated from scratch, and the
real-data results quoted above (the 32-sample PacBio HiFi production run, and the
65-sample run) are not reproducible from this repository alone.

GPU validation on a cluster:
[`scripts/gpu/slurm_gpu_validation.sbatch`](scripts/gpu/slurm_gpu_validation.sbatch)
(see [scripts/gpu/README_HPC.md](scripts/gpu/README_HPC.md)).

## Provenance / attribution

The implementation was developed with AI-assisted coding tools under author supervision; correctness was established by bitwise and tolerance-bounded comparison against R dada2 1.40.0 (see Availability).

- Derived from **dada2 1.40.0**, Bioconductor branch `RELEASE_3_23`, commit
  `52cd78e3b6e3733e1307508aa74623f392cc9fb3`.
- Authors of dada2: Benjamin Callahan, Paul McMurdie, Susan Holmes. Cite:

  > Callahan BJ, McMurdie PJ, Rosen MJ, Han AW, Johnson AJA, Holmes SP (2016).
  > "DADA2: High-resolution sample inference from Illumina amplicon data."
  > *Nature Methods* 13:581-583.

- `upstream/dada2-1.40.0/` holds an unmodified reference snapshot under its own
  licence, kept for provenance and exactness verification.

## Licence

Released under the **GNU Lesser General Public License, version 3.0 only**
(SPDX: `LGPL-3.0-only`). The full text is in [LICENSE](LICENSE); LGPL-3
incorporates the terms of GPL version 3, whose text is included in
[LICENSE.GPL-3](LICENSE.GPL-3).

Copyright (C) 2026 Marco Kreuzer

This licence is **provisional**, pending clarification of an upstream
inconsistency: dada2's `DESCRIPTION` declares LGPL-2 while the `LICENSE` file it
ships contains the LGPL version 3 text. The snapshot in
`upstream/dada2-1.40.0/` remains under its own upstream licence and is **not**
relicensed by this project.
