# Task-Level Benchmark Kit (`scripts/bench/`)

Measures per-task denoising correctness and CPU-vs-CUDA wall time on real `HiFi-16S-workflow` Nextflow runs **without re-running the pipeline**.

## RUNS_DIR Is Strictly Read-Only (Important)

`RUNS_DIR` points at real Nextflow pipeline outputs (`runs/mariana_1`, `runs/talal_1`, ...). It is treated as **strictly read-only** and must never be written into.

- Every benchmark tool only **reads** from `RUNS_DIR`; inside the Singularity container it is bind-mounted **`:ro`** (`--bind "$RUNS_DIR:$RUNS_DIR:ro"`).
- **All output goes to a parallel directory**, `results_bench/<jobid>/`, never under `RUNS_DIR`.
- A shared safety guard (`scripts/bench/lib_guard.sh`, plus the equivalent check in `prepare_reference.R`) **refuses to run** (clear message, non-zero exit) if the output dir and `RUNS_DIR` overlap — whether the output dir is inside `RUNS_DIR`, `RUNS_DIR` is inside the output dir, or the two paths are identical. The guard runs *before* any `mkdir`, so a bad path cannot even create a directory under `RUNS_DIR`.

## Pipeline Overview

1. **`discover_tasks.sh <RUNS_DIR>`** — Scans `<RUNS_DIR>/<run>/work/*/*/.command.sh` (or `<RUNS_DIR>/work/...`) for `denoise_independent.R` invocations, resolves staged `filtered.fastq.gz` and `errorfun.rds` symlinks, locates `<sample>.dada.rds` (task dir first, else `<run>/results/dada2/denoised/<sample>.dada.rds`), deduplicates retries/cached tasks by newest existing `ref_rds`, and emits `tasks.tsv` on stdout (diagnostics & skip/dedup counts on stderr).
2. **`prepare_reference.R <tasks.tsv> <ref_dir>`** — Uses `scripts/r/dada_export_lib.R` to export per-task reference TSVs (`denoised.tsv`, `clustering.tsv`, `birth_subs.tsv`, `map.tsv`, `pval.tsv`, `trans.tsv`, `clusterquals.tsv`), `opts.json` (`ref_rds$opts`), and `err_in.tsv` (**authoritative**: `ref_rds$err_in`). Also writes `<ref_dir>/provenance.tsv` recording whether `getErrors(readRDS(errorfun))` matches `ref_rds$err_in` (`identical`, `isTRUE(all.equal)`, `max_abs_diff`) without failing on mismatches (e.g. if `errorfun.rds` was overwritten by a later run), plus `nraw`, `n_asvs`, and `sum_abundances`.
3. **`run_bench.sh <tasks.tsv> <ref_dir> <bench_out>`** — Runs `dada2-gpu dada` with `--backend cpu --threads $THREADS` and (if a GPU is usable and `--backend cuda` is built) `--backend cuda --threads $THREADS`, writing `--stats-json` for each. Asserts CLI dereplicated `nraw` equals reference `nraw`, validates both backends against reference TSVs with `dada2-validate`, verifies CUDA vs CPU outputs are byte-identical (`cmp -s`), enforces per-task timeout (`TIMEOUT`, default `7200`s), continues on failures, and emits `bench_results.tsv` + `summary.txt`. Exits non-zero only if a correctness/execution check fails (slow GPU timing never fails the run).
4. **`slurm_bench.sbatch`** — SLURM wrapper for `pgputest` (`nvidia_l40s:1`, 20 CPUs, 40G, 8h, `ENV_MODE=system` with prebuilt PTX fallback). Builds release `dada2-cli` (`cuda`) + `dada2-validate`, runs `discover -> prepare (singularity) -> run_bench`, and saves everything to `results_bench/<jobid>/`.

## Cluster Usage

Required: `RUNS_DIR` pointing to the Nextflow runs root (`<RUNS_DIR>/<run>/{results,work}` or a single `<run>` dir containing `work/`).
Required: `IMG` — path to a Singularity/Apptainer image containing R with dada2. There is **no built-in default**; the script aborts early if `IMG` is unset or empty. The pipeline's own image, `quay.io/biocontainers/bioconductor-dada2:1.38.0--r45ha27e39d_0`, is the natural choice, e.g. `/path/to/dada2-1.38.0.img`.

### Batch submission (`sbatch`)

```bash
mkdir -p logs
sbatch --export=ALL,RUNS_DIR=/path/to/runs,IMG=/path/to/dada2-1.38.0.img scripts/bench/slurm_bench.sbatch
```

Required overrides via `--export=ALL,...`: `IMG=...`. Optional overrides: `TIMEOUT=7200`, `DADA2_GPU_SCRATCH_MB=1024`, `SINGULARITY_EXTRA_ARGS="-B /data,/scratch"`, `ENV_MODE=system`.

### Interactive session (`srun --pty`)

```bash
srun -p pgputest --gres=gpu:nvidia_l40s:1 --cpus-per-task=20 --mem=40G --time=02:00:00 --pty bash
# inside allocation, from repo root:
RUNS_DIR=/path/to/runs IMG=/path/to/dada2-1.38.0.img bash scripts/bench/slurm_bench.sbatch
```

## Timing Semantics Note

- `t_cpu_s` and `t_cuda_s` in `bench_results.tsv` are **task-level denoising wall times measured by our Rust CLI** (`wall_times_sec.total` from `--stats-json`, covering FASTQ dereplication, `dada` denoising, final alignment/substitutions, and TSV output — plus CUDA init/PTX load on GPU), **not** Nextflow task `realtime` (which includes container/R startup and staging).
- The CPU arm runs with `--threads $THREADS` (default `SLURM_CPUS_PER_TASK`, i.e., `20` on `pgputest`, or `nproc` locally), not single-threaded, so `speedup = t_cpu_s / t_cuda_s` compares GPU against multi-threaded Rust CPU on the same node. Per-phase timing breakdowns (`derep`, `clustering`, `final_subs`, `output`, `total`) are preserved in `results_bench/<jobid>/bench/stats/*.json`.

## What to Send Back

After a cluster run completes, share `results_bench/<jobid>/` (or at minimum):

- `logs/dada2gpu-bench_<jobid>.out` (if submitted via `sbatch`)
- `results_bench/<jobid>/env_and_gpu.txt`
- `results_bench/<jobid>/discover.log`
- `results_bench/<jobid>/prepare.log`
- `results_bench/<jobid>/ref/provenance.tsv`
- `results_bench/<jobid>/bench/bench_results.tsv`
- `results_bench/<jobid>/bench/summary.txt`
- `results_bench/<jobid>/bench/stats/` (JSON breakdowns, if needed for profiling analysis)
