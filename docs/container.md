# dada2-gpu container image

Reference / operations notes for the published container image that packages the
`dada2-gpu` Rust CLI together with the R wrapper `denoise_gpu.R`.

## Coordinates

| Field                     | Value |
| ------------------------- | ----- |
| Repository                | `makrezdocker/dada2-gpu` |
| Pushed tags               | `0.1.0`, `0.1.2` and `latest` (`latest` == `0.1.2`) |
| Digest `0.1.2` / `latest` | `sha256:e36781e324aefdd16723eb16ce7bdae5288a7eea0b9f790183d9461142fdf425` |
| Digest `0.1.0`            | `sha256:77e534af97ce36c482f1b3b567d69fe65c51fb104adf2036917c251beabd5cb2` |
| `0.1.1`                   | Built locally but **never pushed**; superseded by `0.1.2` and **not available** in the registry. |

`0.1.2` is pushed, and `latest` now points at the **same digest** as `0.1.2`.
`0.1.0` remains pushed under its own digest. `0.1.1` was built locally but never
published, so it must not be referenced as an available tag.

### What `0.1.2` adds over `0.1.0`

1. **Fail-fast GPU policy** — a requested `cuda` backend that is unavailable
   aborts non-zero instead of silently falling back to CPU, unless
   `DADA2_GPU_ALLOW_CPU_FALLBACK=1` (see the env-var table below).
2. **Installed `dada2gpu` R package** — the image installs the package, and
   `denoise_gpu.R` prefers `library(dada2gpu)`, falling back to a relative
   `source()` only in a repo checkout.

> **⚠️ `0.1.2`'s CUDA path is NOT verified on real GPU hardware.** All
> verification of `0.1.2` used the CPU backend. Only `0.1.0` has actually
> exercised its CUDA path, on an NVIDIA L40S. The next GPU pipeline run is
> therefore the **first real test of `0.1.2`'s CUDA path**. With fail-fast
> enabled (the default), a driver problem or a missing `--nv` / `--gpus` now
> causes a **visible task failure** rather than a silent CPU fallback.

## What is inside

- **Base image**: `quay.io/biocontainers/bioconductor-dada2:1.38.0--r45ha27e39d_0`
  (Bioconductor DADA2 **1.38.0**, R **4.5.2**). The builder and runtime stages
  use the *same* base so the glibc/sysroot of the binary matches the runtime.
- **Our binaries** (Rust) copied to `/usr/local/bin/`:
  - `dada2-gpu` — the denoising CLI (built with the `cuda` feature).
  - `dada2-validate` — output comparator.
- **R package**: the installable `dada2gpu` R package (see `r-package/`) is
  copied to `/opt/dada2-gpu/r-package` and installed into the image's R library
  with `R CMD INSTALL`, so `library(dada2gpu)` works inside the container. It
  drives the Rust CLI and reassembles the same S4 `"dada"` object that
  `dada2::dada()` would have returned.
- **Pipeline entry point**: `denoise_gpu.R` is installed at
  `/opt/dada2-gpu/denoise_gpu.R` and exposed on `PATH` via the symlink
  `/usr/local/bin/denoise_gpu.R` (**Nextflow calls it by name**, so the symlink
  must remain on `PATH`). It prefers the installed `dada2gpu` package and falls
  back to `source()`ing the in-repo implementation
  (`scripts/r/dada_gpu.R` -> `r-package/R/`) when run from a repo checkout.
- **Working directory**: `/data` (mount your data there).

## Environment variables

| Variable | Default in image | Meaning |
| -------- | ---------------- | ------- |
| `DADA2_GPU_BIN` | `/usr/local/bin/dada2-gpu` | Path to the CLI the wrapper drives. |
| `DADA2_GPU_BACKEND` | `cuda` | `cuda`, `cpu` or `emu`. The explicit `cpu` path never touches the GPU and never warns. |
| `DADA2_GPU_ALLOW_CPU_FALLBACK` | unset | When `1`/`true`/`TRUE`, a failed/unavailable `cuda` backend is allowed to fall back to `cpu` with a prominent warning. **Unset, a `cuda` request that cannot run aborts non-zero** instead of silently running on CPU (so a GPU run can never be mistaken for a CPU run). |

Example, GPU run under Docker:

```bash
docker run --gpus all -v "$PWD:/data" makrezdocker/dada2-gpu:0.1.2 \
  Rscript /opt/dada2-gpu/denoise_gpu.R <filtered.fastq.gz> <err.rds> \
    <out.dada.rds> <omega_c> <band_size> <homopolymer_gap_penalty>
```

Explicit CPU run (no GPU, no `--gpus`, no warning):

```bash
docker run -v "$PWD:/data" -e DADA2_GPU_BACKEND=cpu \
  makrezdocker/dada2-gpu:0.1.2 ...
```

## Building

```bash
docker/build_and_push.sh            # build + tag :0.1.2 and :latest locally
docker/build_and_push.sh --push     # build + tag + push both tags
```

Pushing is gated behind the explicit `--push` flag; a bare invocation only
builds locally. `IMAGE_REPO` / `IMAGE_TAG` override the coordinates (the default
`IMAGE_TAG` is `0.1.2`). The script records the current `git rev-parse HEAD` and
UTC build date as build args.

## Running under Singularity / Apptainer

The required flag for GPU use is **`--nv`**. It binds the host's NVIDIA driver
libraries (`libcuda.so.*`, `libnvidia-ml.so.*`, device nodes) into the
container; without it the CUDA backend cannot load the driver and — with
`DADA2_GPU_ALLOW_CPU_FALLBACK` unset — the wrapper aborts.

```bash
# GPU run
apptainer exec --nv docker://makrezdocker/dada2-gpu:0.1.2 \
  Rscript /opt/dada2-gpu/denoise_gpu.R ...

# CPU run (no --nv)
apptainer exec docker://makrezdocker/dada2-gpu:0.1.2 \
  env DADA2_GPU_BACKEND=cpu Rscript /opt/dada2-gpu/denoise_gpu.R ...
```

On older systems the command is `singularity` instead of `apptainer`, with the
same `--nv` semantics. Pulling to a local SIF and running is equivalent:

```bash
apptainer pull dada2-gpu-0.1.2.sif docker://makrezdocker/dada2-gpu:0.1.2
apptainer exec --nv dada2-gpu-0.1.2.sif ...
```

## Why no CUDA toolkit is needed in the image

- The `dada2-gpu` binary is built with the committed prebuilt PTX
  (`DADA2_CUDA_USE_PREBUILT_PTX=1`); the kernel PTX is **embedded** in the
  binary and originates from `crates/dada2-cuda/ptx/` (committed to the repo).
  No `nvcc` runs during the image build.
- At runtime the binary **dlopens `libcuda.so.1`** from the host GPU driver via
  `cudarc`'s fallback dynamic-loading, so the image neither ships nor needs a
  CUDA toolkit or `libcudart`. The host driver (and, for containers, `--nv` /
  `--gpus all`) is all that is required.

Consequence: the image runs on any host whose NVIDIA driver supports the
embedded PTX; no toolkit version in the image constrains the host.

## Rebuild triggers

The image embeds the compiled binaries, the installed `dada2gpu` R package and
the `denoise_gpu.R` entry point, so it **must be rebuilt whenever any of those
changes**:

- anything under `crates/` that affects the CLI/binaries — in particular the
  kernel source `crates/dada2-cuda/kernels/homo_align.cu` and the committed PTX
  under `crates/dada2-cuda/ptx/` (including `SOURCE_SHA256`);
- anything under `r-package/` (the installed `dada2gpu` R package);
- anything under `scripts/r/` (the `denoise_gpu.R` pipeline entry point and its
  loader);
- `docker/Dockerfile` / `docker/build_and_push.sh` themselves.

Rebuild with `docker/build_and_push.sh` (add `--push` to refresh the registry),
then update the digest in this document.

## Known cosmetic issue: revision label is `unknown`

The image's `org.opencontainers.image.revision` label reads **`unknown`** even
though `docker/build_and_push.sh` supplies the current `git rev-parse HEAD` as a
build arg. This is attributed to this host having only the **legacy Docker
builder** (no BuildKit/buildx), not to the binaries or scripts. It is cosmetic
only: it does not affect the compiled binaries, the R scripts, or runtime
behaviour. Resolving it would require a builder that populates the revision
(e.g. BuildKit), or passing the revision through in a way the legacy builder
honours; until then the label stays `unknown`.

A raw `docker build` (as used by the verification recipe) also leaves
`org.opencontainers.image.version` at its `0.1.0` default, because the version
is only supplied as a build arg by `docker/build_and_push.sh`. Build through the
script (with `IMAGE_TAG=0.1.2`) to get a matching version label.
