# dada2gpu

An unofficial R interface to the **dada2-gpu** Rust CLI: a GPU-accelerated
reimplementation of the DADA2 denoising step (`dada2::dada()`). `dada_gpu()`
drives the external binary and returns the same S4 `"dada"` object(s) that
`dada2::dada()` would have returned.

This package is **not** affiliated with, endorsed by, or a wrapper around the
`dada2` R package or its authors. The `dada2-gpu` binary is a separate artifact
and is not bundled here.

## Install

```r
# from the repository root
R CMD INSTALL r-package
# or
remotes::install_github("makrez/dada2-gpu", subdir = "r-package")
```

## Prerequisite: the dada2-gpu binary

`dada_gpu()` needs the `dada2-gpu` executable. Either put it on your `PATH` or
point `DADA2_GPU_BIN` at it:

```sh
cargo build --release            # produces target/release/dada2-gpu
export DADA2_GPU_BIN="$PWD/target/release/dada2-gpu"
```

If no binary can be found the call fails with an actionable error naming
`DADA2_GPU_BIN` and the `cargo build --release` command.

## Usage

```r
library(dada2gpu)
err <- readRDS("error_model.rds")                       # from dada2::learnErrors()
d   <- dada_gpu("sample.fastq.gz", err = err,
                backend = "cpu", OMEGA_C = 1e-40, BAND_SIZE = 16)
print(d)
```

See `?dada_gpu` for parameters, the sample-naming rule, and the backend
environment variables (`DADA2_GPU_BIN`, `DADA2_GPU_BACKEND`,
`DADA2_GPU_ALLOW_CPU_FALLBACK`).

> Released under the GNU Lesser General Public License, version 3.0 only (SPDX `LGPL-3.0-only`); provisional
> pending an upstream inconsistency: dada2's `DESCRIPTION` declares LGPL-2 while the `LICENSE` it ships
> contains the LGPL version 3 text. See the root `LICENSE` and `LICENSE.GPL-3` for the full text and attribution.
