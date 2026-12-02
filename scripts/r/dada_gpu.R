# dada_gpu.R
#
# Thin loader. The authoritative implementation for the dada2-gpu R
# integration now lives in the installable R package:
#
#     r-package/R/dada_gpu.R          (dada_gpu() + internal helpers)
#     r-package/R/dada_export_lib.R   (shared TSV/JSON export helpers)
#
# This file is kept so that everything which source()s
# scripts/r/dada_gpu.R keeps working from a repo checkout / PATH symlink,
# including the CLI shim scripts/r/denoise_gpu.R (which source()s this file
# relative to its own location). It contains no logic of its own; it only
# locates and source()s the two package sources. There is exactly ONE copy of
# the logic, in r-package/R/. (An installed `dada2gpu` package loads those same
# files as regular package objects, with no source() at runtime.)
#
# `.script_dir()` resolves the directory of the file being source()d (innermost
# source frame) and otherwise falls back to Rscript's `--file=`. normalizePath()
# resolves symlinks, so a symlinked denoise_gpu.R still finds this loader.

# Attach dada2, exactly as this file did before it became a loader, so that
# callers which source() it without first attaching dada2 keep working. (The
# installed package uses declared Imports instead and does not attach anything.)
suppressWarnings(suppressMessages(library(dada2)))

.script_dir <- function() {
  for (i in rev(seq_len(sys.nframe()))) {
    of <- sys.frame(i)$ofile
    if (!is.null(of) && nzchar(of)) {
      return(dirname(normalizePath(of, mustWork = FALSE)))
    }
  }
  a <- commandArgs(trailingOnly = FALSE)
  f <- grep("^--file=", a, value = TRUE)
  if (length(f) > 0L) {
    dirname(normalizePath(sub("^--file=", "", f[[1L]]), mustWork = FALSE))
  } else {
    getwd()
  }
}

.dada2gpu_impl_dir <- file.path(.script_dir(), "..", "..", "r-package", "R")

if (!file.exists(file.path(.dada2gpu_impl_dir, "dada_gpu.R"))) {
  stop("cannot locate the dada2-gpu R implementation at '",
       .dada2gpu_impl_dir, "'. scripts/r/dada_gpu.R loads it from ",
       "r-package/R/; keep the r-package/ directory alongside scripts/.")
}

source(file.path(.dada2gpu_impl_dir, "dada_export_lib.R"))
source(file.path(.dada2gpu_impl_dir, "dada_gpu.R"))
