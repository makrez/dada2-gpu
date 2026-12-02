# dada_export_lib.R
#
# Thin loader. The authoritative shared TSV/JSON export helpers now live in the
# installable R package:
#
#     r-package/R/dada_export_lib.R
#
# This file is kept so that existing callers keep working unchanged from a repo
# checkout: scripts/r/export_baseline.R, scripts/r/export_baseline_opts.R,
# scripts/bench/prepare_reference.R, and the container's side-by-side copy of
# scripts/r/dada_export_lib.R. It contains no logic of its own; it only locates
# and source()s the single authoritative copy.
#
# `.dada_export_script_dir()` resolves the directory of the file being source()d
# (innermost source frame) and otherwise falls back to Rscript's `--file=`.

.dada_export_script_dir <- function() {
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

.dada_export_impl <- file.path(.dada_export_script_dir(), "..", "..",
                               "r-package", "R", "dada_export_lib.R")

if (!file.exists(.dada_export_impl)) {
  stop("cannot locate the dada2-gpu shared export helpers at '",
       .dada_export_impl, "'. scripts/r/dada_export_lib.R loads them from ",
       "r-package/R/; keep the r-package/ directory alongside scripts/.")
}

source(.dada_export_impl)
