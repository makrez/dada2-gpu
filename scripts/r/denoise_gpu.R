#!/usr/bin/env Rscript
# denoise_gpu.R
#
# Drop-in replacement for the pipeline's DADA2 denoise step. Instead of calling
# R's dada(), it drives the dada2-gpu Rust CLI and reassembles an S4 "dada"
# object that is byte-for-byte equivalent to the one dada() would have stored.
#
# This is a thin CLI shim: all shared logic lives in dada_gpu.R (sourced
# below), and the actual denoising is done by dada_gpu().
#
# Usage (6 positional args, same as the pipeline script):
#   Rscript scripts/r/denoise_gpu.R <filtered_fastq> <error_model_rds> \
#     <output_dada_rds> <omega_c> <band_size> <homopolymer_gap_penalty>
#
# Args 5 (band_size) and 6 (homopolymer_gap_penalty) accept the sentinels
# "NA", "NULL", "" and "null" meaning "not supplied -> do not override".
# arg 4 (omega_c) is numeric and always supplied.
#
# Also writes a stats file next to <output_dada_rds>:
#   <output minus ".dada.rds">.denoise_stats.tsv  with columns
#   sample, denoised_reads
#
# Environment variables:
#   DADA2_GPU_BIN      path to the dada2-gpu binary
#                      (default <repo_root>/target/release/dada2-gpu)
#   DADA2_GPU_BACKEND  "cuda" (default), "cpu" or "emu". When "cuda" is
#                      requested, the wrapper ABORTS with a non-zero status if
#                      cuda is unavailable/unusable, unless
#                      DADA2_GPU_ALLOW_CPU_FALLBACK opts into a CPU fallback.
#   DADA2_GPU_ALLOW_CPU_FALLBACK  when "1"/"true"/"TRUE" (case-insensitive),
#                      permit falling back to backend "cpu" (with a prominent
#                      warning) when the requested cuda backend is unavailable.
#                      Unset or any other value: abort instead of silently
#                      running on CPU. The explicit DADA2_GPU_BACKEND=cpu path
#                      always runs on CPU without a warning.
#   NXF_TASK_CPUS / SLURM_CPUS_PER_TASK  thread count
#   DADA2_GPU_ERRFUN   name of a function to use as errorEstimationFunction
#                      (default loessErrfun)

suppressWarnings(suppressMessages(library(dada2)))

# Locate this script (used by the source() fallback below). `--file=` resolves
# correctly when invoked via Rscript, including through a PATH symlink.
.local_script_dir <- function() {
  a <- commandArgs(trailingOnly = FALSE)
  f <- grep("^--file=", a, value = TRUE)
  if (length(f) > 0L) {
    dirname(normalizePath(sub("^--file=", "", f[[1L]]), mustWork = FALSE))
  } else {
    getwd()
  }
}
# Prefer the installed `dada2gpu` package (as in the container image); fall
# back to source()ing the in-repo implementation so a bare checkout still
# works. When the package is used, the internal helpers are taken from its
# namespace. The CLI contract of this shim is unchanged either way.
if (requireNamespace("dada2gpu", quietly = TRUE)) {
  dada_gpu             <- dada2gpu::dada_gpu
  .resolve_threads_env <- dada2gpu:::.resolve_threads_env
  .save_rds_atomic     <- dada2gpu:::.save_rds_atomic
  .write_stats_atomic  <- dada2gpu:::.write_stats_atomic
} else {
  source(file.path(.local_script_dir(), "dada_gpu.R"))
}

.arg_missing <- function(x) {
  is.na(x) || !nzchar(x) || x %in% c("NA", "NULL", "null")
}

main <- function() {
  args <- commandArgs(trailingOnly = TRUE)
  if (length(args) < 6L) {
    stop("usage: denoise_gpu.R <filtered_fastq> <error_model_rds> ",
         "<output_dada_rds> <omega_c> <band_size> <homopolymer_gap_penalty>")
  }
  filtered_fastq       <- args[[1L]]
  error_model_rds      <- args[[2L]]
  output_dada_rds      <- args[[3L]]
  omega_c              <- as.numeric(args[[4L]])
  band_size_arg        <- args[[5L]]
  homopolymer_arg      <- args[[6L]]
  band_supplied        <- !.arg_missing(band_size_arg)
  homopolymer_supplied <- !.arg_missing(homopolymer_arg)

  if (is.na(omega_c)) stop("omega_c is not numeric: ", args[[4L]])

  # --- inputs -------------------------------------------------------------
  err_obj <- readRDS(error_model_rds)

  overrides <- list(OMEGA_C = omega_c)
  if (band_supplied) {
    overrides$BAND_SIZE <- as.integer(band_size_arg)
  }
  if (homopolymer_supplied) {
    overrides$HOMOPOLYMER_GAP_PENALTY <- as.integer(homopolymer_arg)
  }

  # Threads keep the shim's historical env-var precedence.
  threads <- .resolve_threads_env()

  # --- denoise (shared implementation) ------------------------------------
  dd <- do.call(dada_gpu,
                c(list(fastq = filtered_fastq, err = err_obj,
                       multithread = threads, backend = NULL, verbose = FALSE),
                  overrides))

  # --- save ---------------------------------------------------------------
  .save_rds_atomic(dd, output_dada_rds)

  stats_path <- sub("\\.dada\\.rds$", ".denoise_stats.tsv", output_dada_rds)
  sample_name <- sub("\\.dada\\.rds$", "", basename(output_dada_rds))
  .write_stats_atomic(sample_name, sum(as.integer(dd$clustering$abundance)),
                      stats_path)

  invisible(NULL)
}

main()
