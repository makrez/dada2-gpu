#!/usr/bin/env Rscript

# Maintainer-only guard. This script regenerates tests/baseline/ from the source
# pipeline outputs in results_test/. Those outputs are not distributed, so fail
# fast with a clear message instead of failing later on a missing file.
if (!dir.exists("results_test")) {
  stop("export_baseline.R is a maintainer script for regenerating tests/baseline*: ",
       "it requires the source pipeline outputs in results_test/, which are not ",
       "distributed. Users do not need to run it: the baseline outputs are ",
       "committed. Aborting.", call. = FALSE)
}

suppressPackageStartupMessages({
  library(dada2)
  library(jsonlite)
})

script_dir <- local({
  args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", args, value = TRUE)
  if (length(file_arg) > 0) dirname(normalizePath(sub("^--file=", "", file_arg[1])))
  else "scripts/r"
})
source(file.path(script_dir, "dada_export_lib.R"))

samples <- list(
  ctr_EB          = list(minLen = 1000, maxLen = 1600),
  ctr_MM          = list(minLen = 1000, maxLen = 1600),
  ctr_msa_3001    = list(minLen = 1000, maxLen = 1600),
  ctr_zymo_com    = list(minLen = 1000, maxLen = 1600),
  ctr_zymo_log    = list(minLen = 1000, maxLen = 1600),
  `18S_mock_sample` = list(minLen = 3500, maxLen = 6000),
  `18S_sample1`   = list(minLen = 3000, maxLen = 5500),
  `18S_sample2`   = list(minLen = 3000, maxLen = 5500),
  ctrl_1010       = list(minLen = 500,  maxLen = 1000),
  ctrl2_1010      = list(minLen = 500,  maxLen = 1000)
)

out_root_env <- Sys.getenv("OUT_ROOT", unset = "")
out_root <- if (nzchar(out_root_env)) out_root_env else "tests/baseline"
dir.create(out_root, recursive = TRUE, showWarnings = FALSE)

samples_env <- Sys.getenv("SAMPLES", unset = "")
selected_samples <- if (nzchar(samples_env)) {
  strsplit(samples_env, ",", fixed = TRUE)[[1]]
} else {
  names(samples)
}

cat(sprintf("%-18s %6s %8s %8s %8s %8s %s\n",
            "sample", "in", "filtered", "sum_unq", "n_unq", "obj_map", "match"))

for (s in selected_samples) {
  rds_path <- sprintf("results_test/dada2/denoised/%s.dada.rds", s)
  fq_in    <- sprintf("results_test/preprocessing/filtered_input_FASTQ/%s.filterQ20.downsampled.fastq.gz", s)
  s_dir    <- file.path(out_root, s)
  dir.create(s_dir, recursive = TRUE, showWarnings = FALSE)

  obj <- readRDS(rds_path)

  fq_filt <- file.path(s_dir, "filtered.fastq.gz")
  f_out <- filterAndTrim(
    fq_in, fq_filt,
    maxEE = 2,
    minLen = samples[[s]]$minLen,
    maxLen = samples[[s]]$maxLen,
    truncQ = 0,
    rm.phix = FALSE
  )

  derep <- derepFastq(fq_filt)

  n_in       <- as.integer(f_out[1, 1])
  n_filtered <- as.integer(f_out[1, 2])
  sum_unq    <- sum(derep$uniques)
  n_unq      <- length(derep$uniques)
  n_obj_map  <- length(obj$map)
  ok <- (n_filtered == sum_unq) && (n_unq == n_obj_map)

  cat(sprintf("%-18s %6d %8d %8d %8d %8d %s\n",
              s, n_in, n_filtered, sum_unq, n_unq, n_obj_map, ifelse(ok, "OK", "MISMATCH")))

  if (!ok) {
    stop(sprintf("Count mismatch for sample %s!", s))
  }

  write_derep_tsvs(derep, s_dir)
  export_dada_reference(obj, s_dir)
}

cat(sprintf("Done exporting baseline datasets to %s/\n", out_root))
