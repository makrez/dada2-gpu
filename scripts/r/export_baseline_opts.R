#!/usr/bin/env Rscript

# Maintainer-only guard. This script regenerates tests/baseline_opts/ from the
# source pipeline outputs in results_test/. Those outputs are not distributed, so
# fail fast with a clear message instead of failing later on a missing file.
if (!dir.exists("results_test")) {
  stop("export_baseline_opts.R is a maintainer script for regenerating tests/baseline*: ",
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

out_root_env <- Sys.getenv("OUT_ROOT", unset = "")
out_root <- if (nzchar(out_root_env)) out_root_env else "tests/baseline_opts"
dir.create(out_root, recursive = TRUE, showWarnings = FALSE)

export_case <- function(case_name, fq_src, derep, err_in, obj, priors = character(0)) {
  c_dir <- file.path(out_root, case_name)
  dir.create(c_dir, recursive = TRUE, showWarnings = FALSE)

  # Copy filtered.fastq.gz
  file.copy(fq_src, file.path(c_dir, "filtered.fastq.gz"), overwrite = TRUE)

  export_dada_reference(obj, c_dir, err_in = err_in, priors = priors)

  cat(sprintf("Exported %-22s (nclust=%d)\n", case_name, nrow(obj$clustering)))
}

base_samples <- c("ctrl_1010", "ctr_EB")

for (s in base_samples) {
  s_dir <- file.path("tests/baseline", s)
  fq_src <- file.path(s_dir, "filtered.fastq.gz")
  derep <- derepFastq(fq_src)
  err_in <- read_err_tsv(file.path(s_dir, "err_in.tsv"))

  # a) HOMOPOLYMER_GAP_PENALTY=NULL, VECTORIZED_ALIGNMENT=TRUE
  obj_a <- dada(derep, err = err_in, multithread = FALSE, verbose = FALSE,
                HOMOPOLYMER_GAP_PENALTY = NULL, VECTORIZED_ALIGNMENT = TRUE)
  export_case(paste0("a_", s), fq_src, derep, err_in, obj_a)

  # b) HOMOPOLYMER_GAP_PENALTY=NULL, VECTORIZED_ALIGNMENT=FALSE
  obj_b <- dada(derep, err = err_in, multithread = FALSE, verbose = FALSE,
                HOMOPOLYMER_GAP_PENALTY = NULL, VECTORIZED_ALIGNMENT = FALSE)
  export_case(paste0("b_", s), fq_src, derep, err_in, obj_b)

  # c) HOMOPOLYMER_GAP_PENALTY=-1, GREEDY=FALSE, GAPLESS=FALSE, DETECT_SINGLETONS=TRUE
  obj_c <- dada(derep, err = err_in, multithread = FALSE, verbose = FALSE,
                HOMOPOLYMER_GAP_PENALTY = -1, GREEDY = FALSE, GAPLESS = FALSE,
                DETECT_SINGLETONS = TRUE)
  export_case(paste0("c_", s), fq_src, derep, err_in, obj_c)

  # d) HOMOPOLYMER_GAP_PENALTY=-1, MIN_FOLD=2, MIN_HAMMING=2, MIN_ABUNDANCE=2, MAX_CLUST=3, OMEGA_C=1e-10
  obj_d <- dada(derep, err = err_in, multithread = FALSE, verbose = FALSE,
                HOMOPOLYMER_GAP_PENALTY = -1, MIN_FOLD = 2, MIN_HAMMING = 2,
                MIN_ABUNDANCE = 2, MAX_CLUST = 3, OMEGA_C = 1e-10)
  export_case(paste0("d_", s), fq_src, derep, err_in, obj_d)

  # e) priors: pick a low-abundance unique whose non-prior run is not budded,
  #    with priors=c(seq), OMEGA_P=1e-2 (verify a "P" birth actually occurs)
  obj_base <- dada(derep, err = err_in, multithread = FALSE, verbose = FALSE,
                   OMEGA_P = 1e-2)
  non_center_idx <- which(!(names(derep$uniques) %in% obj_base$clustering$sequence))
  # Try candidates with smallest non-prior p-value first, plus singletons (which have p=1 without prior)
  non_center_p <- non_center_idx[order(obj_base$pval[non_center_idx], -derep$uniques[non_center_idx])]
  non_center_s1 <- non_center_idx[derep$uniques[non_center_idx] == 1]
  cand_order <- unique(c(head(non_center_p, 20), head(non_center_s1, 20)))
  found_p <- FALSE
  for (idx in cand_order) {
    cand_seq <- names(derep$uniques)[idx]
    txt <- capture.output(
      obj_e <- dada(derep, err = err_in, priors = c(cand_seq), multithread = FALSE,
                    verbose = 2, OMEGA_P = 1e-2)
    )
    if (any(grepl("Division \\(prior\\)", txt)) && (cand_seq %in% obj_e$clustering$sequence)) {
      cat(sprintf("  [%s] P-birth verified for unique %d (abund=%d): %s\n",
                  s, idx, derep$uniques[idx],
                  paste(grep("Division \\(prior\\)", txt, value = TRUE), collapse = "; ")))
      export_case(paste0("e_", s), fq_src, derep, err_in, obj_e, priors = c(cand_seq))
      found_p <- TRUE
      break
    }
  }
  if (!found_p) {
    stop(sprintf("Failed to trigger a P birth for sample %s!", s))
  }

  # f) BAND_SIZE=0; and BAND_SIZE=-1 with SSE=0; and SSE=1
  obj_f1 <- dada(derep, err = err_in, multithread = FALSE, verbose = FALSE,
                 BAND_SIZE = 0)
  export_case(paste0("f1_", s), fq_src, derep, err_in, obj_f1)

  obj_f2 <- dada(derep, err = err_in, multithread = FALSE, verbose = FALSE,
                 BAND_SIZE = -1, SSE = 0)
  export_case(paste0("f2_", s), fq_src, derep, err_in, obj_f2)

  obj_f3 <- dada(derep, err = err_in, multithread = FALSE, verbose = FALSE,
                 BAND_SIZE = -1, SSE = 1)
  export_case(paste0("f3_", s), fq_src, derep, err_in, obj_f3)

  # g) err truncated to first 20 columns (column padding path)
  err_trunc <- err_in[, 1:20, drop = FALSE]
  obj_g <- dada(derep, err = err_trunc, multithread = FALSE, verbose = FALSE)
  export_case(paste0("g_", s), fq_src, derep, err_trunc, obj_g)

  # h) OMEGA_A=1e-10 (more clusters, stresses shuffle)
  obj_h <- dada(derep, err = err_in, multithread = FALSE, verbose = FALSE,
                OMEGA_A = 1e-10)
  export_case(paste0("h_", s), fq_src, derep, err_in, obj_h)
}

# 18S_sample2 for case a only if < 30 s
s18_dir <- "tests/baseline/18S_sample2"
fq_18s <- file.path(s18_dir, "filtered.fastq.gz")
derep_18s <- derepFastq(fq_18s)
err_18s <- read_err_tsv(file.path(s18_dir, "err_in.tsv"))
t0 <- proc.time()[["elapsed"]]
obj_18s_a <- dada(derep_18s, err = err_18s, multithread = FALSE, verbose = FALSE,
                  HOMOPOLYMER_GAP_PENALTY = NULL, VECTORIZED_ALIGNMENT = TRUE)
dt <- proc.time()[["elapsed"]] - t0
cat(sprintf("18S_sample2 case a elapsed: %.2f s\n", dt))
if (dt < 30.0) {
  export_case("a_18S_sample2", fq_18s, derep_18s, err_18s, obj_18s_a)
} else {
  cat("Skipping a_18S_sample2 (>= 30 s)\n")
}

cat(sprintf("Done exporting targeted baseline_opts datasets to %s/\n", out_root))
