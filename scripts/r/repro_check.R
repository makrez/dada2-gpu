#!/usr/bin/env Rscript

# Historical development check. It compares against stored pipeline objects in
# results_test/, which are not distributed, so fail fast with a clear message
# instead of failing later on a missing file.
if (!dir.exists("results_test")) {
  stop("repro_check.R is a historical development check that requires the source ",
       "pipeline outputs in results_test/, which are not distributed. It is kept ",
       "for the record only; users do not need to run it. Aborting.", call. = FALSE)
}

suppressPackageStartupMessages({
  library(dada2)
})

cat("dada2 version:", as.character(packageVersion("dada2")), "\n")
cat("Pipeline inspection (results_test/pipeline_info):\n")
cat("  - Workflow process: DADA2_WORKFLOW:dada2_denoise_independent (pool = FALSE, independent per-sample)\n")
cat("  - Pre-denoising step: DADA2_WORKFLOW:dada2_filter_ccs (filterAndTrim on filtered_input_FASTQ/*.filterQ20.downsampled.fastq.gz)\n")
cat("    * ctrl_1010 (ITS): maxEE=2, minLen=500, maxLen=1000, truncQ=0, rm.phix=FALSE (from execution_report.html)\n")
cat("    * ctr_EB (16S): maxEE=2, minLen=1000, maxLen=1600, truncQ=0, rm.phix=FALSE (matches 116 filtered_reads in filter_stats.tsv)\n")
cat("    * 18S_mock_sample (18S): maxEE=2, minLen=3500, maxLen=6000, truncQ=0, rm.phix=FALSE (matches 123 filtered_reads in filter_stats.tsv)\n\n")

samples <- list(
  ctr_EB = list(minLen = 1000, maxLen = 1600),
  `18S_mock_sample` = list(minLen = 3500, maxLen = 6000),
  ctrl_1010 = list(minLen = 500, maxLen = 1000)
)

fields <- c("denoised", "clustering", "birth_subs", "map", "pval", "sequence")

results_rows <- list()
timings <- list()

for (s in names(samples)) {
  rds_path <- sprintf("results_test/dada2/denoised/%s.dada.rds", s)
  fq_path <- sprintf("results_test/preprocessing/filtered_input_FASTQ/%s.filterQ20.downsampled.fastq.gz", s)
  obj <- readRDS(rds_path)

  tmp_fq <- tempfile(pattern = paste0(s, "_filtered_"), fileext = ".fastq.gz")
  on.exit(if (file.exists(tmp_fq)) unlink(tmp_fq), add = TRUE)

  f_out <- filterAndTrim(
    fq_path, tmp_fq,
    maxEE = 2,
    minLen = samples[[s]]$minLen,
    maxLen = samples[[s]]$maxLen,
    truncQ = 0,
    rm.phix = FALSE
  )

  derep <- derepFastq(tmp_fq)
  unlink(tmp_fq)

  setDadaOpt(obj$opts)
  t0 <- proc.time()[["elapsed"]]
  dd <- dada(derep, err = obj$err_in, selfConsist = FALSE, multithread = FALSE)
  elapsed <- proc.time()[["elapsed"]] - t0
  timings[[s]] <- elapsed

  cat(sprintf("=== Sample: %s (in=%d, filtered=%d, uniques=%d, obj_map=%d, dada_time=%.4fs) ===\n",
              s, f_out[1, 1], f_out[1, 2], length(derep$uniques), length(obj$map), elapsed))

  for (fld in fields) {
    val_new <- dd[[fld]]
    val_ref <- obj[[fld]]
    is_ident <- identical(val_new, val_ref)
    ae <- all.equal(val_new, val_ref)
    is_ae <- isTRUE(ae)
    status <- if (is_ident) "PASS" else if (is_ae) "PASS(all.equal)" else "FAIL"

    results_rows[[length(results_rows) + 1]] <- data.frame(
      sample = s,
      field = fld,
      identical = is_ident,
      all_equal = is_ae,
      status = status,
      stringsAsFactors = FALSE
    )

    if (!is_ident) {
      cat(sprintf("  [%s] %s: identical=FALSE, all.equal=%s\n",
                  s, fld, if (is_ae) "TRUE" else paste(ae, collapse = "; ")))
      if (fld == "clustering" && is.data.frame(val_new) && is.data.frame(val_ref)) {
        for (col in union(names(val_new), names(val_ref))) {
          if (!identical(val_new[[col]], val_ref[[col]])) {
            cat(sprintf("    clustering$%s differs: %s\n",
                        col, paste(all.equal(val_new[[col]], val_ref[[col]]), collapse = "; ")))
          }
        }
      }
    }
  }
}

cat("\n=== Summary Table ===\n")
df <- do.call(rbind, results_rows)
print(df, row.names = FALSE)

cat("\n=== Timings (seconds, dada() only, multithread=FALSE) ===\n")
for (s in names(timings)) {
  cat(sprintf("  %-18s %.4f s\n", s, timings[[s]]))
}
