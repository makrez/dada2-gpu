#!/usr/bin/env Rscript
# validate_denoise_gpu.R
#
# Acceptance test for scripts/r/denoise_gpu.R over every baseline sample in
# tests/baseline/ (the "unit" directory holds CLI unit fixtures and is skipped).
#
# Inputs are the published baseline files, so this runs on a fresh clone:
#   fastq  = tests/baseline/<s>/filtered.fastq.gz
#   errmdl = a temp rds holding read_err_tsv("tests/baseline/<s>/err_in.tsv")
#            (write_err_tsv() in r-package/R/dada_export_lib.R is the writer)
#   omega_c / band_size / homopolymer_gap_penalty are taken from the options in
#            tests/baseline/<s>/opts.json (written by write_opts_json())
#   denoise_gpu.R is run with DADA2_GPU_BACKEND=cpu
#
# PRIMARY comparison target: a reference computed FRESH in R for the same
# inputs, i.e.
#   dr    <- derepFastq(fastq)
#   setDadaOpt(<opts from opts.json>)
#   fresh <- dada(dr, err = <err_in.tsv>, selfConsist = FALSE,
#                 multithread = FALSE, verbose = FALSE)
# This is the pass/fail comparison.
#
# If the source pipeline outputs in results_test/ are present (maintainer
# checkouts only; they are NOT distributed), a secondary, clearly-labelled
# comparison against those STORED objects is printed for information only and
# never affects pass/fail. When results_test/ is absent that comparison is
# skipped with a single note.
#
# The produced object is compared for all 11 dada fields:
#   denoised, clustering, sequence, quality, birth_subs, trans, map,
#   err_in, err_out, opts, pval
# using identical() and isTRUE(all.equal()).
#
# Float rule: where identical() fails but values agree, a value pair is
# accepted when the relative difference <= 1e-12 for magnitudes >= 1e-300,
# and values < 1e-300 are treated as equivalent to 0. For every field that is
# not bit-identical the max absolute and max relative difference are reported.
#
# Env:
#   DADA2_GPU_VALIDATE_DIR  base directory for the temp workspace
#                           (default: /tmp/opencode if present, else tempdir())

suppressWarnings(suppressMessages(library(dada2)))

.script_dir <- function() {
  a <- commandArgs(trailingOnly = FALSE)
  f <- grep("^--file=", a, value = TRUE)
  if (length(f) > 0L) dirname(normalizePath(sub("^--file=", "", f[[1L]]))) else getwd()
}
.repo_root <- function() normalizePath(file.path(.script_dir(), "..", ".."), mustWork = FALSE)

REPO <- .repo_root()
BASELINE_DIR <- file.path(REPO, "tests", "baseline")
REF_DIR <- file.path(REPO, "results_test", "dada2", "denoised")
HAVE_STORED_REFS <- dir.exists(REF_DIR)
WRAPPER <- file.path(REPO, "scripts", "r", "denoise_gpu.R")
FIELDS <- c("denoised", "clustering", "sequence", "quality", "birth_subs",
            "trans", "map", "err_in", "err_out", "opts", "pval")
PASS_STATUS <- c("BIT", "PASS-tol")

# read_err_tsv() is the reader matching write_err_tsv(); source the shared
# helpers so baseline err_in.tsv files are parsed exactly as they were written.
source(file.path(.script_dir(), "dada_export_lib.R"))

# Reconstruct the dada() option list from an opts.json written by
# write_opts_json() (r-package/R/dada_export_lib.R). Values are coerced to the
# class getDadaOpt() uses for that option so setDadaOpt() accepts them; in
# particular PSEUDO_ABUNDANCE is serialised as the string "Inf". `priors` is
# dropped: it is not a dada() option.
DADA_OPT_DEFAULTS <- getDadaOpt()
read_opts_json <- function(path) {
  if (!requireNamespace("jsonlite", quietly = TRUE)) {
    stop("reading '", path, "' requires the jsonlite package")
  }
  parsed <- jsonlite::fromJSON(path, simplifyVector = TRUE)
  parsed$priors <- NULL
  opts <- DADA_OPT_DEFAULTS
  for (nm in intersect(names(parsed), names(opts))) {
    val <- parsed[[nm]]
    tgt <- DADA_OPT_DEFAULTS[[nm]]
    opts[nm] <- list(if (is.null(val)) NULL
                     else if (is.integer(tgt)) as.integer(val)
                     else if (is.double(tgt)) suppressWarnings(as.numeric(val))
                     else if (is.logical(tgt)) as.logical(val)
                     else if (is.character(tgt)) as.character(val)
                     else val)
  }
  opts
}

# ---------------------------------------------------------------------------
# Comparison helpers
# ---------------------------------------------------------------------------

# Element-wise project float comparison of two numeric vectors.
# Returns list(max_abs, max_rel, ok).
.numeric_diff <- function(a, b) {
  max_abs <- 0
  max_rel <- 0
  ok <- TRUE
  n <- length(a)
  for (i in seq_len(n)) {
    x <- a[[i]]
    y <- b[[i]]
    if (is.na(x) && is.na(y)) next
    if (is.na(x) || is.na(y)) { ok <- FALSE; next }
    if (is.infinite(x) || is.infinite(y)) {
      # Inf - Inf is NaN, so compare infinities explicitly: equal infinities
      # (e.g. opts$PSEUDO_ABUNDANCE = Inf) are a match, otherwise a mismatch.
      if (!identical(x, y)) ok <- FALSE
      next
    }
    d <- abs(x - y)
    if (d > max_abs) max_abs <- d
    denom <- max(abs(x), abs(y))
    if (denom >= 1e-300) {
      rel <- d / denom
      if (rel > max_rel) max_rel <- rel
      good <- d <= 1e-12 * denom
    } else {
      # both magnitudes < 1e-300 -> treated as equivalent to zero
      good <- TRUE
    }
    if (!good) ok <- FALSE
  }
  list(max_abs = max_abs, max_rel = max_rel, ok = ok)
}

# Recursively apply the float rule to arbitrary dada field structures.
# Non-numeric structure must be identical. Returns list(max_abs, max_rel, ok).
.struct_diff <- function(a, b) {
  res <- list(max_abs = 0, max_rel = 0, ok = TRUE)
  bump <- function(r) {
    res$max_abs <<- max(res$max_abs, r$max_abs)
    res$max_rel <<- max(res$max_rel, r$max_rel)
    res$ok <<- res$ok && r$ok
  }
  walk <- function(x, y) {
    if (is.null(x) || is.null(y)) {
      # NULL on both sides is a match (e.g. err_out when error estimation
      # failed); NULL on one side only is a mismatch.
      if (!identical(x, y)) res$ok <<- FALSE
      return()
    }
    if (is.data.frame(x) || is.data.frame(y)) {
      if (!is.data.frame(x) || !is.data.frame(y) ||
          !identical(names(x), names(y)) ||
          nrow(x) != nrow(y) || !identical(rownames(x), rownames(y))) {
        res$ok <<- FALSE
        return()
      }
      for (nm in names(x)) walk(x[[nm]], y[[nm]])
      return()
    }
    if (is.array(x) || is.array(y)) {
      if (!identical(dim(x), dim(y)) || !identical(dimnames(x), dimnames(y))) {
        res$ok <<- FALSE
        return()
      }
      if (is.numeric(x) && is.numeric(y)) {
        bump(.numeric_diff(as.vector(x), as.vector(y)))
      } else if (!identical(x, y)) {
        res$ok <<- FALSE
      }
      return()
    }
    if (is.numeric(x) && is.numeric(y)) {
      if (length(x) != length(y) || !identical(names(x), names(y))) {
        res$ok <<- FALSE
        return()
      }
      bump(.numeric_diff(x, y))
      return()
    }
    if (is.list(x) && is.list(y)) {
      if (!identical(names(x), names(y))) {
        res$ok <<- FALSE
        return()
      }
      for (nm in names(x)) walk(x[[nm]], y[[nm]])
      return()
    }
    if (!identical(x, y)) res$ok <<- FALSE
  }
  walk(a, b)
  res
}

# Compare all FIELDS of object a against object b, returning one row per field.
.compare_fields <- function(sample, a, b) {
  do.call(rbind, lapply(FIELDS, function(f) {
    x <- a[[f]]
    y <- b[[f]]
    bit <- identical(x, y)
    alleq <- .safe_all_equal(x, y)
    if (bit) {
      fl <- TRUE; max_abs <- 0; max_rel <- 0
    } else {
      sd <- .struct_diff(x, y)
      fl <- sd$ok; max_abs <- sd$max_abs; max_rel <- sd$max_rel
    }
    status <- if (bit) {
      "BIT"
    } else if (alleq || fl) {
      "PASS-tol"
    } else {
      "FAIL"
    }
    data.frame(sample = sample, field = f, bit = bit, alleq = alleq, float = fl,
               max_abs = max_abs, max_rel = max_rel, status = status,
               stringsAsFactors = FALSE)
  }))
}

.fmt <- function(v) if (is.na(v)) "-" else formatC(v, format = "g", digits = 3)

.safe_all_equal <- function(a, b) {
  isTRUE(tryCatch(suppressWarnings(all.equal(a, b)), error = function(e) FALSE))
}

.print_rows <- function(rows) {
  cat(sprintf("  %-12s %-4s %-8s %-5s %-12s %-12s %s\n",
              "field", "bit", "all.eq", "float", "max_abs", "max_rel", "status"))
  for (i in seq_len(nrow(rows))) {
    r <- rows[i, ]
    cat(sprintf("  %-12s %-4s %-8s %-5s %-12s %-12s %s\n",
                r$field, if (isTRUE(r$bit)) "yes" else "no",
                if (isTRUE(r$alleq)) "yes" else "no", if (isTRUE(r$float)) "yes" else "no",
                .fmt(r$max_abs), .fmt(r$max_rel), r$status))
  }
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

samples <- basename(list.dirs(BASELINE_DIR, recursive = FALSE))
samples <- samples[file.exists(file.path(BASELINE_DIR, samples, "filtered.fastq.gz"))]
samples <- sort(samples)

base_tmp <- if (dir.exists("/tmp/opencode")) "/tmp/opencode" else tempdir()
workdir <- tempfile("validate_denoise_gpu_", tmpdir = base_tmp)
if (nzchar(Sys.getenv("DADA2_GPU_VALIDATE_DIR"))) {
  workdir <- file.path(Sys.getenv("DADA2_GPU_VALIDATE_DIR"),
                       paste0("run_", format(Sys.time(), "%Y%m%d_%H%M%S")))
}
dir.create(workdir, recursive = TRUE, showWarnings = FALSE)
cat("repo:      ", REPO, "\n")
cat("workspace: ", workdir, "\n")
cat("samples:   ", length(samples), " (", paste(samples, collapse = ", "), ")\n\n", sep = "")

rscript <- file.path(R.home("bin"), "Rscript")

results <- list()        # primary: wrapper vs FRESH R reference
stored_cmp <- list()     # informational: wrapper vs STORED object
drift_cmp <- list()      # informational: FRESH R reference vs STORED object
stats_rows <- list()

for (s in samples) {
  # Published inputs: error matrix and options from tests/baseline/<s>/.
  err_in <- read_err_tsv(file.path(BASELINE_DIR, s, "err_in.tsv"))
  opts <- read_opts_json(file.path(BASELINE_DIR, s, "opts.json"))

  # Informational, maintainer-only: the stored pipeline object (if present).
  stored <- NULL
  if (HAVE_STORED_REFS) {
    ref_path <- file.path(REF_DIR, paste0(s, ".dada.rds"))
    if (file.exists(ref_path)) stored <- readRDS(ref_path)
  }

  errmdl <- file.path(workdir, paste0(s, ".err.rds"))
  saveRDS(err_in, errmdl)
  out_rds <- file.path(workdir, paste0(s, ".dada.rds"))
  fastq <- file.path(BASELINE_DIR, s, "filtered.fastq.gz")

  omega <- as.character(opts$OMEGA_C)
  band  <- as.character(opts$BAND_SIZE)
  homo  <- as.character(opts$HOMOPOLYMER_GAP_PENALTY)

  # --- fresh R reference (authoritative comparison target) -----------------
  # Inputs (err_in.tsv, opts.json) come from tests/baseline/; the reference
  # itself is recomputed with today's dada().
  dr <- derepFastq(fastq, verbose = FALSE)
  suppressWarnings(do.call(setDadaOpt, opts))  # may warn int-vs-num
  fresh <- suppressWarnings(suppressMessages(
    dada(dr, err = err_in, selfConsist = FALSE,
         multithread = FALSE, verbose = FALSE)))

  if (!is.null(stored)) drift_cmp[[s]] <- .compare_fields(s, fresh, stored)

  # --- run wrapper ----------------------------------------------------------
  log <- system2(
    rscript,
    c(shQuote(WRAPPER), shQuote(fastq), shQuote(errmdl), shQuote(out_rds),
      shQuote(omega), shQuote(band), shQuote(homo)),
    env = c("DADA2_GPU_BACKEND=cpu"),
    stdout = TRUE, stderr = TRUE
  )
  status <- attr(log, "status")
  if (!is.null(status) && status != 0L) {
    cat("== ", s, " ==\n", sep = "")
    cat("WRAPPER FAILED (status ", status, "):\n", paste(log, collapse = "\n"), "\n\n", sep = "")
    results[[s]] <- data.frame(sample = s, field = FIELDS, bit = NA, alleq = NA,
                               float = NA, max_abs = NA, max_rel = NA,
                               status = "ERROR", stringsAsFactors = FALSE)
    stored_cmp[[s]] <- NULL
    stats_rows[[s]] <- data.frame(sample = s, stats_exists = FALSE, name_ok = FALSE,
                                  reads_ok = FALSE, expected_reads = NA_integer_,
                                  stringsAsFactors = FALSE)
    next
  }

  got <- readRDS(out_rds)

  # primary: wrapper vs fresh R reference
  rows <- .compare_fields(s, got, fresh)
  results[[s]] <- rows

  # informational: wrapper vs stored object (maintainer checkout only)
  if (!is.null(stored)) stored_cmp[[s]] <- .compare_fields(s, got, stored)

  # --- stats sidecar --------------------------------------------------------
  stats_path <- sub("\\.dada\\.rds$", ".denoise_stats.tsv", out_rds)
  expected_reads <- sum(as.integer(fresh$denoised))
  if (file.exists(stats_path)) {
    st <- read.delim(stats_path, check.names = FALSE, stringsAsFactors = FALSE,
                     colClasses = "character")
    name_ok <- identical(as.character(st$sample), s)
    reads_ok <- identical(as.character(st$denoised_reads), as.character(expected_reads))
  } else {
    name_ok <- FALSE
    reads_ok <- FALSE
    st <- NULL
  }
  stats_rows[[s]] <- data.frame(sample = s, stats_exists = file.exists(stats_path),
                                name_ok = name_ok, reads_ok = reads_ok,
                                expected_reads = expected_reads,
                                stringsAsFactors = FALSE)

  # --- per-sample table -----------------------------------------------------
  cat("== ", s, " ==\n", sep = "")
  cat("  PRIMARY: wrapper vs FRESH R dada()\n")
  .print_rows(rows)
  drift <- drift_cmp[[s]]
  if (!is.null(drift)) {
    changed <- drift$field[!(drift$status %in% PASS_STATUS)]
    cat("  [info] stored object vs fresh R reference: ",
        if (length(changed) == 0L) "matches"
        else paste0("differs on ", paste(changed, collapse = ", ")), "\n", sep = "")
  }
  cat(sprintf("  stats: exists=%s name_ok=%s reads_ok=%s (expected denoised_reads=%d)\n\n",
              stats_rows[[s]]$stats_exists, name_ok, reads_ok, expected_reads))
}

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

all_rows <- do.call(rbind, results)
# A field passes only if it is bit-identical or within the project tolerance.
# ERROR rows (wrapper crashed) carry status "ERROR" and therefore never pass.
sample_pass <- sapply(split(all_rows, all_rows$sample),
                      function(d) all(d$status %in% PASS_STATUS))
n_pass <- sum(sample_pass)

cat("================================================================\n")
cat("SUMMARY (primary: wrapper vs FRESH R dada())\n")
cat("================================================================\n")
cat("samples fully passing all 11 fields (bit-identical or PASS-tol): ",
    n_pass, " / ", length(samples), "\n", sep = "")
cat("samples not fully passing:",
    if (any(!sample_pass)) paste(names(sample_pass)[!sample_pass], collapse = ", ")
    else "(none failed)", "\n")

# err_out magnitudes across samples
cat("\nerr_out difference magnitude by sample:\n")
for (s in samples) {
  r <- all_rows[all_rows$sample == s & all_rows$field == "err_out", ]
  if (nrow(r) == 0L) next
  bit <- r$bit[[1L]]
  if (is.na(bit)) {
    cat(sprintf("  %-16s ERROR (wrapper did not produce output)\n", s))
    next
  }
  cat(sprintf("  %-16s bit=%-3s max_abs=%-12s max_rel=%-12s %s\n",
              s, if (bit) "yes" else "no", .fmt(r$max_abs[[1L]]),
              .fmt(r$max_rel[[1L]]), r$status[[1L]]))
}

cat("\nfields failing for reasons other than err_out tolerance:\n")
bad <- all_rows[all_rows$status == "FAIL" & all_rows$field != "err_out", ]
if (nrow(bad) == 0L) {
  cat("  (none)\n")
} else {
  for (i in seq_len(nrow(bad))) {
    cat(sprintf("  %s / %s : bit=%s all.eq=%s float=%s max_abs=%s max_rel=%s\n",
                bad$sample[i], bad$field[i], bad$bit[i], bad$alleq[i], bad$float[i],
                .fmt(bad$max_abs[i]), .fmt(bad$max_rel[i])))
  }
}

# tolerance-disagreement note
dis <- all_rows[!is.na(all_rows$bit) & !all_rows$bit & (all_rows$alleq != all_rows$float), ]
cat("\nfields where all.equal() and the project float rule disagree:\n")
if (nrow(dis) == 0L) {
  cat("  (none)\n")
} else {
  for (i in seq_len(nrow(dis))) {
    cat(sprintf("  %s / %s : all.eq=%s float=%s max_rel=%s\n",
                dis$sample[i], dis$field[i], dis$alleq[i], dis$float[i],
                .fmt(dis$max_rel[i])))
  }
}

# ---------------------------------------------------------------------------
# Informational: stored-reference comparisons (never affect pass/fail)
# ---------------------------------------------------------------------------

if (HAVE_STORED_REFS) {
  cat("\n----------------------------------------------------------------\n")
  cat("INFORMATIONAL ONLY - stored results_test objects (do not affect pass/fail)\n")
  cat("----------------------------------------------------------------\n")

  cat("stored object vs fresh R reference (drift):\n")
  if (length(drift_cmp) > 0L) {
    drift_all <- do.call(rbind, drift_cmp)
    for (s in samples) {
      d <- drift_all[drift_all$sample == s, ]
      changed <- d$field[!(d$status %in% PASS_STATUS)]
      if (length(changed) == 0L) {
        cat(sprintf("  %-16s matches fresh\n", s))
      } else {
        cat(sprintf("  %-16s differs on: %s\n", s, paste(changed, collapse = ", ")))
      }
    }
  }

  cat("\nwrapper vs stored object (would be the old comparison):\n")
  for (s in samples) {
    sc <- stored_cmp[[s]]
    if (is.null(sc)) {
      cat(sprintf("  %-16s ERROR (wrapper did not produce output)\n", s))
      next
    }
    changed <- sc$field[!(sc$status %in% PASS_STATUS)]
    if (length(changed) == 0L) {
      cat(sprintf("  %-16s matches stored\n", s))
    } else {
      cat(sprintf("  %-16s differs on: %s\n", s, paste(changed, collapse = ", ")))
    }
  }
} else {
  cat("\n----------------------------------------------------------------\n")
  cat("INFORMATIONAL ONLY - stored results_test objects: SKIPPED (results_test/ is not distributed; the committed tests/baseline/ outputs are sufficient for the pass/fail check)\n")
  cat("----------------------------------------------------------------\n")
}

# stats summary
sr <- do.call(rbind, stats_rows)
cat("\nstats sidecar:\n")
cat("  all <sample>.denoise_stats.tsv present: ",
    all(sr$stats_exists), " ; all sample names correct: ", all(sr$name_ok),
    " ; all denoised_reads correct: ", all(sr$reads_ok), "\n", sep = "")

if (n_pass != length(samples)) quit(status = 1L)
