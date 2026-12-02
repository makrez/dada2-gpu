#!/usr/bin/env Rscript
# READ-ONLY CONTRACT: RUNS_DIR (when set) points at real Nextflow pipeline
# outputs and is treated strictly read-only. This script only READS task/ref
# inputs from it and never writes into it; every path it writes lives under the
# output directory (see the guard below and lib_guard.sh for the shell side).

suppressPackageStartupMessages({
  library(dada2)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) == 1 && args[1] %in% c("-h", "--help")) {
  cat("Usage: prepare_reference.R <tasks.tsv> <outdir>\n", file = stderr())
  quit(save = "no", status = 0)
}
if (length(args) != 2) {
  cat("Usage: prepare_reference.R <tasks.tsv> <outdir>\n", file = stderr())
  quit(save = "no", status = 2)
}

tasks_tsv <- args[1]
out_dir <- args[2]

if (!file.exists(tasks_tsv)) {
  stop(sprintf("tasks.tsv does not exist: %s", tasks_tsv))
}

script_dir <- local({
  cmd_args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", cmd_args, value = TRUE)
  if (length(file_arg) > 0) dirname(normalizePath(sub("^--file=", "", file_arg[1])))
  else "scripts/bench"
})
export_lib <- file.path(dirname(script_dir), "r", "dada_export_lib.R")
if (!file.exists(export_lib)) {
  stop(sprintf("Cannot find dada_export_lib.R at: %s", export_lib))
}
source(export_lib)

# --- Safety guard: never write benchmark output inside the read-only RUNS_DIR --
# RUNS_DIR (when set) is treated strictly read-only. Abort if the requested
# output dir and RUNS_DIR overlap (either tree containing the other, including
# identical paths), mirroring bench_guard_output_dir() in lib_guard.sh. This runs
# before dir.create() so a bad path cannot even create a directory under RUNS_DIR.
runs_dir <- Sys.getenv("RUNS_DIR", unset = "")
is_within <- function(path, parent) {
  path == parent || startsWith(path, paste0(parent, "/"))
}
if (nzchar(runs_dir)) {
  if (!dir.exists(runs_dir)) {
    cat(sprintf("ERROR [bench-guard]: RUNS_DIR does not exist or is not a directory: %s\n", runs_dir),
        file = stderr())
    quit(save = "no", status = 2)
  }
  runs_canon <- normalizePath(runs_dir, mustWork = FALSE)
  out_canon_guard <- normalizePath(out_dir, mustWork = FALSE)
  if (is_within(out_canon_guard, runs_canon) || is_within(runs_canon, out_canon_guard)) {
    cat(sprintf(
      paste0(
        "ERROR [bench-guard]: output dir and RUNS_DIR must not overlap; refusing to continue.\n",
        "ERROR [bench-guard]:   RUNS_DIR = %s\n",
        "ERROR [bench-guard]:   out_dir  = %s\n",
        "ERROR [bench-guard]: write benchmark output to a parallel directory (e.g. results_bench/<jobid>).\n"
      ),
      runs_canon, out_canon_guard
    ), file = stderr())
    quit(save = "no", status = 2)
  }
} else {
  cat("WARNING [bench-guard]: RUNS_DIR is not set; skipping RUNS_DIR/output mutual-containment check.\n",
      file = stderr())
}

dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
refs_root <- file.path(out_dir, "refs")
dir.create(refs_root, recursive = TRUE, showWarnings = FALSE)
refs_root <- normalizePath(refs_root, mustWork = TRUE)

# --- Defensive assertion: every write target must live under the output dir --
# Mirrors bench_assert_under() in lib_guard.sh. Guards against a path (or a
# per-task ref dir derived from metadata) escaping the output tree.
out_canon <- normalizePath(out_dir, mustWork = TRUE)
assert_under_out <- function(paths) {
  for (p in paths) {
    p_canon <- normalizePath(p, mustWork = FALSE)
    if (!is_within(p_canon, out_canon)) {
      stop(sprintf(
        "ERROR [bench-guard]: refusing to write outside the output dir.\n  out_dir = %s\n  path    = %s",
        out_canon, p_canon
      ))
    }
  }
}

tasks <- read.delim(
  tasks_tsv,
  sep = "\t",
  header = TRUE,
  stringsAsFactors = FALSE,
  check.names = FALSE,
  colClasses = "character",
  quote = "",
  comment.char = ""
)

required_cols <- c("run", "sample", "task_dir", "fastq", "errorfun", "ref_rds", "omega_c", "band_size", "hp_gap")
missing_cols <- setdiff(required_cols, colnames(tasks))
if (length(missing_cols) > 0) {
  stop(sprintf("tasks.tsv missing required columns: %s", paste(missing_cols, collapse = ", ")))
}

prov_path <- file.path(out_dir, "provenance.tsv")
prep_path <- file.path(out_dir, "prepared_tasks.tsv")

# Assert all fixed write targets live under the output dir before writing any.
assert_under_out(list(out_dir, refs_root, prov_path, prep_path))

prov_header <- c(
  "run", "sample", "nraw", "n_asvs", "sum_abundances",
  "errorfun_path", "errorfun_exists", "err_identical", "err_all_equal",
  "err_max_abs_diff", "ref_dir", "status", "notes"
)
prep_header <- c(required_cols, "ref_dir", "nraw", "n_asvs", "sum_abundances", "status")

if (nrow(tasks) == 0) {
  warning("tasks.tsv contains 0 tasks; writing empty provenance.tsv and prepared_tasks.tsv.")
  writeLines(paste(prov_header, collapse = "\t"), prov_path)
  writeLines(paste(prep_header, collapse = "\t"), prep_path)
  quit(save = "no", status = 0)
}

sanitize_comp <- function(s) {
  s <- gsub("[/\\\\[:space:]]+", "_", s)
  if (!nzchar(s)) "unknown" else s
}

prov_rows <- vector("list", nrow(tasks))
prep_rows <- vector("list", nrow(tasks))

n_ok <- 0L
n_err <- 0L
n_err_mismatch <- 0L
n_err_missing <- 0L

for (i in seq_len(nrow(tasks))) {
  row <- tasks[i, , drop = FALSE]
  run_name <- row$run[[1]]
  sample_name <- row$sample[[1]]
  err_path <- row$errorfun[[1]]
  ref_rds_path <- row$ref_rds[[1]]

  task_ref_dir <- file.path(refs_root, sanitize_comp(run_name), sanitize_comp(sample_name))
  assert_under_out(list(task_ref_dir))

  status <- "OK"
  notes <- character(0)
  nraw_str <- "NA"
  nasv_str <- "NA"
  sum_abund_str <- "NA"
  err_exists_str <- "FALSE"
  err_ident_str <- "FALSE"
  err_alleq_str <- "FALSE"
  err_maxdiff_str <- "NA"

  obj <- tryCatch(readRDS(ref_rds_path), error = function(e) e)
  if (inherits(obj, "error")) {
    status <- "ERROR"
    notes <- c(notes, sprintf("readRDS_failed:%s", gsub("[\t\r\n]+", " ", conditionMessage(obj))))
    n_err <- n_err + 1L
    cat(sprintf("ERROR [%s/%s] failed to read ref_rds %s: %s\n",
                run_name, sample_name, ref_rds_path, conditionMessage(obj)), file = stderr())
  } else if (!is.list(obj) || is.null(obj$err_in) || is.null(obj$opts) || is.null(obj$map)) {
    status <- "ERROR"
    notes <- c(notes, "invalid_dada_object")
    n_err <- n_err + 1L
    cat(sprintf("ERROR [%s/%s] ref_rds is not a valid dada object: %s\n",
                run_name, sample_name, ref_rds_path), file = stderr())
  } else {
    export_res <- tryCatch({
      export_dada_reference(obj, task_ref_dir, err_in = obj$err_in)
      TRUE
    }, error = function(e) e)

    if (inherits(export_res, "error")) {
      status <- "ERROR"
      notes <- c(notes, sprintf("export_failed:%s", gsub("[\t\r\n]+", " ", conditionMessage(export_res))))
      n_err <- n_err + 1L
      cat(sprintf("ERROR [%s/%s] export failed: %s\n",
                  run_name, sample_name, conditionMessage(export_res)), file = stderr())
    } else {
      n_ok <- n_ok + 1L
      nraw_val <- length(obj$map)
      nasv_val <- length(obj$denoised)
      sum_abund_val <- sum(as.numeric(obj$denoised))
      nraw_str <- as.character(nraw_val)
      nasv_str <- as.character(nasv_val)
      sum_abund_str <- sprintf("%.0f", sum_abund_val)

      # Provenance check: compare getErrors(readRDS(errorfun)) vs obj$err_in (never fail)
      if (!nzchar(err_path) || identical(err_path, "MISSING") || !file.exists(err_path)) {
        n_err_missing <- n_err_missing + 1L
        notes <- c(notes, "errorfun_missing")
      } else {
        err_exists_str <- "TRUE"
        err_check <- tryCatch({
          ef_obj <- readRDS(err_path)
          ef_mat <- getErrors(ef_obj)
          is_ident <- identical(ef_mat, obj$err_in)
          is_alleq <- isTRUE(all.equal(ef_mat, obj$err_in))
          max_diff <- if (identical(dim(ef_mat), dim(obj$err_in))) {
            max(abs(ef_mat - obj$err_in))
          } else {
            NA_real_
          }
          list(ok = TRUE, ident = is_ident, alleq = is_alleq, max_diff = max_diff, dim_ef = dim(ef_mat))
        }, error = function(e) e)

        if (inherits(err_check, "error")) {
          notes <- c(notes, sprintf("errorfun_read_error:%s", gsub("[\t\r\n]+", " ", conditionMessage(err_check))))
        } else {
          err_ident_str <- ifelse(err_check$ident, "TRUE", "FALSE")
          err_alleq_str <- ifelse(err_check$alleq, "TRUE", "FALSE")
          if (!is.na(err_check$max_diff)) {
            err_maxdiff_str <- sprintf("%.17g", err_check$max_diff)
          } else {
            notes <- c(notes, sprintf("errorfun_dim_mismatch:%s_vs_%s",
                                      paste(err_check$dim_ef, collapse = "x"),
                                      paste(dim(obj$err_in), collapse = "x")))
          }
          if (!err_check$alleq) {
            n_err_mismatch <- n_err_mismatch + 1L
            notes <- c(notes, sprintf("errorfun_mismatch(max_abs_diff=%s)", err_maxdiff_str))
          } else if (!err_check$ident) {
            notes <- c(notes, sprintf("errorfun_attr_or_ulps_diff(max_abs_diff=%s)", err_maxdiff_str))
          }
        }
      }
    }
  }

  note_str <- if (length(notes) > 0) paste(notes, collapse = "; ") else "OK"

  prov_rows[[i]] <- paste(
    c(
      run_name, sample_name, nraw_str, nasv_str, sum_abund_str,
      err_path, err_exists_str, err_ident_str, err_alleq_str,
      err_maxdiff_str, task_ref_dir, status, note_str
    ),
    collapse = "\t"
  )

  prep_rows[[i]] <- paste(
    c(
      row$run[[1]], row$sample[[1]], row$task_dir[[1]], row$fastq[[1]],
      row$errorfun[[1]], row$ref_rds[[1]], row$omega_c[[1]],
      row$band_size[[1]], row$hp_gap[[1]],
      task_ref_dir, nraw_str, nasv_str, sum_abund_str, status
    ),
    collapse = "\t"
  )
}

writeLines(c(paste(prov_header, collapse = "\t"), unlist(prov_rows)), prov_path)
writeLines(c(paste(prep_header, collapse = "\t"), unlist(prep_rows)), prep_path)

cat(sprintf(
  "prepare_reference summary: tasks=%d ok=%d errors=%d errorfun_mismatch=%d errorfun_missing=%d provenance=%s\n",
  nrow(tasks), n_ok, n_err, n_err_mismatch, n_err_missing, prov_path
), file = stderr())

if (n_err > 0) {
  quit(save = "no", status = 1)
}
