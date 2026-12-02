# dada_gpu.R
#
# Shared implementation for the dada2-gpu R integration. This file holds:
#   * internal helpers that locate the binary, resolve the backend and thread
#     count, normalize DADA options, parse the CLI's TSV outputs, and write
#     RDS/TSV files atomically; and
#   * the user-facing `dada_gpu()` function: an in-memory analogue of
#     `dada2::dada()` that drives the dada2-gpu Rust CLI and reassembles the
#     same S4 "dada" object dada() would have produced.
#
# This is the single authoritative copy of the logic. It is loaded two ways:
#   * as a regular object of the installable `dada2gpu` package (this file is
#     parsed at install time, so it must NOT call source()/library() at
#     runtime; the sibling `dada_export_lib.R` is collated into the same
#     namespace and the dependencies are declared in DESCRIPTION); and
#   * by the thin loader `scripts/r/dada_gpu.R`, which source()s this file
#     together with `dada_export_lib.R` so the CLI shim and baseline-fixture
#     generators keep working from a repo checkout / PATH symlink.
#
# Locating this file: `.script_dir()` resolves the directory of the file being
# source()d (innermost source frame) and otherwise falls back to Rscript's
# `--file=`. That is only used to locate a repo-checkout `target/release`
# binary; an installed package finds the binary via DADA2_GPU_BIN or PATH.

# ---------------------------------------------------------------------------
# Locate this file (robust to Rscript/--file= and to source()).
# ---------------------------------------------------------------------------

.script_dir <- function() {
  # When this file is source()d, source() records the file it is reading in a
  # frame; prefer the innermost such record so a sourced dada_gpu.R resolves its
  # own directory rather than the outer script's.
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

# Captured at source time so later calls still resolve relative to this file.
# In an installed package this is evaluated once at build time and is only used
# to guess at a repo-checkout binary; DADA2_GPU_BIN / PATH take precedence.
.dada_gpu_dir <- .script_dir()

.repo_root <- function() {
  normalizePath(file.path(.dada_gpu_dir, "..", ".."), mustWork = FALSE)
}

# ---------------------------------------------------------------------------
# Environment / discovery helpers
# ---------------------------------------------------------------------------

.env_int <- function(name) {
  v <- Sys.getenv(name, unset = "")
  if (!nzchar(v)) return(NA_integer_)
  n <- suppressWarnings(as.integer(v))
  if (is.na(n)) NA_integer_ else n
}

# True when the CLI advertises cuda in its backend enum.
.cli_supports_cuda <- function(bin) {
  out <- suppressWarnings(system2(bin, c("dada", "--help"),
                                  stdout = TRUE, stderr = TRUE))
  grepl("\\[possible values:[^]]*cuda", paste(out, collapse = "\n"))
}

# The CPU fallback is opt-in: only DADA2_GPU_ALLOW_CPU_FALLBACK=1/true/TRUE
# permits silently rerunning a failed GPU request on the CPU backend.
.allow_cpu_fallback <- function() {
  v <- Sys.getenv("DADA2_GPU_ALLOW_CPU_FALLBACK", unset = "")
  tolower(v) %in% c("1", "true")
}

# Abort when cuda was requested but is unavailable/unusable and the operator
# has not opted into the CPU fallback. `reason` names what was detected.
.abort_cuda_unavailable <- function(reason) {
  stop("DADA2_GPU_BACKEND=cuda was requested but no usable GPU is available: ",
       reason, "\n",
       "Refusing to silently rerun on the CPU backend (that would turn a ",
       "GPU run into an unmeasured CPU run). Set ",
       "DADA2_GPU_ALLOW_CPU_FALLBACK=1 to permit falling back to backend ",
       "\"cpu\"; leaving it unset aborts. Use DADA2_GPU_BACKEND=cpu to request ",
       "the CPU backend explicitly and unconditionally.")
}

# Resolve the CLI binary path, or fail with an actionable message naming
# DADA2_GPU_BIN and the build command. Resolution order:
#   1. $DADA2_GPU_BIN
#   2. <repo>/target/release/dada2-gpu (repo checkout, used by the scripts)
#   3. dada2-gpu found on PATH (installed package / container)
.resolve_bin <- function() {
  bin <- Sys.getenv("DADA2_GPU_BIN", unset = "")
  if (!nzchar(bin)) {
    repo_bin <- file.path(.repo_root(), "target", "release", "dada2-gpu")
    if (file.exists(repo_bin)) {
      bin <- repo_bin
    } else {
      on_path <- Sys.which("dada2-gpu")
      if (nzchar(on_path)) bin <- unname(on_path)
    }
  }
  if (!nzchar(bin) || !file.exists(bin)) {
    detail <- if (nzchar(bin)) {
      paste0("(looked at '", bin, "')")
    } else {
      "(DADA2_GPU_BIN is unset and no dada2-gpu was found on PATH)"
    }
    stop("dada2-gpu binary not found ", detail, ". Set DADA2_GPU_BIN to the ",
         "binary's path, or build it from the repository root with ",
         "`cargo build --release` (this produces target/release/dada2-gpu).")
  }
  bin
}

# Resolve the effective backend and apply the fail-fast GPU policy. `backend`
# NULL means "take DADA2_GPU_BACKEND (default cuda)".
.resolve_backend <- function(backend, bin) {
  from_env <- is.null(backend)
  if (from_env) backend <- Sys.getenv("DADA2_GPU_BACKEND", unset = "cuda")
  if (!is.character(backend) || length(backend) != 1L || is.na(backend)) {
    stop("invalid backend (expected cuda, cpu or emu)")
  }
  if (!backend %in% c("cuda", "cpu", "emu")) {
    if (from_env) {
      stop("invalid DADA2_GPU_BACKEND '", backend,
           "' (expected cuda, cpu or emu)")
    }
    stop("invalid backend '", backend, "' (expected cuda, cpu or emu)")
  }
  if (identical(backend, "cuda") && !.cli_supports_cuda(bin)) {
    if (.allow_cpu_fallback()) {
      message("WARNING: DADA2_GPU_BACKEND=cuda requested but dada2-gpu was not ",
              "built with cuda support; DADA2_GPU_ALLOW_CPU_FALLBACK is set, ",
              "so falling back to backend = \"cpu\" (results are CPU-computed)")
      backend <- "cpu"
    } else {
      .abort_cuda_unavailable("dada2-gpu was not built with cuda support")
    }
  }
  backend
}

# dada2::dada()'s multithread convention: FALSE -> 1 thread, TRUE -> all
# detected cores, a positive integer -> that many threads.
.resolve_threads <- function(multithread) {
  if (is.logical(multithread)) {
    if (length(multithread) != 1L || is.na(multithread)) {
      stop("multithread must be FALSE, TRUE, or a positive integer")
    }
    n <- if (isTRUE(multithread)) {
      tryCatch(parallel::detectCores(), error = function(e) NA_integer_)
    } else 1L
  } else if (is.numeric(multithread)) {
    if (length(multithread) != 1L || is.na(multithread)) {
      stop("multithread must be FALSE, TRUE, or a positive integer")
    }
    n <- as.integer(multithread)
  } else {
    stop("multithread must be FALSE, TRUE, or a positive integer")
  }
  if (is.na(n) || n < 1L) n <- 1L
  n
}

# The CLI shim keeps its historical thread behaviour: NXF_TASK_CPUS, else
# SLURM_CPUS_PER_TASK, else all detected cores.
.resolve_threads_env <- function() {
  threads <- .env_int("NXF_TASK_CPUS")
  if (is.na(threads)) threads <- .env_int("SLURM_CPUS_PER_TASK")
  if (is.na(threads)) {
    threads <- tryCatch(parallel::detectCores(), error = function(e) NA_integer_)
  }
  if (is.na(threads) || threads < 1L) threads <- 1L
  threads
}

# Reproduce exactly the normalization dada() applies before storing opts.
.normalize_opts <- function(opts) {
  if (is.null(opts$HOMOPOLYMER_GAP_PENALTY)) {
    opts$HOMOPOLYMER_GAP_PENALTY <- opts$GAP_PENALTY
  }
  if (opts$HOMOPOLYMER_GAP_PENALTY > 0) {
    opts$HOMOPOLYMER_GAP_PENALTY <- -opts$HOMOPOLYMER_GAP_PENALTY
  }
  if (opts$HOMOPOLYMER_GAP_PENALTY != opts$GAP_PENALTY) {
    opts$VECTORIZED_ALIGNMENT <- FALSE
  }
  if (opts$BAND_SIZE == 0) {
    opts$VECTORIZED_ALIGNMENT <- FALSE
  }
  opts
}

# Apply `...` overrides on top of getDadaOpt() and normalize exactly as dada().
# Unknown option names are a hard error (dada() only warns).
.apply_dada_opts <- function(overrides) {
  opts <- getDadaOpt()
  if (length(overrides) > 0L) {
    nms <- names(overrides)
    if (is.null(nms) || any(!nzchar(nms))) {
      stop("all dada option overrides passed via `...` must be named")
    }
    unknown <- setdiff(nms, names(opts))
    if (length(unknown) > 0L) {
      stop("unknown dada option(s): ", paste(unknown, collapse = ", "),
           ". Valid options are: ", paste(names(opts), collapse = ", "))
    }
    for (nm in nms) opts[[nm]] <- overrides[[nm]]
  }
  .normalize_opts(opts)
}

# Coerce a dada2 error matrix (16 x N) or a learnErrors()-style list to the
# plain matrix the CLI consumes.
.coerce_err_matrix <- function(err) {
  if (is.null(err)) {
    stop("`err` must be a dada2 error matrix (16 x N) or a ",
         "learnErrors()-style list")
  }
  err_in <- if (is.matrix(err)) as.matrix(err) else getErrors(err, enforce = TRUE)
  storage.mode(err_in) <- "double"
  if (is.null(rownames(err_in)) || is.null(colnames(err_in))) {
    stop("error model is missing row/column names (expected 16 transitions x ",
         "quality columns)")
  }
  err_in
}

# The error estimation function used to build err_out, from DADA2_GPU_ERRFUN
# (default loessErrfun).
.err_fun <- function() {
  errfun_name <- Sys.getenv("DADA2_GPU_ERRFUN", unset = "")
  if (nzchar(errfun_name)) get(errfun_name, mode = "function") else loessErrfun
}

# dada2's accumulateTrans (internal, not exported) turns the transition counts
# into the input loessErrfun expects.
.accumulate_trans <- getFromNamespace("accumulateTrans", "dada2")

# ---------------------------------------------------------------------------
# Output parsing
# ---------------------------------------------------------------------------

.read_tsv_chr <- function(path) {
  read.delim(path, check.names = FALSE, stringsAsFactors = FALSE,
             colClasses = "character", na.strings = "NA")
}

.read_clustering <- function(path) {
  cl <- .read_tsv_chr(path)
  if (nrow(cl) == 0L) {
    empty <- data.frame(sequence = character(0), abundance = integer(0),
                        n0 = integer(0), n1 = integer(0), nunq = integer(0),
                        pval = double(0), birth_from = integer(0),
                        birth_pval = double(0), birth_fold = double(0),
                        birth_ham = integer(0), birth_qave = double(0),
                        stringsAsFactors = FALSE)
    return(empty)
  }
  out <- data.frame(
    sequence   = cl$sequence,
    abundance  = as.integer(cl$abundance),
    n0         = as.integer(cl$n0),
    n1         = as.integer(cl$n1),
    nunq       = as.integer(cl$nunq),
    pval       = as.numeric(cl$pval),
    birth_from = as.integer(cl$birth_from),
    birth_pval = as.numeric(cl$birth_pval),
    birth_fold = as.numeric(cl$birth_fold),
    birth_ham  = as.integer(cl$birth_ham),
    birth_qave = as.numeric(cl$birth_qave),
    stringsAsFactors = FALSE
  )
  out
}

.read_birth_subs <- function(path) {
  bs <- .read_tsv_chr(path)
  data.frame(
    pos   = as.integer(bs$pos),
    ref   = as.character(bs$ref),
    sub   = as.character(bs$sub),
    qual  = as.numeric(bs$qual),
    clust = as.integer(bs$clust),
    stringsAsFactors = FALSE
  )
}

.read_trans <- function(path) {
  tr <- .read_tsv_chr(path)
  rn <- as.character(tr[[1L]])
  mat <- as.matrix(tr[, -1L, drop = FALSE])
  storage.mode(mat) <- "integer"
  rownames(mat) <- rn
  mat
}

.read_quality <- function(path) {
  cq <- .read_tsv_chr(path)
  if (ncol(cq) <= 1L) {
    return(matrix(numeric(0), nrow = nrow(cq), ncol = 0L))
  }
  q <- as.matrix(cq[, -1L, drop = FALSE])
  storage.mode(q) <- "double"
  dimnames(q) <- NULL
  q
}

.read_map <- function(path) {
  df <- .read_tsv_chr(path)
  as.integer(df$cluster_index)
}

.read_pval <- function(path) {
  df <- .read_tsv_chr(path)
  as.numeric(df$pval)
}

# ---------------------------------------------------------------------------
# Atomic writes
# ---------------------------------------------------------------------------

.save_rds_atomic <- function(obj, path) {
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  tmp <- tempfile(tmpdir = dirname(path), fileext = ".rds.tmp")
  on.exit(unlink(tmp), add = TRUE)
  saveRDS(obj, tmp)
  if (!file.rename(tmp, path)) {
    stop("failed to move temporary RDS into place: ", tmp, " -> ", path)
  }
  invisible(path)
}

.write_stats_atomic <- function(sample, denoised_reads, path) {
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  tmp <- tempfile(tmpdir = dirname(path), fileext = ".tsv.tmp")
  on.exit(unlink(tmp), add = TRUE)
  df <- data.frame(sample = sample, denoised_reads = as.integer(denoised_reads),
                   stringsAsFactors = FALSE)
  write.table(df, tmp, sep = "\t", row.names = FALSE, quote = FALSE)
  if (!file.rename(tmp, path)) {
    stop("failed to move temporary stats file into place: ", tmp, " -> ", path)
  }
  invisible(path)
}

# ---------------------------------------------------------------------------
# CLI driver
# ---------------------------------------------------------------------------

# Raise a CLI failure, adding an actionable hint for the common non-ACGT case
# while keeping the original "dada2-gpu exited with status ..." prefix.
.stop_cli_failed <- function(status, cli_msg) {
  hint <- ""
  if (grepl("Unexpected nucleotide|non-ACGT", cli_msg, ignore.case = TRUE)) {
    hint <- paste0("\nThe input FASTQ contains a non-ACGT base. dada2 only ",
                   "supports sequences made up of A/C/G/T; remove or filter ",
                   "reads containing N or other ambiguous codes before ",
                   "denoising.")
  }
  stop("dada2-gpu exited with status ", status, ":\n", cli_msg, hint)
}

# Drive the CLI for one FASTQ and return an S4 "dada" object. The only side
# effects are temp files, removed on exit.
.run_dada_gpu_one <- function(fastq, err_in, opts, err_fun, bin, backend,
                              threads, verbose) {
  workdir <- tempfile("denoise_gpu_")
  dir.create(workdir, recursive = TRUE, showWarnings = FALSE)
  on.exit(unlink(workdir, recursive = TRUE), add = TRUE)
  out_dir   <- file.path(workdir, "out")
  dir.create(out_dir, showWarnings = FALSE)
  err_tsv   <- file.path(workdir, "err.tsv")
  opts_json <- file.path(workdir, "opts.json")

  write_err_tsv(err_in, err_tsv)
  write_opts_json(opts, opts_json)

  if (verbose) {
    message("dada_gpu: denoising ", fastq, " (backend=", backend,
            ", threads=", threads, ")")
  }

  run_cli <- function(bk) {
    suppressWarnings(system2(bin, c("dada",
                                    "--fastq", fastq,
                                    "--err", err_tsv,
                                    "--opts", opts_json,
                                    "--out", out_dir,
                                    "--backend", bk,
                                    "--threads", as.character(threads)),
                            stdout = TRUE, stderr = TRUE))
  }
  res <- run_cli(backend)
  status <- attr(res, "status")
  if (!is.null(status) && status != 0L && identical(backend, "cuda")) {
    cli_msg <- paste(res, collapse = "\n")
    if (.allow_cpu_fallback()) {
      message("WARNING: cuda backend failed (exit ", status, "); no usable GPU? ",
              "DADA2_GPU_ALLOW_CPU_FALLBACK is set, so falling back to ",
              "backend = \"cpu\" (results are CPU-computed, not GPU-measured)")
      message(cli_msg)
      backend <- "cpu"
      res <- run_cli(backend)
      status <- attr(res, "status")
    } else {
      # Print the backend diagnostics before stopping: R truncates stop()
      # messages at getOption("warning.length") (1000 chars by default), which
      # would otherwise drop the opt-in hint that follows in the abort message.
      message("cuda backend diagnostics:\n", cli_msg)
      .abort_cuda_unavailable(paste0("the cuda backend failed (exit ", status,
                                     "); see the diagnostics above"))
    }
  }
  if (!is.null(status) && status != 0L) {
    .stop_cli_failed(status, paste(res, collapse = "\n"))
  }

  # --- parse outputs ------------------------------------------------------
  clustering <- .read_clustering(file.path(out_dir, "clustering.tsv"))
  birth_subs <- .read_birth_subs(file.path(out_dir, "birth_subs.tsv"))
  trans      <- .read_trans(file.path(out_dir, "trans.tsv"))
  quality    <- .read_quality(file.path(out_dir, "clusterquals.tsv"))
  dmap       <- .read_map(file.path(out_dir, "map.tsv"))
  pval       <- .read_pval(file.path(out_dir, "pval.tsv"))

  sequence <- as.character(clustering$sequence)
  # denoised == getUniques(clustering)
  denoised <- stats::setNames(as.integer(clustering$abundance), sequence)
  storage.mode(trans) <- "integer"
  if (!identical(rownames(trans), rownames(err_in))) {
    rownames(trans) <- rownames(err_in)
  }

  # Mirror dada()'s error-tolerant err_out: if the error estimation function
  # fails (usually very few reads / too few nonzero quality columns), dada()
  # stores err_out = NULL rather than aborting. Do the same here.
  err_out <- tryCatch(
    suppressWarnings(err_fun(.accumulate_trans(list(trans)))),
    error = function(cond) {
      message("Error rates could not be estimated (this is usually because of very few reads).")
      NULL
    })
  if (!is.null(err_out)) {
    if (identical(dim(err_out), dim(err_in))) {
      dimnames(err_out) <- dimnames(err_in)
    } else if (!identical(dimnames(err_out), dimnames(err_in))) {
      dimnames(err_out) <- dimnames(trans)
    }
  }

  dada_list <- list(
    denoised   = denoised,
    clustering = clustering,
    sequence   = sequence,
    quality    = quality,
    birth_subs = birth_subs,
    trans      = trans,
    map        = dmap,
    err_in     = err_in,
    err_out    = err_out,
    opts       = opts,
    pval       = pval
  )
  as(dada_list, "dada")
}

# ---------------------------------------------------------------------------
# User-facing API
# ---------------------------------------------------------------------------

#' Denoise FASTQ files with the dada2-gpu backend
#'
#' `dada_gpu()` is an in-memory analogue of [dada2::dada()] that drives the
#' dada2-gpu Rust CLI and returns the same S4 `"dada"` object(s) `dada()` would
#' have produced. Unlike the command-line shim (`scripts/r/denoise_gpu.R`) it
#' writes no `.dada.rds`; the only side effects are temporary files that are
#' removed before it returns.
#'
#' @param fastq A single FASTQ path (plain or `.gz`), or a character vector of
#'   paths. A single path returns one `"dada"` object; a vector returns a
#'   named list of `"dada"` objects. Naming follows [dada2::dada()] exactly:
#'   names come from `names(fastq)` when supplied, otherwise from
#'   `basename(fastq)`. When the input is unnamed and two or more basenames
#'   collide, the list is still returned with those duplicate names (as dada2
#'   does) but a warning is emitted, because the shared name makes downstream
#'   sample names (e.g. in [dada2::makeSequenceTable()]) meaningless; the
#'   recommended fix is to name the vector explicitly, e.g.
#'   `names(fastq) <- sample.names`. Note one known divergence from
#'   [dada2::dada()]: dada2 accepts a single DIRECTORY path and expands it via
#'   `parseFastqDirectory()`, whereas `dada_gpu()` rejects directory paths with
#'   a clear error and requires explicit file paths.
#' @param err The error model: a `learnErrors()`-style list or a plain 16 x N
#'   error matrix (as returned by `getErrors()`).
#' @param multithread `FALSE` (1 thread), `TRUE` (all detected cores), or a
#'   positive integer thread count. Maps to the CLI's `--threads`.
#' @param backend `NULL` to take `DADA2_GPU_BACKEND` (default `"cuda"`), or one
#'   of `"cpu"`, `"cuda"`, `"emu"`. When `"cuda"` is requested and unavailable,
#'   the run aborts unless `DADA2_GPU_ALLOW_CPU_FALLBACK` is set.
#' @param verbose Logical; emit per-file progress messages.
#' @param ... DADA option overrides by name, e.g. `OMEGA_C = 1e-40`,
#'   `BAND_SIZE = 16`, `HOMOPOLYMER_GAP_PENALTY = 1`, exactly as
#'   [dada2::dada()] accepts them. Names are validated against
#'   `names(dada2::getDadaOpt())`; unknown names are an error.
#'
#' @return An S4 `"dada"` object (single `fastq`), or a named list of them
#'   (`fastq` of length > 1).
#'
#' @examples
#' \dontrun{
#' err <- readRDS("error_model.rds")
#' # one sample -> one dada object
#' d <- dada_gpu("sample.fastq.gz", err = err, multithread = 2, backend = "cpu")
#' # several samples -> named list, names from the file basenames
#' dl <- dada_gpu(c("a.fastq.gz", "b.fastq.gz"), err = err,
#'                OMEGA_C = 1e-40, BAND_SIZE = 16)
#' }
dada_gpu <- function(fastq, err, multithread = FALSE, backend = NULL,
                     verbose = FALSE, ...) {
  if (!is.character(fastq) || length(fastq) < 1L) {
    stop("`fastq` must be a character vector of one or more FASTQ file paths")
  }
  if (anyNA(fastq) || any(!nzchar(fastq))) {
    stop("`fastq` contains missing or empty path(s)")
  }
  missing_files <- fastq[!file.exists(fastq)]
  if (length(missing_files) > 0L) {
    stop("FASTQ file(s) not found: ", paste(missing_files, collapse = ", "))
  }
  dirs <- fastq[dir.exists(fastq)]
  if (length(dirs) > 0L) {
    stop("`fastq` must be FASTQ file paths, not directories: ",
         paste(dirs, collapse = ", "))
  }

  # Discovery/validation order mirrors the CLI shim: binary, backend, threads,
  # then options and the error model.
  bin      <- .resolve_bin()
  backend  <- .resolve_backend(backend, bin)
  threads  <- .resolve_threads(multithread)
  opts     <- .apply_dada_opts(list(...))
  err_in   <- .coerce_err_matrix(err)
  err_fun  <- .err_fun()

  single <- length(fastq) == 1L

  # Naming matches dada2::dada() exactly (dada.R: `names(derep)` when supplied,
  # otherwise `basename(derep)`); the returned names and contents are identical
  # to what dada() would give. Warn when unnamed basenames collide, because the
  # resulting list then has duplicate names and downstream sample names (e.g. in
  # makeSequenceTable()) become meaningless. This is advisory only.
  if (is.null(names(fastq))) {
    names(fastq) <- basename(fastq)
    dup <- unique(names(fastq)[duplicated(names(fastq))])
    if (length(dup) > 0L) {
      warning("`fastq` is unnamed and its basenames are not unique (",
              paste(dup, collapse = ", "), "): the returned list will have ",
              "duplicate names, which produces meaningless sample names ",
              "downstream (e.g. in makeSequenceTable()). Give the samples ",
              "distinct names to fix this, e.g. ",
              "names(fastq) <- sample.names (as in the DADA2 tutorial).",
              call. = FALSE)
    }
  }

  out <- vector("list", length(fastq))
  for (i in seq_along(fastq)) {
    out[[i]] <- .run_dada_gpu_one(fastq[[i]], err_in, opts, err_fun, bin,
                                  backend, threads, verbose)
  }
  names(out) <- names(fastq)
  if (single) out[[1L]] else out
}
