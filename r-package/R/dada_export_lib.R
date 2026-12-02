# Shared R helpers for exporting DADA2 derep and dada objects to TSV/JSON.

fmt_f64 <- function(x) {
  ifelse(is.na(x), "NA", sprintf("%.17g", x))
}

read_err_tsv <- function(path) {
  df <- read.delim(path, check.names = FALSE, stringsAsFactors = FALSE)
  mat <- as.matrix(df[, -1, drop = FALSE])
  storage.mode(mat) <- "double"
  rownames(mat) <- df[[1]]
  mat
}

write_err_tsv <- function(err, path) {
  err_df <- data.frame(transition = rownames(err), stringsAsFactors = FALSE)
  for (j in seq_len(ncol(err))) {
    err_df[[colnames(err)[j]]] <- fmt_f64(err[, j])
  }
  write.table(err_df, path, sep = "\t", row.names = FALSE, quote = FALSE)
}

.json_escape_str <- function(s) {
  s <- gsub("\\", "\\\\", s, fixed = TRUE)
  s <- gsub("\"", "\\\"", s, fixed = TRUE)
  s <- gsub("\n", "\\n", s, fixed = TRUE)
  s <- gsub("\r", "\\r", s, fixed = TRUE)
  s <- gsub("\t", "\\t", s, fixed = TRUE)
  paste0("\"", s, "\"")
}

.to_json_scalar <- function(x) {
  if (is.null(x)) return("null")
  if (is.logical(x)) {
    if (is.na(x)) return("null")
    return(ifelse(x, "true", "false"))
  }
  if (is.numeric(x) || is.integer(x)) {
    if (is.na(x)) return("null")
    if (is.infinite(x)) return(ifelse(x > 0, "\"Inf\"", "\"-Inf\""))
    if (is.integer(x)) return(as.character(x))
    return(sprintf("%.17g", x))
  }
  .json_escape_str(as.character(x))
}

.to_json_fallback <- function(x, indent = 0L) {
  pad <- paste(rep("  ", indent), collapse = "")
  pad_inner <- paste(rep("  ", indent + 1L), collapse = "")
  if (is.null(x)) return("null")
  if (is.list(x)) {
    if (length(x) == 0L) {
      return(if (!is.null(names(x))) "{}" else "[]")
    }
    nms <- names(x)
    if (!is.null(nms)) {
      parts <- vapply(seq_along(x), function(i) {
        paste0(pad_inner, .json_escape_str(nms[i]), ": ", .to_json_fallback(x[[i]], indent + 1L))
      }, character(1))
      return(paste0("{\n", paste(parts, collapse = ",\n"), "\n", pad, "}"))
    } else {
      parts <- vapply(seq_along(x), function(i) {
        paste0(pad_inner, .to_json_fallback(x[[i]], indent + 1L))
      }, character(1))
      return(paste0("[\n", paste(parts, collapse = ",\n"), "\n", pad, "]"))
    }
  }
  if (length(x) == 1L) {
    return(.to_json_scalar(x))
  }
  if (length(x) == 0L) {
    return("[]")
  }
  items <- vapply(seq_along(x), function(i) .to_json_scalar(x[i]), character(1))
  paste0("[\n", pad_inner, paste(items, collapse = paste0(",\n", pad_inner)), "\n", pad, "]")
}

write_opts_json <- function(opts, path, priors = character(0)) {
  opts_out <- opts
  if (length(priors) > 0) {
    opts_out$priors <- unname(as.character(priors))
  }
  if (requireNamespace("jsonlite", quietly = TRUE)) {
    writeLines(jsonlite::toJSON(opts_out, auto_unbox = TRUE, pretty = TRUE), path)
  } else {
    writeLines(.to_json_fallback(opts_out), path)
  }
}

write_derep_tsvs <- function(derep, out_dir) {
  n_unq <- length(derep$uniques)

  # 1. derep_uniques.tsv
  unq_df <- data.frame(
    index     = seq_along(derep$uniques),
    sequence  = names(derep$uniques),
    abundance = as.integer(derep$uniques),
    stringsAsFactors = FALSE
  )
  write.table(unq_df, file.path(out_dir, "derep_uniques.tsv"),
              sep = "\t", row.names = FALSE, quote = FALSE)

  # 2. derep_quals.tsv (per unique, mean quals for 1..nchar(seq) as %.17g)
  q_lines <- character(n_unq + 1L)
  q_lines[1L] <- "index\tquals"
  seqs <- names(derep$uniques)
  for (i in seq_len(n_unq)) {
    slen <- nchar(seqs[i])
    q_vals <- derep$quals[i, seq_len(slen)]
    q_lines[i + 1L] <- paste0(i, "\t", paste(sprintf("%.17g", q_vals), collapse = ","))
  }
  writeLines(q_lines, file.path(out_dir, "derep_quals.tsv"))

  # 3. derep_map.tsv
  map_df <- data.frame(
    read_index   = seq_along(derep$map),
    unique_index = as.integer(derep$map),
    stringsAsFactors = FALSE
  )
  write.table(map_df, file.path(out_dir, "derep_map.tsv"),
              sep = "\t", row.names = FALSE, quote = FALSE)
}

write_dada_tsvs <- function(obj, out_dir) {
  # denoised.tsv
  den_df <- data.frame(
    index     = seq_along(obj$denoised),
    sequence  = as.character(obj$sequence),
    abundance = as.integer(obj$denoised),
    stringsAsFactors = FALSE
  )
  write.table(den_df, file.path(out_dir, "denoised.tsv"),
              sep = "\t", row.names = FALSE, quote = FALSE)

  # clustering.tsv
  cl <- obj$clustering
  cl_out <- data.frame(
    sequence   = as.character(cl$sequence),
    abundance  = as.integer(cl$abundance),
    n0         = fmt_f64(cl$n0),
    n1         = fmt_f64(cl$n1),
    nunq       = as.integer(cl$nunq),
    pval       = fmt_f64(cl$pval),
    birth_from = as.integer(cl$birth_from),
    birth_pval = fmt_f64(cl$birth_pval),
    birth_fold = fmt_f64(cl$birth_fold),
    birth_ham  = as.integer(cl$birth_ham),
    birth_qave = fmt_f64(cl$birth_qave),
    stringsAsFactors = FALSE
  )
  write.table(cl_out, file.path(out_dir, "clustering.tsv"),
              sep = "\t", row.names = FALSE, quote = FALSE)

  # birth_subs.tsv
  bs <- obj$birth_subs
  if (is.null(bs) || nrow(bs) == 0) {
    writeLines("pos\tref\tsub\tqual\tclust", file.path(out_dir, "birth_subs.tsv"))
  } else {
    bs_out <- data.frame(
      pos   = as.integer(bs$pos),
      ref   = as.character(bs$ref),
      sub   = as.character(bs$sub),
      qual  = fmt_f64(bs$qual),
      clust = as.integer(bs$clust),
      stringsAsFactors = FALSE
    )
    write.table(bs_out, file.path(out_dir, "birth_subs.tsv"),
                sep = "\t", row.names = FALSE, quote = FALSE)
  }

  # map.tsv
  dmap_df <- data.frame(
    unique_index  = seq_along(obj$map),
    cluster_index = as.integer(obj$map),
    stringsAsFactors = FALSE
  )
  write.table(dmap_df, file.path(out_dir, "map.tsv"),
              sep = "\t", row.names = FALSE, quote = FALSE)

  # pval.tsv
  pval_df <- data.frame(
    unique_index = seq_along(obj$pval),
    pval         = fmt_f64(obj$pval),
    stringsAsFactors = FALSE
  )
  write.table(pval_df, file.path(out_dir, "pval.tsv"),
              sep = "\t", row.names = FALSE, quote = FALSE)

  # trans.tsv (16 x ncol integer matrix)
  tr <- obj$trans
  tr_df <- data.frame(transition = rownames(tr), stringsAsFactors = FALSE)
  for (j in seq_len(ncol(tr))) {
    tr_df[[colnames(tr)[j]]] <- as.integer(tr[, j])
  }
  write.table(tr_df, file.path(out_dir, "trans.tsv"),
              sep = "\t", row.names = FALSE, quote = FALSE)

  # clusterquals.tsv (nclust x maxlen numeric matrix, NA for positions > seqlen)
  cq <- obj$quality
  if (is.null(cq) || nrow(cq) == 0) {
    writeLines("cluster", file.path(out_dir, "clusterquals.tsv"))
  } else {
    cq_lines <- character(nrow(cq) + 1L)
    cq_lines[1L] <- paste(c("cluster", paste0("pos", seq_len(ncol(cq)))), collapse = "\t")
    for (r in seq_len(nrow(cq))) {
      cq_lines[r + 1L] <- paste(c(r, fmt_f64(cq[r, ])), collapse = "\t")
    }
    writeLines(cq_lines, file.path(out_dir, "clusterquals.tsv"))
  }
}

export_dada_reference <- function(obj, out_dir, err_in = obj$err_in, priors = character(0)) {
  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  write_err_tsv(err_in, file.path(out_dir, "err_in.tsv"))
  if (length(priors) > 0) {
    writeLines(priors, file.path(out_dir, "priors.txt"))
  }
  write_opts_json(obj$opts, file.path(out_dir, "opts.json"), priors = priors)
  write_dada_tsvs(obj, out_dir)
}
