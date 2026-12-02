#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(dada2)
})

out_dir <- "tests/baseline/unit"
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

sample_dirs <- sort(list.dirs("tests/baseline", full.names = TRUE, recursive = FALSE))
sample_dirs <- sample_dirs[basename(sample_dirs) != "unit"]

pair_sample <- character(0)
pair_s1 <- character(0)
pair_s2 <- character(0)

for (sd in sample_dirs) {
  sname <- basename(sd)
  u <- read.table(file.path(sd, "derep_uniques.tsv"), header = TRUE, sep = "\t", stringsAsFactors = FALSE)
  seqs <- u$sequence
  top_idx <- seq_len(min(3L, length(seqs)))
  for (ti in top_idx) {
    pair_sample <- c(pair_sample, rep(sname, length(seqs)))
    pair_s1 <- c(pair_s1, seqs[ti] |> rep(length(seqs)))
    pair_s2 <- c(pair_s2, seqs)
  }
}

# ---------------------------------------------------------------------------
# Optional deterministic subset. When ALIGN_SUBSET_PAIRS is set (integer), that
# many pairs are selected PER PARAMETER SET. Selection is RNG-free and spans all
# samples, includes equal- and unequal-length pairs, and includes the long 18S
# alignments (the riskiest ones). Default (env var unset) is unchanged: full
# uncompressed align.tsv.
# ---------------------------------------------------------------------------
align_subset_pairs <- suppressWarnings(as.integer(Sys.getenv("ALIGN_SUBSET_PAIRS", "")))
use_subset <- !is.na(align_subset_pairs)

select_pair_indices <- function(samples, len1, len2, k, long_bp = 1500L) {
  sample_names <- unique(samples)
  ns <- length(sample_names)
  base <- k %/% ns
  alloc <- rep(base, ns)
  if ((rem <- k %% ns) > 0L) {
    alloc[seq_len(rem)] <- alloc[seq_len(rem)] + 1L
  }
  chosen <- integer(0)
  for (i in seq_along(sample_names)) {
    ks <- alloc[i]
    if (ks <= 0L) next
    idx <- which(samples == sample_names[i])
    if (length(idx) <= ks) {
      chosen <- c(chosen, idx)
      next
    }
    l1 <- len1[idx]
    l2 <- len2[idx]
    required <- integer(0)
    long <- which(l1 > long_bp | l2 > long_bp)
    if (length(long) > 0L) {
      required <- c(required, idx[long[which.max(l1[long] + l2[long])]])
    }
    eq <- which(l1 == l2)
    if (length(eq) > 0L) required <- c(required, idx[eq[1L]])
    neq <- which(l1 != l2)
    if (length(neq) > 0L) required <- c(required, idx[neq[1L]])
    sel <- unique(required)
    if (length(sel) > ks) sel <- sel[seq_len(ks)]
    if (length(sel) < ks) {
      cand <- setdiff(idx, sel)
      if (length(cand) > 0L) {
        need <- ks - length(sel)
        pos <- unique(round(seq(1, length(cand), length.out = min(need, length(cand)))))
        sel <- unique(c(sel, cand[pos]))
        if (length(sel) > ks) sel <- sel[seq_len(ks)]
      }
    }
    chosen <- c(chosen, sel)
  }
  sort(unique(chosen))
}

if (use_subset) {
  sel <- select_pair_indices(pair_sample, nchar(pair_s1), nchar(pair_s2), align_subset_pairs)
  pair_sample <- pair_sample[sel]
  pair_s1 <- pair_s1[sel]
  pair_s2 <- pair_s2[sel]
  cat(sprintf(
    "Subset mode (ALIGN_SUBSET_PAIRS=%d): selected %d pairs per parameter set across %d samples.\n",
    align_subset_pairs, length(sel), length(unique(pair_sample))
  ))
}

n_pairs <- length(pair_s1)
n_18s <- sum(grepl("^18S_", pair_sample))
cat(sprintf(
  "Prepared %d pairs (%d long 18S pairs) across %d samples.\n",
  n_pairs, n_18s, length(sample_dirs)
))

run_nwalign <- function(param_name, match, mismatch, gap_p, homo_gap_p, band, endsfree) {
  t0 <- proc.time()[["elapsed"]]
  al0 <- character(n_pairs)
  al1 <- character(n_pairs)
  for (k in seq_len(n_pairs)) {
    res <- dada2:::C_nwalign(pair_s1[k], pair_s2[k], match, mismatch, gap_p, homo_gap_p, band, endsfree)
    al0[k] <- res[1L]
    al1[k] <- res[2L]
  }
  dt <- proc.time()[["elapsed"]] - t0
  cat(sprintf("  %s: %.2f s\n", param_name, dt))
  data.frame(
    param_set = param_name,
    method = "C_nwalign",
    sample = pair_sample,
    match = match,
    mismatch = mismatch,
    gap_p = gap_p,
    homo_gap_p = homo_gap_p,
    band = band,
    endsfree = endsfree,
    s1 = pair_s1,
    s2 = pair_s2,
    al0 = al0,
    al1 = al1,
    stringsAsFactors = FALSE
  )
}

run_nwvec <- function(param_name, match, mismatch, gap_p, band, endsfree) {
  t0 <- proc.time()[["elapsed"]]
  res <- dada2:::C_nwvec(pair_s1, pair_s2, match, mismatch, gap_p, band, endsfree)
  al0 <- res[seq(1L, 2L * n_pairs, by = 2L)]
  al1 <- res[seq(2L, 2L * n_pairs, by = 2L)]
  dt <- proc.time()[["elapsed"]] - t0
  cat(sprintf("  %s: %.2f s\n", param_name, dt))
  data.frame(
    param_set = param_name,
    method = "C_nwvec",
    sample = pair_sample,
    match = match,
    mismatch = mismatch,
    gap_p = gap_p,
    homo_gap_p = gap_p,
    band = band,
    endsfree = endsfree,
    s1 = pair_s1,
    s2 = pair_s2,
    al0 = al0,
    al1 = al1,
    stringsAsFactors = FALSE
  )
}

df_list <- list(
  run_nwalign("ref_homo_b16", 5L, -4L, -8L, -1L, 16L, TRUE),
  run_nwalign("endsfree_b16", 5L, -4L, -8L, -8L, 16L, TRUE),
  run_nwalign("homo_b0", 5L, -4L, -8L, -1L, 0L, TRUE),
  run_nwalign("homo_b32", 5L, -4L, -8L, -1L, 32L, TRUE),
  run_nwvec("nwvec_b16", 5L, -4L, -8L, 16L, TRUE),
  run_nwvec("nwvec_b32", 5L, -4L, -8L, 32L, TRUE)
)

out_df <- do.call(rbind, df_list)
if (use_subset) {
  out_path <- file.path(out_dir, "align_subset.tsv.gz")
  con <- gzfile(out_path, "w")
  write.table(out_df, con, sep = "\t", row.names = FALSE, quote = FALSE)
  close(con)
} else {
  out_path <- file.path(out_dir, "align.tsv")
  write.table(out_df, out_path, sep = "\t", row.names = FALSE, quote = FALSE)
}
cat(sprintf("Wrote %d rows to %s\n", nrow(out_df), out_path))
