#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(dada2)
})

out_dir <- "tests/baseline/unit"
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

# ---------------------------------------------------------------------------
# 1. ppois.tsv (~5000 pairs of (reads, E))
# ---------------------------------------------------------------------------
set.seed(42)

reads_small <- 1:20
reads_log <- unique(as.integer(round(exp(seq(log(21), log(1e5), length.out = 40)))))
reads_grid <- sort(unique(c(reads_small, reads_log)))

# Global E grid from 1e-300 up to 1e6, plus 0 and boundary values around TAIL_APPROX_CUTOFF
e_global <- c(0.0, 10^seq(-300, 6, length.out = 72))

pairs_list <- vector("list", length(reads_grid))
for (idx in seq_along(reads_grid)) {
  r <- reads_grid[idx]
  e_near <- c(
    r * c(0.1, 0.5, 0.75, 0.8, 0.9, 0.99, 1.0, 1.01, 1.1, 1.25, 1.5, 2.0, 5.0),
    r - 1.0, r + 1.0
  )
  e_near <- e_near[e_near > 0]
  e_all <- c(e_global, e_near)
  pairs_list[[idx]] <- data.frame(reads = rep(r, length(e_all)), E = e_all)
}
ppois_df <- do.call(rbind, pairs_list)

# Add some pairs using real abundance values from baseline derep_uniques.tsv
sample_dirs <- sort(list.dirs("tests/baseline", full.names = TRUE, recursive = FALSE))
sample_dirs <- sample_dirs[basename(sample_dirs) != "unit"]
real_reads <- integer(0)
for (sd in sample_dirs) {
  u <- read.table(file.path(sd, "derep_uniques.tsv"), header = TRUE, sep = "\t", stringsAsFactors = FALSE)
  real_reads <- c(real_reads, head(u$abundance, 10))
}
real_reads <- unique(real_reads)
real_e <- c(1e-12, 1e-8, 1e-5, 1e-2, 0.5, 1.0, 5.0, 50.0, 500.0)
real_df <- expand.grid(reads = real_reads, E = real_e)
ppois_df <- rbind(ppois_df, real_df)

# Trim or keep ~5000 pairs
if (nrow(ppois_df) > 5200) {
  ppois_df <- ppois_df[seq_len(5200), ]
}

ppois_upper <- ppois(ppois_df$reads - 1L, ppois_df$E, lower.tail = FALSE, log.p = FALSE)
ppois_out <- data.frame(
  reads = as.integer(ppois_df$reads),
  E = sprintf("%.17g", ppois_df$E),
  E_hex = sprintf("%a", ppois_df$E),
  ppois_upper = sprintf("%.17g", ppois_upper),
  ppois_upper_hex = sprintf("%a", ppois_upper),
  stringsAsFactors = FALSE
)
write.table(ppois_out, file.path(out_dir, "ppois.tsv"), sep = "\t", row.names = FALSE, quote = FALSE)
cat(sprintf("Wrote %d rows to %s\n", nrow(ppois_out), file.path(out_dir, "ppois.tsv")))

# ---------------------------------------------------------------------------
# 2. kmer_dist.tsv (~5000 sequence pairs)
# ---------------------------------------------------------------------------
# Optional deterministic subset. When KMER_SUBSET_ROWS is set (integer), that
# many rows are selected. Selection is RNG-free (the upstream set.seed(42) only
# feeds the full-sweep fill), spans all samples, and includes unequal-length
# pairs. Default (env var unset) is unchanged: full uncompressed kmer_dist.tsv.
# ---------------------------------------------------------------------------
kmer_subset_rows <- suppressWarnings(as.integer(Sys.getenv("KMER_SUBSET_ROWS", "")))
use_kmer_subset <- !is.na(kmer_subset_rows)

select_pair_indices <- function(samples, len1, len2, k) {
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
    neq <- which(l1 != l2)
    if (length(neq) > 0L) required <- c(required, idx[neq[1L]])
    eq <- which(l1 == l2)
    if (length(eq) > 0L) required <- c(required, idx[eq[1L]])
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

seqs_by_sample <- list()
s1_vec <- character(0)
s2_vec <- character(0)
pair_sample <- character(0)

for (sd in sample_dirs) {
  u <- read.table(file.path(sd, "derep_uniques.tsv"), header = TRUE, sep = "\t", stringsAsFactors = FALSE)
  seqs <- u$sequence
  seqs_by_sample[[basename(sd)]] <- seqs
  if (length(seqs) >= 1L) {
    # All-vs-first-unique within each sample
    s1_vec <- c(s1_vec, seqs)
    s2_vec <- c(s2_vec, rep(seqs[1L], length(seqs)))
    pair_sample <- c(pair_sample, rep(basename(sd), length(seqs)))
  }
}

all_seqs <- unlist(seqs_by_sample, use.names = FALSE)
all_samples <- rep(names(seqs_by_sample), lengths(seqs_by_sample))
n_within <- length(s1_vec)
n_target <- 5000L
if (n_within < n_target) {
  n_rand <- n_target - n_within
  idx1 <- sample.int(length(all_seqs), n_rand, replace = TRUE)
  idx2 <- sample.int(length(all_seqs), n_rand, replace = TRUE)
  s1_vec <- c(s1_vec, all_seqs[idx1])
  s2_vec <- c(s2_vec, all_seqs[idx2])
  pair_sample <- c(pair_sample, all_samples[idx1])
}

if (use_kmer_subset) {
  sel <- select_pair_indices(pair_sample, nchar(s1_vec), nchar(s2_vec), kmer_subset_rows)
  s1_vec <- s1_vec[sel]
  s2_vec <- s2_vec[sel]
  pair_sample <- pair_sample[sel]
  cat(sprintf(
    "Subset mode (KMER_SUBSET_ROWS=%d): selected %d rows across %d samples.\n",
    kmer_subset_rows, length(sel), length(unique(pair_sample))
  ))
}

kmer_res <- dada2:::kmer_dist(s1_vec, s2_vec, 5L)
kord_0   <- dada2:::kord_dist(s1_vec, s2_vec, 5L, SSE = 0L)
kord_1   <- dada2:::kord_dist(s1_vec, s2_vec, 5L, SSE = 1L)
kord_2   <- dada2:::kord_dist(s1_vec, s2_vec, 5L, SSE = 2L)

kmer_out <- data.frame(
  seq1 = s1_vec,
  seq2 = s2_vec,
  len1 = nchar(s1_vec),
  len2 = nchar(s2_vec),
  kmer_dist = sprintf("%.17g", kmer_res),
  kmer_dist_hex = sprintf("%a", kmer_res),
  kord_sse0 = sprintf("%.17g", kord_0),
  kord_sse0_hex = sprintf("%a", kord_0),
  kord_sse1 = sprintf("%.17g", kord_1),
  kord_sse1_hex = sprintf("%a", kord_1),
  kord_sse2 = sprintf("%.17g", kord_2),
  kord_sse2_hex = sprintf("%a", kord_2),
  stringsAsFactors = FALSE
)
if (use_kmer_subset) {
  out_path <- file.path(out_dir, "kmer_dist_subset.tsv.gz")
  con <- gzfile(out_path, "w")
  write.table(kmer_out, con, sep = "\t", row.names = FALSE, quote = FALSE)
  close(con)
} else {
  out_path <- file.path(out_dir, "kmer_dist.tsv")
  write.table(kmer_out, out_path, sep = "\t", row.names = FALSE, quote = FALSE)
}
cat(sprintf("Wrote %d rows to %s\n", nrow(kmer_out), out_path))
