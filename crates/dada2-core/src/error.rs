//! Diagnostic and summary matrix/dataframe builders,
//! ported from `upstream/dada2-1.40.0/src/error.cpp`.

use std::collections::HashMap;

use anyhow::Result;

use crate::containers::B;
use crate::kmers::int2nt;
use crate::pval::calc_pa;
use crate::subs::{Sub, GAP_GLYPH};

/// One row of the `clustering` data.frame (`b_make_clustering_df` in `error.cpp:9-127`).
#[derive(Debug, Clone, PartialEq)]
pub struct ClusteringRow {
    pub sequence: String,
    pub abundance: u32,
    pub n0: u32,
    pub n1: u32,
    pub nunq: u32,
    pub pval: f64,
    pub birth_from: Option<usize>,
    pub birth_type: char,
    pub birth_pval: Option<f64>,
    pub birth_fold: Option<f64>,
    pub birth_ham: Option<u32>,
    pub birth_qave: Option<f64>,
}

/// One row of the `birth_subs` data.frame (`b_make_birth_subs_df` in `error.cpp:261-300`).
#[derive(Debug, Clone, PartialEq)]
pub struct BirthSubRow {
    pub pos: usize,
    pub ref_nt: char,
    pub sub_nt: char,
    pub qual: Option<f64>,
    pub clust: usize,
}

/// Construct the `clustering` summary table.
///
/// Source: `b_make_clustering_df` in `upstream/dada2-1.40.0/src/error.cpp:9-127`.
pub fn b_make_clustering_df(
    b: &B,
    subs: &[Option<Sub>],
    birth_subs: &[Option<Sub>],
    has_quals: bool,
) -> Result<Vec<ClusteringRow>> {
    let nclust = b.bi.len();
    let mut seqs = Vec::with_capacity(nclust);

    for bi in &b.bi {
        let mut max_reads = 0u32;
        let mut max_raw_idx: Option<usize> = None;
        for &raw_idx in &bi.raw_indices {
            let r = b.raws[raw_idx].raw.reads;
            if r > max_reads {
                max_reads = r;
                max_raw_idx = Some(raw_idx);
            }
        }
        let seq_str = match max_raw_idx {
            Some(idx) => String::from_utf8(int2nt(&b.raws[idx].raw.seq)?)?,
            None => String::new(),
        };
        seqs.push(seq_str);
    }

    // Calculate post-hoc pval
    let mut center_of: HashMap<usize, usize> = HashMap::with_capacity(nclust);
    for (i, bi) in b.bi.iter().enumerate() {
        if let Some(c_idx) = bi.center {
            center_of.insert(c_idx, i);
        }
    }
    let mut tot_e = vec![0.0_f64; nclust];
    for (i, bi) in b.bi.iter().enumerate() {
        let bi_reads = bi.reads as f64;
        for comp in &bi.comp {
            if let Some(&j) = center_of.get(&comp.index) {
                if i != j {
                    tot_e[j] += comp.lambda * bi_reads;
                }
            }
        }
    }

    let mut rows = Vec::with_capacity(nclust);
    for (i, bi) in b.bi.iter().enumerate() {
        let mut abundance = 0u32;
        let mut n0 = 0u32;
        let mut n1 = 0u32;
        let mut nunq = 0u32;

        for &raw_idx in &bi.raw_indices {
            let raw_entry = &b.raws[raw_idx];
            if raw_entry.correct {
                let reads = raw_entry.raw.reads;
                abundance += reads;
                nunq += 1;
                if let Some(sub) = &subs[raw_entry.index] {
                    if sub.nsubs == 0 {
                        n0 += reads;
                    }
                    if sub.nsubs == 1 {
                        n1 += reads;
                    }
                }
            }
        }

        let center_reads = bi
            .center
            .map(|c_idx| b.raws[c_idx].raw.reads as i32)
            .unwrap_or(0);
        let pval = calc_pa(center_reads, tot_e[i], true);

        let (birth_from, birth_pval, birth_fold, birth_ham, birth_qave) = if i == 0 {
            (None, None, None, None, None)
        } else {
            let qave = if has_quals {
                let mut q_ave = 0.0_f64;
                if let Some(sub) = &birth_subs[i] {
                    if let Some(q1) = &sub.q1 {
                        for &q in q1 {
                            q_ave += q as f64;
                        }
                        q_ave /= sub.nsubs as f64;
                    }
                }
                Some(q_ave)
            } else {
                None
            };
            (
                Some(bi.birth_from + 1), // R 1-based indexing
                Some(bi.birth_pval),
                Some(bi.birth_fold),
                Some(bi.birth_comp.hamming),
                qave,
            )
        };

        rows.push(ClusteringRow {
            sequence: seqs[i].clone(),
            abundance,
            n0,
            n1,
            nunq,
            pval,
            birth_from,
            birth_type: bi.birth_type[0] as char,
            birth_pval,
            birth_fold,
            birth_ham,
            birth_qave,
        });
    }

    Ok(rows)
}

/// Construct the `16 x ncol` observed transition-by-quality count matrix (`trans`).
///
/// Source: `b_make_transition_by_quality_matrix` in `upstream/dada2-1.40.0/src/error.cpp:131-172`.
pub fn b_make_transition_by_quality_matrix(
    b: &B,
    subs: &[Option<Sub>],
    has_quals: bool,
    ncol: usize,
) -> Vec<Vec<u64>> {
    let actual_ncol = if !has_quals { 1 } else { ncol };
    let mut trans = vec![vec![0u64; actual_ncol]; 16];

    for bi in &b.bi {
        let center_idx = match bi.center {
            Some(c) => c,
            None => continue,
        };
        let center_raw = &b.raws[center_idx].raw;
        for &raw_idx in &bi.raw_indices {
            let raw_entry = &b.raws[raw_idx];
            if !raw_entry.correct {
                continue;
            }
            let sub = match &subs[raw_entry.index] {
                Some(s) => s,
                None => continue,
            };
            let reads = raw_entry.raw.reads as u64;
            for pos0 in 0..center_raw.length {
                let pos1 = sub.map[pos0];
                if pos1 == GAP_GLYPH {
                    continue;
                }
                let pos1 = pos1 as usize;
                let nti0 = (center_raw.seq[pos0] - 1) as usize;
                let nti1 = (raw_entry.raw.seq[pos1] - 1) as usize;
                let t_ij = 4 * nti0 + nti1;
                if has_quals {
                    let qual = raw_entry.raw.qual.as_ref().unwrap()[pos1] as usize;
                    trans[t_ij][qual] += reads;
                } else {
                    trans[t_ij][0] += reads;
                }
            }
        }
    }

    trans
}

/// Construct the `nclust x maxlen` average positional quality matrix (`obj$quality`,
/// transposed from C++ `maxlen x nclust` per `R/dada.R:359`).
///
/// Positions `>= center.length` are `None` (`NA`).
///
/// Source: `b_make_cluster_quality_matrix` in `upstream/dada2-1.40.0/src/error.cpp:225-258`.
pub fn b_make_cluster_quality_matrix(
    b: &B,
    subs: &[Option<Sub>],
    has_quals: bool,
    maxlen: usize,
) -> Vec<Vec<Option<f64>>> {
    let nclust = b.bi.len();
    let mut out = vec![vec![None; maxlen]; nclust];

    if !has_quals {
        return out;
    }

    for (i, bi) in b.bi.iter().enumerate() {
        let center_idx = match bi.center {
            Some(c) => c,
            None => continue,
        };
        let seqlen = b.raws[center_idx].raw.length;
        let mut nreads = vec![0u64; seqlen];
        let mut sums = vec![0.0_f64; seqlen];

        for &raw_idx in &bi.raw_indices {
            let raw_entry = &b.raws[raw_idx];
            if !raw_entry.correct {
                continue;
            }
            let raw_reads = raw_entry.raw.reads as u64;
            if let Some(sub) = &subs[raw_entry.index] {
                let quals = raw_entry.raw.qual.as_ref().unwrap();
                for pos0 in 0..seqlen {
                    let pos1 = sub.map[pos0];
                    if pos1 == GAP_GLYPH {
                        continue;
                    }
                    let pos1 = pos1 as usize;
                    nreads[pos0] += raw_reads;
                    sums[pos0] += (quals[pos1] as u64 * raw_reads) as f64;
                }
            }
        }

        for pos0 in 0..seqlen {
            out[i][pos0] = Some(sums[pos0] / (nreads[pos0] as f64));
        }
    }

    out
}

/// Construct the `birth_subs` summary table.
///
/// Source: `b_make_birth_subs_df` in `upstream/dada2-1.40.0/src/error.cpp:261-300`.
pub fn b_make_birth_subs_df(
    b: &B,
    birth_subs: &[Option<Sub>],
    has_quals: bool,
) -> Result<Vec<BirthSubRow>> {
    let mut rows = Vec::new();
    for (i, _) in b.bi.iter().enumerate() {
        if let Some(sub) = &birth_subs[i] {
            for s in 0..sub.nsubs {
                let nt0 = int2nt(&[sub.nt0[s]])?[0] as char;
                let nt1 = int2nt(&[sub.nt1[s]])?[0] as char;
                let qual = if has_quals {
                    sub.q1.as_ref().map(|q| q[s] as f64)
                } else {
                    None
                };
                rows.push(BirthSubRow {
                    pos: (sub.pos[s] as usize) + 1,
                    ref_nt: nt0,
                    sub_nt: nt1,
                    qual,
                    clust: i + 1,
                });
            }
        }
    }
    Ok(rows)
}
