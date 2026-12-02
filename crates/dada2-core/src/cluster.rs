//! Clustering logic: `b_compare`, `b_compare_parallel`, `b_shuffle2`, `b_bud`.
//!
//! Ported from `upstream/dada2-1.40.0/src/cluster.cpp`.

use anyhow::{bail, Result};

use crate::align::{count_dp_cells, estimate_dp_cells, AlignPath};
use crate::containers::{Bi, Comparison, B};
use crate::dada::DadaStats;
use crate::soa::{CompareBackend, CpuBackend, ErrMatrix, SeqStore};

/// Alignment and comparison parameters for `b_compare` / `b_compare_parallel`.
#[derive(Debug, Clone, Copy)]
pub struct CompareParams {
    pub match_score: i32,
    pub mismatch: i32,
    pub gap_pen: i32,
    pub homo_gap_pen: i32,
    pub use_kmers: bool,
    pub kdist_cutoff: f64,
    pub band_size: i32,
    pub vectorized_alignment: bool,
    pub sse: i32,
    pub gapless: bool,
    pub greedy: bool,
}

/// Compare all raws against cluster `i` center using a [`CompareBackend`],
/// keeping greedy filtering and `Comparison` assembly in index order on the host.
pub fn b_compare_with_backend(
    b: &mut B,
    i: usize,
    store: &SeqStore,
    err: &ErrMatrix<'_>,
    params: CompareParams,
    backend: &dyn CompareBackend,
) -> Result<()> {
    b_compare_with_backend_and_stats(b, i, store, err, params, backend, None)
}

/// Same as [`b_compare_with_backend`], optionally accumulating always-on [`DadaStats`].
pub fn b_compare_with_backend_and_stats(
    b: &mut B,
    i: usize,
    store: &SeqStore,
    err: &ErrMatrix<'_>,
    params: CompareParams,
    backend: &dyn CompareBackend,
    stats: Option<&mut DadaStats>,
) -> Result<()> {
    #[cfg(feature = "profiling")]
    let t_compare = std::time::Instant::now();

    let nraw = b.raws.len();
    if nraw == 0 {
        return Ok(());
    }
    let center_idx = b.bi[i]
        .center
        .ok_or_else(|| anyhow::anyhow!("cluster {} has no center", i))?;
    let center_reads = b.raws[center_idx].raw.reads;
    let total_reads = b.reads as f64;

    #[cfg(feature = "profiling")]
    crate::profile::with_profile(|p| {
        let round_idx = p.rounds;
        p.rounds += 1;
        p.total_pairs += nraw as u64;
        p.round_stats.push(crate::profile::RoundStats {
            round: round_idx,
            total_pairs: nraw as u64,
            ..Default::default()
        });
    });

    let mut targets = Vec::with_capacity(nraw);
    for index in 0..nraw {
        let raw_entry = &b.raws[index];
        if params.greedy && (raw_entry.raw.reads > center_reads || raw_entry.lock) {
            #[cfg(feature = "profiling")]
            crate::profile::with_profile(|p| {
                p.pairs_skipped_greedy += 1;
            });
        } else {
            #[cfg(feature = "profiling")]
            crate::profile::with_profile(|p| {
                if let Some(r) = p.round_stats.last_mut() {
                    r.evaluated_pairs += 1;
                }
            });
            targets.push(index);
        }
    }

    let pair_results =
        backend.compare_batch(store, center_idx, &targets, &params, err, b.use_quals)?;

    if let Some(st) = stats {
        let is_round1 = st.rounds == 0;
        st.rounds += 1;
        let len_center = store.seq_lens[center_idx];
        for (&target, pr) in targets.iter().zip(pair_results.iter()) {
            match pr.path {
                AlignPath::KmerFiltered => st.pairs_per_path.kmer_filtered += 1,
                AlignPath::Gapless => st.pairs_per_path.gapless += 1,
                AlignPath::Vectorized => st.pairs_per_path.vectorized += 1,
                AlignPath::Homo => st.pairs_per_path.homo += 1,
                AlignPath::EndsFree => st.pairs_per_path.endsfree += 1,
            }
            if matches!(
                pr.path,
                AlignPath::Homo | AlignPath::EndsFree | AlignPath::Vectorized
            ) {
                let len_target = store.seq_lens[target];
                st.actual_dp_cells += count_dp_cells(len_center, len_target, params.band_size);
                if is_round1 && matches!(pr.path, AlignPath::Homo | AlignPath::EndsFree) {
                    st.est_dp_cells_round1 +=
                        estimate_dp_cells(len_center, len_target, params.band_size);
                }
            }
        }
    }

    let mut t_pos = 0usize;
    for index in 0..nraw {
        let (lambda, hamming) = if targets.get(t_pos) == Some(&index) {
            let pr = pair_results[t_pos];
            t_pos += 1;
            b.nalign += 1;
            if pr.hamming.is_none() {
                b.nshroud += 1;
            }
            (pr.lambda, pr.hamming.unwrap_or(u32::MAX))
        } else {
            (0.0, u32::MAX)
        };

        if !(0.0..=1.0).contains(&lambda) {
            bail!("Lambda out-of-range error: {}", lambda);
        }
        if index == center_idx {
            b.bi[i].self_lambda = lambda;
        }

        let raw_entry = &mut b.raws[index];
        if lambda * total_reads > raw_entry.e_minmax {
            if lambda * (center_reads as f64) > raw_entry.e_minmax {
                raw_entry.e_minmax = lambda * (center_reads as f64);
            }
            let comp = Comparison {
                i,
                index,
                lambda,
                hamming,
            };
            b.bi[i].comp.push(comp);
            if i == 0 || index == center_idx {
                raw_entry.comp = comp;
            }
        }
    }

    #[cfg(feature = "profiling")]
    {
        let dt = t_compare.elapsed().as_nanos();
        crate::profile::with_profile(|p| {
            p.b_compare_ns += dt;
        });
    }

    Ok(())
}

/// Compare all raws against cluster `i` center and store potentially useful comparisons
/// (serial version).
///
/// Source: `b_compare` in `upstream/dada2-1.40.0/src/cluster.cpp:13-88`.
pub fn b_compare(
    b: &mut B,
    i: usize,
    err_mat: &[f64],
    ncol: usize,
    params: CompareParams,
) -> Result<()> {
    let store = SeqStore::from_dada_raws(&b.raws);
    let err = ErrMatrix::new(err_mat, ncol);
    let backend = CpuBackend::new(1);
    b_compare_with_backend(b, i, &store, &err, params, &backend)
}

/// Parallel variant of `b_compare` using scoped threads; produces identical `Bi::comp`
/// and `DadaRaw` state to `b_compare`.
///
/// Source: `b_compare_parallel` in `upstream/dada2-1.40.0/src/cluster.cpp:152-204`.
pub fn b_compare_parallel(
    b: &mut B,
    i: usize,
    err_mat: &[f64],
    ncol: usize,
    params: CompareParams,
    num_threads: usize,
) -> Result<()> {
    let store = SeqStore::from_dada_raws(&b.raws);
    let err = ErrMatrix::new(err_mat, ncol);
    let backend = CpuBackend::new(num_threads);
    b_compare_with_backend(b, i, &store, &err, params, &backend)
}

/// Move each sequence to the `Bi` that produces the highest expected number of reads.
/// The center of a `Bi` cannot leave. Earlier cluster wins ties (strict `>`).
///
/// Source: `b_shuffle2` in `upstream/dada2-1.40.0/src/cluster.cpp:210-266`.
pub fn b_shuffle2(b: &mut B) -> Result<bool> {
    let nraw = b.raws.len();
    let nclust = b.bi.len();
    if nraw == 0 || nclust == 0 {
        return Ok(false);
    }

    let mut emax = vec![0.0_f64; nraw];
    let mut compmax = vec![Comparison::default(); nraw];

    // Initialize from cluster 0 (all raws in index order)
    let bi0_reads = b.bi[0].reads as f64;
    for index in 0..nraw {
        let comp = b.bi[0].comp[index];
        compmax[index] = comp;
        emax[index] = comp.lambda * bi0_reads;
    }

    // Iterate over remaining clusters, strict `>` so earlier cluster wins ties
    for i in 1..nclust {
        let bi_reads = b.bi[i].reads as f64;
        for &comp in &b.bi[i].comp {
            let e = comp.lambda * bi_reads;
            if e > emax[comp.index] {
                compmax[comp.index] = comp;
                emax[comp.index] = e;
            }
        }
    }

    // Iterate over raws backwards due to swap-pop in bi_pop_raw
    let mut shuffled = false;
    for i in 0..nclust {
        let mut r = b.bi[i].raw_indices.len();
        while r > 0 {
            r -= 1;
            let raw_idx = b.bi[i].raw_indices[r];
            let target_i = compmax[raw_idx].i;
            if target_i != i {
                if Some(raw_idx) == b.bi[i].center {
                    continue;
                }
                b.bi[i].pop_raw(r, &b.raws)?;
                b.bi[target_i].add_raw(raw_idx, &b.raws);
                b.raws[raw_idx].comp = compmax[raw_idx];
                shuffled = true;
            }
        }
    }

    Ok(shuffled)
}

/// Find the minimum abundance p-value; if significant, create a new cluster and return `Some(new_i)`.
/// Returns `None` if no new cluster is created.
///
/// Source: `b_bud` in `upstream/dada2-1.40.0/src/cluster.cpp:274-350`.
pub fn b_bud(b: &mut B, min_fold: f64, min_hamming: u32, min_abund: u32) -> Result<Option<usize>> {
    let center0 = b.bi[0]
        .center
        .ok_or_else(|| anyhow::anyhow!("initial cluster 0 has no center"))?;

    let mut mini: Option<usize> = None;
    let mut minr: Option<usize> = None;
    let mut mini_prior: Option<usize> = None;
    let mut minr_prior: Option<usize> = None;
    let mut minraw_idx = center0;
    let mut minraw_prior_idx = center0;

    for i in 0..b.bi.len() {
        let bi_reads = b.bi[i].reads as f64;
        for r in 1..b.bi[i].raw_indices.len() {
            let raw_idx = b.bi[i].raw_indices[r];
            let raw_entry = &b.raws[raw_idx];
            if raw_entry.raw.reads < min_abund {
                continue;
            }
            let hamming = raw_entry.comp.hamming;
            let lambda = raw_entry.comp.lambda;

            if hamming >= min_hamming
                && (min_fold <= 1.0 || (raw_entry.raw.reads as f64) >= min_fold * lambda * bi_reads)
            {
                let minraw = &b.raws[minraw_idx];
                if raw_entry.p < minraw.p
                    || (raw_entry.p == minraw.p && raw_entry.raw.reads > minraw.raw.reads)
                {
                    mini = Some(i);
                    minr = Some(r);
                    minraw_idx = raw_idx;
                }

                if raw_entry.raw.prior {
                    let minraw_prior = &b.raws[minraw_prior_idx];
                    if raw_entry.p < minraw_prior.p
                        || (raw_entry.p == minraw_prior.p
                            && raw_entry.raw.reads > minraw_prior.raw.reads)
                    {
                        mini_prior = Some(i);
                        minr_prior = Some(r);
                        minraw_prior_idx = raw_idx;
                    }
                }
            }
        }
    }

    let p_a = b.raws[minraw_idx].p * (b.raws.len() as f64);
    let p_p = b.raws[minraw_prior_idx].p;

    if p_a < b.omega_a {
        if let (Some(src_i), Some(src_r)) = (mini, minr) {
            let comp = b.raws[minraw_idx].comp;
            let expected = comp.lambda * (b.bi[src_i].reads as f64);
            let popped_idx = b.bi[src_i].pop_raw(src_r, &b.raws)?;
            let mut new_bi = Bi::new(b.raws.len());
            new_bi.birth_type = [b'A', 0];
            new_bi.birth_from = src_i;
            new_bi.birth_pval = p_a;
            new_bi.birth_fold = (b.raws[popped_idx].raw.reads as f64) / expected;
            new_bi.birth_e = expected;
            new_bi.birth_comp = comp;
            new_bi.add_raw(popped_idx, &b.raws);
            new_bi.assign_center(&mut b.raws);
            let new_i = b.add_bi(new_bi);
            return Ok(Some(new_i));
        }
    } else if p_p < b.omega_p {
        if let (Some(src_i), Some(src_r)) = (mini_prior, minr_prior) {
            let comp = b.raws[minraw_prior_idx].comp;
            let expected = comp.lambda * (b.bi[src_i].reads as f64);
            let popped_idx = b.bi[src_i].pop_raw(src_r, &b.raws)?;
            let mut new_bi = Bi::new(b.raws.len());
            new_bi.birth_type = [b'P', 0];
            // Keep Rust's exact parent index; C leaves birth_from uninitialized on "P" births
            // (upstream/dada2-1.40.0/src/cluster.cpp:331-340).
            new_bi.birth_from = src_i;
            new_bi.birth_pval = p_p;
            new_bi.birth_fold = (b.raws[popped_idx].raw.reads as f64) / expected;
            new_bi.birth_e = expected;
            new_bi.birth_comp = comp;
            new_bi.add_raw(popped_idx, &b.raws);
            new_bi.assign_center(&mut b.raws);
            let new_i = b.add_bi(new_bi);
            return Ok(Some(new_i));
        }
    }

    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::containers::Raw;

    fn make_test_err() -> Vec<f64> {
        let mut err = vec![0.001_f64; 16 * 41];
        for b in 0..4 {
            for q in 0..41 {
                err[(b * 4 + b) * 41 + q] = 0.997;
            }
        }
        err
    }

    #[test]
    fn b_compare_serial_and_parallel_match() {
        let raws = vec![
            Raw::new(b"ACGTACGTACGT", Some(&[35.0; 12]), 1000, false).unwrap(),
            Raw::new(b"ACGTACGTACGA", Some(&[30.0; 12]), 50, false).unwrap(),
            Raw::new(b"TTTTTTTTTTTT", Some(&[30.0; 12]), 10, false).unwrap(),
        ];
        let err = make_test_err();
        let params = CompareParams {
            match_score: 5,
            mismatch: -4,
            gap_pen: -8,
            homo_gap_pen: -1,
            use_kmers: true,
            kdist_cutoff: 1.0,
            band_size: 16,
            vectorized_alignment: false,
            sse: 2,
            gapless: true,
            greedy: true,
        };

        let mut b_ser = B::new(raws.clone(), 1e-40, 1e-4, true);
        let mut b_par = B::new(raws, 1e-40, 1e-4, true);

        b_compare(&mut b_ser, 0, &err, 41, params).unwrap();
        b_compare_parallel(&mut b_par, 0, &err, 41, params, 2).unwrap();

        assert_eq!(b_ser.bi[0].comp, b_par.bi[0].comp);
        assert_eq!(b_ser.bi[0].self_lambda, b_par.bi[0].self_lambda);
        for (rs, rp) in b_ser.raws.iter().zip(b_par.raws.iter()) {
            assert_eq!(rs.e_minmax, rp.e_minmax);
            assert_eq!(rs.comp, rp.comp);
        }
    }

    #[test]
    fn b_shuffle2_earlier_cluster_wins_ties() {
        let raws = vec![
            Raw::new(b"ACGTACGT", Some(&[30.0; 8]), 100, false).unwrap(),
            Raw::new(b"ACGTACGA", Some(&[30.0; 8]), 100, false).unwrap(),
            Raw::new(b"ACGTACGC", Some(&[30.0; 8]), 10, false).unwrap(),
        ];
        let mut b = B::new(raws, 1e-40, 1e-4, true);
        // Cluster 0 has raw 0, raw 1, raw 2
        b.bi[0].comp = vec![
            Comparison {
                i: 0,
                index: 0,
                lambda: 0.9,
                hamming: 0,
            },
            Comparison {
                i: 0,
                index: 1,
                lambda: 0.01,
                hamming: 1,
            },
            Comparison {
                i: 0,
                index: 2,
                lambda: 0.1,
                hamming: 1,
            },
        ];
        // Pop raw 1 into cluster 1, give cluster 1 equal E for raw 2 (tie -> stays in 0)
        let popped = b.bi[0].pop_raw(1, &b.raws).unwrap();
        let mut bi1 = Bi::new(3);
        bi1.add_raw(popped, &b.raws);
        bi1.assign_center(&mut b.raws);
        bi1.comp = vec![Comparison {
            i: 1,
            index: 2,
            lambda: 0.1,
            hamming: 1,
        }];
        b.add_bi(bi1);
        // Set bi[0].reads == bi[1].reads == 100? Currently bi[0].reads = 110, bi[1].reads = 100.
        // Force tie:
        b.bi[0].reads = 100;
        b.bi[1].reads = 100;

        let moved = b_shuffle2(&mut b).unwrap();
        assert!(!moved);
        assert_eq!(b.bi[0].raw_indices, vec![0, 2]);
    }

    #[test]
    fn b_bud_prior_and_thresholds() {
        let raws = vec![
            Raw::new(b"ACGTACGT", Some(&[30.0; 8]), 1000, false).unwrap(),
            Raw::new(b"ACGTACGA", Some(&[30.0; 8]), 50, true).unwrap(),
        ];
        let mut b = B::new(raws, 1e-40, 1e-2, true);
        b.raws[0].p = 1.0;
        b.raws[1].p = 1e-5; // 1e-5 * 2 = 2e-5 > omega_a (1e-40), but < omega_p (1e-2)
        b.raws[1].comp = Comparison {
            i: 0,
            index: 1,
            lambda: 0.001,
            hamming: 1,
        };
        let new_i = b_bud(&mut b, 1.0, 1, 1).unwrap();
        assert_eq!(new_i, Some(1));
        assert_eq!(b.bi[1].birth_type, [b'P', 0]);
        assert_eq!(b.bi[1].birth_from, 0);
    }
}
