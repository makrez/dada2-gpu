//! Lightweight profiling instrumentation enabled via `--features profiling`.
//!
//! When the `profiling` feature is disabled, this module is not compiled and
//! all instrumentation sites are compiled out.

use std::cell::RefCell;

#[derive(Debug, Clone, Default)]
pub struct RoundStats {
    pub round: usize,
    pub total_pairs: u64,
    pub evaluated_pairs: u64,
    pub kmer_rejected: u64,
    pub gapless: u64,
    pub full_align: u64,
}

#[derive(Debug, Clone, Default)]
pub struct ProfileStats {
    pub rounds: usize,
    pub total_pairs: u64,
    pub pairs_skipped_greedy: u64,
    pub pairs_rejected_kmer: u64,
    pub pairs_gapless: u64,
    pub pairs_align_vectorized: u64,
    pub pairs_align_homo: u64,
    pub pairs_align_endsfree: u64,
    pub dp_cells: u64,

    pub total_ns: u128,
    pub b_compare_ns: u128,
    pub kmer_dist_ns: u128,
    pub kord_dist_ns: u128,
    pub align_gapless_ns: u128,
    pub align_vectorized_ns: u128,
    pub align_homo_ns: u128,
    pub align_endsfree_ns: u128,
    pub al2subs_sub_new_ns: u128,
    pub lambda_ns: u128,
    pub b_shuffle2_ns: u128,
    pub b_p_update_ns: u128,
    pub b_bud_ns: u128,
    pub final_subs_output_ns: u128,

    pub round_stats: Vec<RoundStats>,
    pub unique_lengths: Vec<usize>,
    pub in_final_subs: bool,
}

thread_local! {
    static PROFILE: RefCell<ProfileStats> = RefCell::new(ProfileStats::default());
}

pub fn reset_profile() {
    PROFILE.with(|p| {
        *p.borrow_mut() = ProfileStats::default();
    });
}

pub fn take_profile() -> ProfileStats {
    PROFILE.with(|p| std::mem::take(&mut *p.borrow_mut()))
}

#[inline]
pub fn with_profile<F: FnOnce(&mut ProfileStats)>(f: F) {
    PROFILE.with(|p| f(&mut p.borrow_mut()));
}

fn percentile_sorted_usize(sorted: &[usize], pct: f64) -> usize {
    if sorted.is_empty() {
        return 0;
    }
    let idx = ((sorted.len() - 1) as f64 * pct).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn percentile_sorted_u64(sorted: &[u64], pct: f64) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let idx = ((sorted.len() - 1) as f64 * pct).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

impl ProfileStats {
    pub fn total_ms(&self) -> f64 {
        self.total_ns as f64 / 1e6
    }

    pub fn gpu_offloadable_ns(&self) -> u128 {
        self.kmer_dist_ns
            + self.kord_dist_ns
            + self.align_gapless_ns
            + self.align_vectorized_ns
            + self.align_homo_ns
            + self.align_endsfree_ns
            + self.al2subs_sub_new_ns
            + self.lambda_ns
    }

    pub fn sequential_ns(&self) -> u128 {
        self.total_ns.saturating_sub(self.gpu_offloadable_ns())
    }

    pub fn to_json_string(&self) -> String {
        let mut lengths = self.unique_lengths.clone();
        lengths.sort_unstable();
        let len_min = lengths.first().copied().unwrap_or(0);
        let len_p10 = percentile_sorted_usize(&lengths, 0.10);
        let len_p50 = percentile_sorted_usize(&lengths, 0.50);
        let len_p90 = percentile_sorted_usize(&lengths, 0.90);
        let len_max = lengths.last().copied().unwrap_or(0);

        let mut eval_per_round: Vec<u64> = self
            .round_stats
            .iter()
            .map(|r| r.evaluated_pairs)
            .collect();
        eval_per_round.sort_unstable();
        let eval_min = eval_per_round.first().copied().unwrap_or(0);
        let eval_p50 = percentile_sorted_u64(&eval_per_round, 0.50);
        let eval_p90 = percentile_sorted_u64(&eval_per_round, 0.90);
        let eval_max = eval_per_round.last().copied().unwrap_or(0);

        let mut full_per_round: Vec<u64> = self
            .round_stats
            .iter()
            .map(|r| r.full_align)
            .collect();
        full_per_round.sort_unstable();
        let full_min = full_per_round.first().copied().unwrap_or(0);
        let full_p50 = percentile_sorted_u64(&full_per_round, 0.50);
        let full_p90 = percentile_sorted_u64(&full_per_round, 0.90);
        let full_max = full_per_round.last().copied().unwrap_or(0);

        let gpu_ns = self.gpu_offloadable_ns();
        let seq_ns = self.sequential_ns();
        let gpu_frac = if self.total_ns > 0 {
            gpu_ns as f64 / self.total_ns as f64
        } else {
            0.0
        };
        let amdahls_max = if seq_ns > 0 {
            self.total_ns as f64 / seq_ns as f64
        } else {
            f64::INFINITY
        };

        format!(
            concat!(
                "{{",
                "\"n_uniques\":{},",
                "\"rounds\":{},",
                "\"total_pairs\":{},",
                "\"pairs_skipped_greedy\":{},",
                "\"pairs_rejected_kmer\":{},",
                "\"pairs_gapless\":{},",
                "\"pairs_align_vectorized\":{},",
                "\"pairs_align_homo\":{},",
                "\"pairs_align_endsfree\":{},",
                "\"dp_cells\":{},",
                "\"total_ms\":{:.3},",
                "\"b_compare_ms\":{:.3},",
                "\"kmer_dist_ms\":{:.3},",
                "\"kord_dist_ms\":{:.3},",
                "\"align_gapless_ms\":{:.3},",
                "\"align_vectorized_ms\":{:.3},",
                "\"align_homo_ms\":{:.3},",
                "\"align_endsfree_ms\":{:.3},",
                "\"al2subs_sub_new_ms\":{:.3},",
                "\"lambda_ms\":{:.3},",
                "\"b_shuffle2_ms\":{:.3},",
                "\"b_p_update_ms\":{:.3},",
                "\"b_bud_ms\":{:.3},",
                "\"final_subs_output_ms\":{:.3},",
                "\"gpu_offloadable_ms\":{:.3},",
                "\"sequential_ms\":{:.3},",
                "\"gpu_offloadable_frac\":{:.4},",
                "\"amdahl_max_speedup\":{:.2},",
                "\"seq_len\":{{\"min\":{},\"p10\":{},\"p50\":{},\"p90\":{},\"max\":{}}},",
                "\"eval_pairs_per_round\":{{\"min\":{},\"p50\":{},\"p90\":{},\"max\":{}}},",
                "\"full_align_per_round\":{{\"min\":{},\"p50\":{},\"p90\":{},\"max\":{}}}",
                "}}"
            ),
            lengths.len(),
            self.rounds,
            self.total_pairs,
            self.pairs_skipped_greedy,
            self.pairs_rejected_kmer,
            self.pairs_gapless,
            self.pairs_align_vectorized,
            self.pairs_align_homo,
            self.pairs_align_endsfree,
            self.dp_cells,
            self.total_ns as f64 / 1e6,
            self.b_compare_ns as f64 / 1e6,
            self.kmer_dist_ns as f64 / 1e6,
            self.kord_dist_ns as f64 / 1e6,
            self.align_gapless_ns as f64 / 1e6,
            self.align_vectorized_ns as f64 / 1e6,
            self.align_homo_ns as f64 / 1e6,
            self.align_endsfree_ns as f64 / 1e6,
            self.al2subs_sub_new_ns as f64 / 1e6,
            self.lambda_ns as f64 / 1e6,
            self.b_shuffle2_ns as f64 / 1e6,
            self.b_p_update_ns as f64 / 1e6,
            self.b_bud_ns as f64 / 1e6,
            self.final_subs_output_ns as f64 / 1e6,
            gpu_ns as f64 / 1e6,
            seq_ns as f64 / 1e6,
            gpu_frac,
            amdahls_max,
            len_min,
            len_p10,
            len_p50,
            len_p90,
            len_max,
            eval_min,
            eval_p50,
            eval_p90,
            eval_max,
            full_min,
            full_p50,
            full_p90,
            full_max,
        )
    }
}

pub fn print_profile_stderr(stats: &ProfileStats) {
    let total = stats.total_ns.max(1) as f64;
    let pct = |ns: u128| -> f64 { (ns as f64 / total) * 100.0 };
    let ms = |ns: u128| -> f64 { ns as f64 / 1e6 };

    let total_full =
        stats.pairs_align_vectorized + stats.pairs_align_homo + stats.pairs_align_endsfree;
    let gpu_ns = stats.gpu_offloadable_ns();
    let seq_ns = stats.sequential_ns();
    let amdahl = if seq_ns > 0 {
        stats.total_ns as f64 / seq_ns as f64
    } else {
        f64::INFINITY
    };

    eprintln!("=== DADA2 Profiling Summary ===");
    eprintln!(
        "Rounds (clusters): {} | Total pairs: {} | Skipped (greedy): {} | Kmer rejected: {} | Gapless: {} | Full align: {} (vec={}, homo={}, endsfree={}) | DP cells: {}",
        stats.rounds,
        stats.total_pairs,
        stats.pairs_skipped_greedy,
        stats.pairs_rejected_kmer,
        stats.pairs_gapless,
        total_full,
        stats.pairs_align_vectorized,
        stats.pairs_align_homo,
        stats.pairs_align_endsfree,
        stats.dp_cells,
    );
    eprintln!("{:<24} {:>10} {:>8}", "Phase / Kernel", "Time (ms)", "% Total");
    eprintln!("{:-<44}", "");
    eprintln!("{:<24} {:>10.3} {:>7.2}%", "kmer_dist", ms(stats.kmer_dist_ns), pct(stats.kmer_dist_ns));
    eprintln!("{:<24} {:>10.3} {:>7.2}%", "kord_dist", ms(stats.kord_dist_ns), pct(stats.kord_dist_ns));
    eprintln!("{:<24} {:>10.3} {:>7.2}%", "align_gapless", ms(stats.align_gapless_ns), pct(stats.align_gapless_ns));
    eprintln!("{:<24} {:>10.3} {:>7.2}%", "align_vectorized", ms(stats.align_vectorized_ns), pct(stats.align_vectorized_ns));
    eprintln!("{:<24} {:>10.3} {:>7.2}%", "align_homo", ms(stats.align_homo_ns), pct(stats.align_homo_ns));
    eprintln!("{:<24} {:>10.3} {:>7.2}%", "align_endsfree", ms(stats.align_endsfree_ns), pct(stats.align_endsfree_ns));
    eprintln!("{:<24} {:>10.3} {:>7.2}%", "al2subs / sub_new", ms(stats.al2subs_sub_new_ns), pct(stats.al2subs_sub_new_ns));
    eprintln!("{:<24} {:>10.3} {:>7.2}%", "lambda", ms(stats.lambda_ns), pct(stats.lambda_ns));
    eprintln!("{:<24} {:>10.3} {:>7.2}%", "b_shuffle2", ms(stats.b_shuffle2_ns), pct(stats.b_shuffle2_ns));
    eprintln!("{:<24} {:>10.3} {:>7.2}%", "b_p_update", ms(stats.b_p_update_ns), pct(stats.b_p_update_ns));
    eprintln!("{:<24} {:>10.3} {:>7.2}%", "b_bud", ms(stats.b_bud_ns), pct(stats.b_bud_ns));
    eprintln!("{:<24} {:>10.3} {:>7.2}%", "final_subs_output", ms(stats.final_subs_output_ns), pct(stats.final_subs_output_ns));
    eprintln!("{:-<44}", "");
    eprintln!("{:<24} {:>10.3} {:>7.2}%", "GPU-offloadable sum", ms(gpu_ns), pct(gpu_ns));
    eprintln!("{:<24} {:>10.3} {:>7.2}%", "Sequential / other", ms(seq_ns), pct(seq_ns));
    eprintln!("{:<24} {:>10.3} {:>7.2}x", "Total / Amdahl max", ms(stats.total_ns), amdahl);
    eprintln!("PROFILE_JSON={}", stats.to_json_string());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_stats_reset_and_json() {
        reset_profile();
        with_profile(|p| {
            p.rounds = 2;
            p.total_pairs = 10;
            p.pairs_skipped_greedy = 1;
            p.pairs_align_homo = 9;
            p.total_ns = 1_000_000;
            p.align_homo_ns = 800_000;
            p.unique_lengths = vec![100, 200, 300];
            p.round_stats.push(RoundStats {
                round: 0,
                total_pairs: 5,
                evaluated_pairs: 5,
                kmer_rejected: 0,
                gapless: 0,
                full_align: 5,
            });
        });
        let s = take_profile();
        assert_eq!(s.rounds, 2);
        assert_eq!(s.gpu_offloadable_ns(), 800_000);
        assert_eq!(s.sequential_ns(), 200_000);
        let json = s.to_json_string();
        assert!(json.contains("\"amdahl_max_speedup\":5.00"));
        assert!(json.contains("\"p50\":200"));
        let empty = take_profile();
        assert_eq!(empty.rounds, 0);
    }
}
