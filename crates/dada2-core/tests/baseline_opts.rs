use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::time::Instant;

use dada2_core::dada::{
    match_priors, parse_priors_from_json_file, read_err_tsv, read_priors_file, run_dada_from_derep,
    DadaOpts, TRANSITION_NAMES,
};
use dada2_core::derep::derep_fastq;

#[derive(Default)]
struct FloatStats {
    total: usize,
    bitwise_identical: usize,
    subnormal_zero_equiv: usize,
    max_rel_diff: f64,
    mismatches: usize,
}

impl FloatStats {
    fn check(&mut self, got: f64, exp: f64) {
        self.total += 1;
        if got.to_bits() == exp.to_bits() {
            self.bitwise_identical += 1;
            return;
        }
        let got_norm = if got.abs() < 1e-300 { 0.0 } else { got };
        let exp_norm = if exp.abs() < 1e-300 { 0.0 } else { exp };
        if got_norm == 0.0 && exp_norm == 0.0 {
            self.subnormal_zero_equiv += 1;
            return;
        }
        let denom = exp_norm.abs().max(got_norm.abs());
        let rel = (got_norm - exp_norm).abs() / denom;
        if rel > self.max_rel_diff {
            self.max_rel_diff = rel;
        }
        if rel > 1e-12 || !rel.is_finite() {
            self.mismatches += 1;
        }
    }

    fn check_opt(&mut self, got: Option<f64>, exp: Option<f64>) {
        match (got, exp) {
            (None, None) => {}
            (Some(g), Some(e)) => self.check(g, e),
            _ => {
                self.total += 1;
                self.mismatches += 1;
            }
        }
    }
}

fn read_tsv_rows(path: &Path) -> Vec<Vec<String>> {
    let f = File::open(path).unwrap_or_else(|e| panic!("open {}: {}", path.display(), e));
    let reader = BufReader::new(f);
    reader
        .lines()
        .skip(1)
        .map(|l| l.unwrap())
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.split('\t').map(|s| s.to_string()).collect())
        .collect()
}

fn parse_opt_usize(s: &str) -> Option<usize> {
    if s == "NA" {
        None
    } else {
        Some(s.parse().unwrap())
    }
}

fn parse_opt_u32(s: &str) -> Option<u32> {
    if s == "NA" {
        None
    } else {
        Some(s.parse().unwrap())
    }
}

fn parse_opt_f64(s: &str) -> Option<f64> {
    if s == "NA" {
        None
    } else {
        Some(s.parse().unwrap())
    }
}

#[test]
fn baseline_opts_all_cases() {
    let baseline_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("tests/baseline_opts");

    let mut cases: Vec<PathBuf> = fs::read_dir(&baseline_root)
        .unwrap_or_else(|e| panic!("read_dir {}: {}", baseline_root.display(), e))
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    cases.sort();
    assert!(!cases.is_empty(), "no cases found in tests/baseline_opts");

    let mut total_stats = FloatStats::default();
    let mut any_failure = false;
    let mut total_p_births = 0usize;

    println!(
        "{:<20} {:>7} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>14}",
        "case",
        "time_s",
        "denoised",
        "cluster",
        "b_subs",
        "map",
        "pval",
        "trans",
        "cquals",
        "bitwise/total"
    );

    for c_dir in &cases {
        let case_name = c_dir.file_name().unwrap().to_string_lossy();
        let t0 = Instant::now();
        let derep = derep_fastq(&c_dir.join("filtered.fastq.gz")).unwrap();
        let (err_mat, ncol) = read_err_tsv(&c_dir.join("err_in.tsv")).unwrap();
        let opts_path = c_dir.join("opts.json");
        let opts = DadaOpts::from_json_file(&opts_path).unwrap();
        let mut prior_seqs = parse_priors_from_json_file(&opts_path).unwrap();
        let priors_txt = c_dir.join("priors.txt");
        if prior_seqs.is_empty() && priors_txt.exists() {
            prior_seqs = read_priors_file(&priors_txt).unwrap();
        }
        let priors = match_priors(&derep, &prior_seqs);

        let res = run_dada_from_derep(&derep, &err_mat, ncol, &opts, &priors, 1).unwrap();
        let elapsed = t0.elapsed().as_secs_f64();

        total_p_births += res
            .clustering
            .iter()
            .filter(|r| r.birth_type == 'P')
            .count();

        let mut case_stats = FloatStats::default();

        // 1. denoised.tsv
        let exp_den = read_tsv_rows(&c_dir.join("denoised.tsv"));
        let mut ok_den = exp_den.len() == res.denoised.len();
        if ok_den {
            for (i, row) in exp_den.iter().enumerate() {
                let idx: usize = row[0].parse().unwrap();
                let seq = &row[1];
                let abund: u32 = row[2].parse().unwrap();
                if idx != i + 1 || seq != &res.denoised[i].0 || abund != res.denoised[i].1 {
                    ok_den = false;
                    break;
                }
            }
        }

        // 2. clustering.tsv
        let exp_cl = read_tsv_rows(&c_dir.join("clustering.tsv"));
        let mut ok_cl = exp_cl.len() == res.clustering.len();
        if ok_cl {
            for (i, row) in exp_cl.iter().enumerate() {
                let got = &res.clustering[i];
                let exp_seq = &row[0];
                let exp_abund: u32 = row[1].parse().unwrap();
                let exp_n0: u32 = row[2].parse::<f64>().unwrap() as u32;
                let exp_n1: u32 = row[3].parse::<f64>().unwrap() as u32;
                let exp_nunq: u32 = row[4].parse().unwrap();
                let exp_pval: f64 = row[5].parse().unwrap();
                let exp_bpval = parse_opt_f64(&row[7]);
                let exp_bfold = parse_opt_f64(&row[8]);
                let exp_bham = parse_opt_u32(&row[9]);
                let exp_bqave = parse_opt_f64(&row[10]);

                let birth_from_ok = if got.birth_type == 'P' {
                    // C leaves birth_from uninitialized on "P" births (cluster.cpp:331-340),
                    // which can even be negative garbage in clustering.tsv.
                    true
                } else {
                    parse_opt_usize(&row[6]) == got.birth_from
                };

                if exp_seq != &got.sequence
                    || exp_abund != got.abundance
                    || exp_n0 != got.n0
                    || exp_n1 != got.n1
                    || exp_nunq != got.nunq
                    || !birth_from_ok
                    || exp_bham != got.birth_ham
                {
                    ok_cl = false;
                }
                let prev_mismatches = case_stats.mismatches;
                case_stats.check(got.pval, exp_pval);
                case_stats.check_opt(got.birth_pval, exp_bpval);
                case_stats.check_opt(got.birth_fold, exp_bfold);
                case_stats.check_opt(got.birth_qave, exp_bqave);
                if case_stats.mismatches > prev_mismatches {
                    ok_cl = false;
                }
            }
        }

        // 3. birth_subs.tsv
        let exp_bs = read_tsv_rows(&c_dir.join("birth_subs.tsv"));
        let mut ok_bs = exp_bs.len() == res.birth_subs.len();
        if ok_bs {
            for (i, row) in exp_bs.iter().enumerate() {
                let got = &res.birth_subs[i];
                let exp_pos: usize = row[0].parse().unwrap();
                let exp_ref = row[1].chars().next().unwrap();
                let exp_sub = row[2].chars().next().unwrap();
                let exp_qual = parse_opt_f64(&row[3]);
                let exp_clust: usize = row[4].parse().unwrap();
                if exp_pos != got.pos
                    || exp_ref != got.ref_nt
                    || exp_sub != got.sub_nt
                    || exp_clust != got.clust
                {
                    ok_bs = false;
                }
                let prev_mismatches = case_stats.mismatches;
                case_stats.check_opt(got.qual, exp_qual);
                if case_stats.mismatches > prev_mismatches {
                    ok_bs = false;
                }
            }
        }

        // 4. map.tsv
        let exp_map = read_tsv_rows(&c_dir.join("map.tsv"));
        let mut ok_map = exp_map.len() == res.map.len();
        if ok_map {
            for (i, row) in exp_map.iter().enumerate() {
                let idx: usize = row[0].parse().unwrap();
                let exp_c = parse_opt_usize(&row[1]);
                if idx != i + 1 || exp_c != res.map[i] {
                    ok_map = false;
                    break;
                }
            }
        }

        // 5. pval.tsv
        let exp_pval = read_tsv_rows(&c_dir.join("pval.tsv"));
        let mut ok_pval = exp_pval.len() == res.pval.len();
        if ok_pval {
            for (i, row) in exp_pval.iter().enumerate() {
                let idx: usize = row[0].parse().unwrap();
                let exp_p: f64 = row[1].parse().unwrap();
                if idx != i + 1 {
                    ok_pval = false;
                }
                let prev_mismatches = case_stats.mismatches;
                case_stats.check(res.pval[i], exp_p);
                if case_stats.mismatches > prev_mismatches {
                    ok_pval = false;
                }
            }
        }

        // 6. trans.tsv
        let exp_trans = read_tsv_rows(&c_dir.join("trans.tsv"));
        let mut ok_trans = exp_trans.len() == 16;
        if ok_trans {
            for (r, row) in exp_trans.iter().enumerate() {
                if row[0] != TRANSITION_NAMES[r] || row.len() - 1 != res.trans[r].len() {
                    ok_trans = false;
                    break;
                }
                for (c, val_str) in row[1..].iter().enumerate() {
                    let exp_v: u64 = val_str.parse().unwrap();
                    if exp_v != res.trans[r][c] {
                        ok_trans = false;
                        break;
                    }
                }
            }
        }

        // 7. clusterquals.tsv
        let exp_cq = read_tsv_rows(&c_dir.join("clusterquals.tsv"));
        let mut ok_cq = exp_cq.len() == res.clusterquals.len();
        if ok_cq {
            for (r, row) in exp_cq.iter().enumerate() {
                let cl_idx: usize = row[0].parse().unwrap();
                let exp_ncol = row.len() - 1;
                if cl_idx != r + 1 || exp_ncol > res.clusterquals[r].len() {
                    ok_cq = false;
                    break;
                }
                for (c, val_str) in row[1..].iter().enumerate() {
                    let exp_v = parse_opt_f64(val_str);
                    let prev_mismatches = case_stats.mismatches;
                    case_stats.check_opt(res.clusterquals[r][c], exp_v);
                    if case_stats.mismatches > prev_mismatches {
                        ok_cq = false;
                    }
                }
                if res.clusterquals[r][exp_ncol..].iter().any(|v| v.is_some()) {
                    ok_cq = false;
                }
            }
        }

        let pf = |b: bool| if b { "PASS" } else { "FAIL" };
        println!(
            "{:<20} {:>7.4} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>6}/{:<7}",
            case_name,
            elapsed,
            pf(ok_den),
            pf(ok_cl),
            pf(ok_bs),
            pf(ok_map),
            pf(ok_pval),
            pf(ok_trans),
            pf(ok_cq),
            case_stats.bitwise_identical,
            case_stats.total,
        );

        if !(ok_den && ok_cl && ok_bs && ok_map && ok_pval && ok_trans && ok_cq) {
            any_failure = true;
        }

        total_stats.total += case_stats.total;
        total_stats.bitwise_identical += case_stats.bitwise_identical;
        total_stats.subnormal_zero_equiv += case_stats.subnormal_zero_equiv;
        if case_stats.max_rel_diff > total_stats.max_rel_diff {
            total_stats.max_rel_diff = case_stats.max_rel_diff;
        }
        total_stats.mismatches += case_stats.mismatches;
    }

    println!(
        "TOTAL floats: {}, bitwise_identical: {}, subnormal_zero_equiv: {}, max_rel_diff: {:.3e}, mismatches: {}, P-births: {}",
        total_stats.total,
        total_stats.bitwise_identical,
        total_stats.subnormal_zero_equiv,
        total_stats.max_rel_diff,
        total_stats.mismatches,
        total_p_births
    );

    assert!(total_p_births >= 2, "expected at least 2 P-births across e_* cases");
    assert!(!any_failure, "one or more baseline_opts cases failed");
    assert_eq!(total_stats.mismatches, 0, "float mismatches detected");
}
