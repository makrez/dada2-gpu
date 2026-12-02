//! Baseline output directory comparator implementing the project's exactness rule:
//! - Exact equality for `denoised.tsv`, `map.tsv`, `trans.tsv`, and integer/string fields
//!   of `clustering.tsv` and `birth_subs.tsv` (masking `birth_from` on `'P'` prior births).
//! - Floating-point fields (`pval.tsv`, `clustering.tsv` pval/birth_pval/birth_fold/birth_qave,
//!   `birth_subs.tsv` qual, `clusterquals.tsv`): bitwise equal, or both `< 1e-300`
//!   (subnormal/zero equivalent), or relative difference `<= 1e-12`.

use std::collections::HashSet;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use anyhow::{bail, Context, Result};
use dada2_core::dada::{parse_priors_from_json_file, read_priors_file, TRANSITION_NAMES};

#[derive(Debug, Default, Clone)]
pub struct FloatStats {
    pub total: usize,
    pub bitwise_identical: usize,
    pub subnormal_zero_equiv: usize,
    pub max_rel_diff: f64,
    pub mismatches: usize,
}

impl FloatStats {
    pub fn check(&mut self, got: f64, exp: f64) {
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

    pub fn check_opt(&mut self, got: Option<f64>, exp: Option<f64>) {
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

#[derive(Debug, Default)]
pub struct CompareReport {
    pub float_stats: FloatStats,
    pub failures: Vec<String>,
}

impl CompareReport {
    pub fn is_pass(&self) -> bool {
        self.failures.is_empty() && self.float_stats.mismatches == 0
    }
}

fn read_tsv_rows(path: &Path) -> Result<Vec<Vec<String>>> {
    let f = File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    let reader = BufReader::new(f);
    let mut rows = Vec::new();
    for (idx, line) in reader.lines().enumerate() {
        let l = line.with_context(|| format!("failed to read {}:{}", path.display(), idx + 1))?;
        if idx == 0 || l.trim().is_empty() {
            continue;
        }
        rows.push(l.split('\t').map(|s| s.to_string()).collect());
    }
    Ok(rows)
}

fn parse_opt_f64(s: &str) -> Result<Option<f64>> {
    if s == "NA" {
        Ok(None)
    } else {
        Ok(Some(
            s.parse::<f64>()
                .with_context(|| format!("invalid f64 {:?}", s))?,
        ))
    }
}

fn parse_opt_u64(s: &str) -> Result<Option<u64>> {
    if s == "NA" {
        Ok(None)
    } else {
        Ok(Some(
            s.parse::<u64>()
                .with_context(|| format!("invalid u64 {:?}", s))?,
        ))
    }
}

fn load_prior_set(exp_dir: &Path) -> Result<HashSet<String>> {
    let mut set = HashSet::new();
    let opts_path = exp_dir.join("opts.json");
    if opts_path.exists() {
        for s in parse_priors_from_json_file(&opts_path)? {
            set.insert(s);
        }
    }
    let priors_txt = exp_dir.join("priors.txt");
    if set.is_empty() && priors_txt.exists() {
        for s in read_priors_file(&priors_txt)? {
            set.insert(s);
        }
    }
    Ok(set)
}

pub fn compare_output_dirs(got_dir: &Path, exp_dir: &Path) -> Result<CompareReport> {
    let mut report = CompareReport::default();
    let priors = load_prior_set(exp_dir)?;

    // 1. denoised.tsv
    {
        let got = read_tsv_rows(&got_dir.join("denoised.tsv"))?;
        let exp = read_tsv_rows(&exp_dir.join("denoised.tsv"))?;
        if got != exp {
            report.failures.push(format!(
                "denoised.tsv mismatch (got {} rows, exp {} rows)",
                got.len(),
                exp.len()
            ));
        }
    }

    // 2. clustering.tsv
    {
        let got = read_tsv_rows(&got_dir.join("clustering.tsv"))?;
        let exp = read_tsv_rows(&exp_dir.join("clustering.tsv"))?;
        if got.len() != exp.len() {
            report.failures.push(format!(
                "clustering.tsv row count mismatch (got {}, exp {})",
                got.len(),
                exp.len()
            ));
        } else {
            for (i, (g, e)) in got.iter().zip(exp.iter()).enumerate() {
                if g.len() < 11 || e.len() < 11 {
                    report.failures.push(format!(
                        "clustering.tsv row {} has < 11 columns",
                        i + 1
                    ));
                    break;
                }
                let g_n0 = g[2].parse::<f64>().unwrap_or(-1.0) as i64;
                let e_n0 = e[2].parse::<f64>().unwrap_or(-2.0) as i64;
                let g_n1 = g[3].parse::<f64>().unwrap_or(-1.0) as i64;
                let e_n1 = e[3].parse::<f64>().unwrap_or(-2.0) as i64;

                let is_prior_birth = i > 0
                    && (priors.contains(&g[0]) || e[6].parse::<isize>().is_ok_and(|v| v < 0));
                let birth_from_ok = is_prior_birth || g[6] == e[6];

                if g[0] != e[0]
                    || g[1] != e[1]
                    || g_n0 != e_n0
                    || g_n1 != e_n1
                    || g[4] != e[4]
                    || !birth_from_ok
                    || g[9] != e[9]
                {
                    report.failures.push(format!(
                        "clustering.tsv exact field mismatch at row {}",
                        i + 1
                    ));
                    break;
                }

                let prev = report.float_stats.mismatches;
                report.float_stats.check(
                    g[5].parse().context("clustering got pval")?,
                    e[5].parse().context("clustering exp pval")?,
                );
                report
                    .float_stats
                    .check_opt(parse_opt_f64(&g[7])?, parse_opt_f64(&e[7])?);
                report
                    .float_stats
                    .check_opt(parse_opt_f64(&g[8])?, parse_opt_f64(&e[8])?);
                report
                    .float_stats
                    .check_opt(parse_opt_f64(&g[10])?, parse_opt_f64(&e[10])?);
                if report.float_stats.mismatches > prev {
                    report.failures.push(format!(
                        "clustering.tsv float mismatch at row {}",
                        i + 1
                    ));
                    break;
                }
            }
        }
    }

    // 3. birth_subs.tsv
    {
        let got = read_tsv_rows(&got_dir.join("birth_subs.tsv"))?;
        let exp = read_tsv_rows(&exp_dir.join("birth_subs.tsv"))?;
        if got.len() != exp.len() {
            report.failures.push(format!(
                "birth_subs.tsv row count mismatch (got {}, exp {})",
                got.len(),
                exp.len()
            ));
        } else {
            for (i, (g, e)) in got.iter().zip(exp.iter()).enumerate() {
                if g.len() < 5 || e.len() < 5 {
                    report.failures.push(format!("birth_subs.tsv row {} < 5 cols", i + 1));
                    break;
                }
                if g[0] != e[0] || g[1] != e[1] || g[2] != e[2] || g[4] != e[4] {
                    report
                        .failures
                        .push(format!("birth_subs.tsv exact mismatch at row {}", i + 1));
                    break;
                }
                let prev = report.float_stats.mismatches;
                report
                    .float_stats
                    .check_opt(parse_opt_f64(&g[3])?, parse_opt_f64(&e[3])?);
                if report.float_stats.mismatches > prev {
                    report
                        .failures
                        .push(format!("birth_subs.tsv float mismatch at row {}", i + 1));
                    break;
                }
            }
        }
    }

    // 4. map.tsv
    {
        let got = read_tsv_rows(&got_dir.join("map.tsv"))?;
        let exp = read_tsv_rows(&exp_dir.join("map.tsv"))?;
        if got != exp {
            report.failures.push(format!(
                "map.tsv mismatch (got {} rows, exp {} rows)",
                got.len(),
                exp.len()
            ));
        }
    }

    // 5. pval.tsv
    {
        let got = read_tsv_rows(&got_dir.join("pval.tsv"))?;
        let exp = read_tsv_rows(&exp_dir.join("pval.tsv"))?;
        if got.len() != exp.len() {
            report.failures.push(format!(
                "pval.tsv row count mismatch (got {}, exp {})",
                got.len(),
                exp.len()
            ));
        } else {
            for (i, (g, e)) in got.iter().zip(exp.iter()).enumerate() {
                if g.len() < 2 || e.len() < 2 || g[0] != e[0] {
                    report
                        .failures
                        .push(format!("pval.tsv index mismatch at row {}", i + 1));
                    break;
                }
                let prev = report.float_stats.mismatches;
                report.float_stats.check(
                    g[1].parse().context("pval got")?,
                    e[1].parse().context("pval exp")?,
                );
                if report.float_stats.mismatches > prev {
                    report
                        .failures
                        .push(format!("pval.tsv float mismatch at row {}", i + 1));
                    break;
                }
            }
        }
    }

    // 6. trans.tsv
    {
        let got = read_tsv_rows(&got_dir.join("trans.tsv"))?;
        let exp = read_tsv_rows(&exp_dir.join("trans.tsv"))?;
        if got.len() != 16 || exp.len() != 16 {
            report.failures.push(format!(
                "trans.tsv row count mismatch (got {}, exp {})",
                got.len(),
                exp.len()
            ));
        } else {
            for (r, (g, e)) in got.iter().zip(exp.iter()).enumerate() {
                if g.len() != e.len() || g[0] != TRANSITION_NAMES[r] || e[0] != TRANSITION_NAMES[r]
                {
                    report
                        .failures
                        .push(format!("trans.tsv header/width mismatch at row {}", r + 1));
                    break;
                }
                let mut ok = true;
                for c in 1..g.len() {
                    if parse_opt_u64(&g[c])? != parse_opt_u64(&e[c])? {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    report
                        .failures
                        .push(format!("trans.tsv count mismatch at row {}", r + 1));
                    break;
                }
            }
        }
    }

    // 7. clusterquals.tsv
    {
        let got = read_tsv_rows(&got_dir.join("clusterquals.tsv"))?;
        let exp = read_tsv_rows(&exp_dir.join("clusterquals.tsv"))?;
        if got.len() != exp.len() {
            report.failures.push(format!(
                "clusterquals.tsv row count mismatch (got {}, exp {})",
                got.len(),
                exp.len()
            ));
        } else {
            for (r, (g, e)) in got.iter().zip(exp.iter()).enumerate() {
                if g.is_empty() || e.is_empty() || g[0] != e[0] {
                    report
                        .failures
                        .push(format!("clusterquals.tsv index mismatch at row {}", r + 1));
                    break;
                }
                let min_cols = g.len().min(e.len());
                let prev = report.float_stats.mismatches;
                for c in 1..min_cols {
                    report
                        .float_stats
                        .check_opt(parse_opt_f64(&g[c])?, parse_opt_f64(&e[c])?);
                }
                for val in &g[min_cols..] {
                    if val != "NA" {
                        report.failures.push(format!(
                            "clusterquals.tsv row {} has non-NA trailing column in got",
                            r + 1
                        ));
                        break;
                    }
                }
                for val in &e[min_cols..] {
                    if val != "NA" {
                        report.failures.push(format!(
                            "clusterquals.tsv row {} has non-NA trailing column in exp",
                            r + 1
                        ));
                        break;
                    }
                }
                if report.float_stats.mismatches > prev {
                    report.failures.push(format!(
                        "clusterquals.tsv float mismatch at row {}",
                        r + 1
                    ));
                    break;
                }
            }
        }
    }

    Ok(report)
}

pub fn validate_or_bail(got_dir: &Path, exp_dir: &Path) -> Result<CompareReport> {
    let report = compare_output_dirs(got_dir, exp_dir)?;
    if !report.is_pass() {
        bail!(
            "validation failed ({} failures, {} float mismatches): {}",
            report.failures.len(),
            report.float_stats.mismatches,
            report.failures.join("; ")
        );
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;

    fn temp_dir(name: &str) -> PathBuf {
        let dir = PathBuf::from("/tmp/opencode/dada2_validate_test").join(name);
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_minimal_dir(dir: &Path, pval: &str, abund: u32) {
        fs::write(
            dir.join("denoised.tsv"),
            format!("index\tsequence\tabundance\n1\tACGT\t{}\n", abund),
        )
        .unwrap();
        fs::write(
            dir.join("clustering.tsv"),
            format!(
                "sequence\tabundance\tn0\tn1\tnunq\tpval\tbirth_from\tbirth_pval\tbirth_fold\tbirth_ham\tbirth_qave\nACGT\t{}\t1\t0\t1\t{}\tNA\tNA\tNA\tNA\tNA\n",
                abund, pval
            ),
        )
        .unwrap();
        fs::write(dir.join("birth_subs.tsv"), "pos\tref\tsub\tqual\tclust\n").unwrap();
        fs::write(dir.join("map.tsv"), "unique_index\tcluster_index\n1\t1\n").unwrap();
        fs::write(dir.join("pval.tsv"), format!("unique_index\tpval\n1\t{}\n", pval)).unwrap();
        let mut trans = String::from("transition\t0\n");
        for name in TRANSITION_NAMES {
            trans.push_str(&format!("{}\t0\n", name));
        }
        fs::write(dir.join("trans.tsv"), trans).unwrap();
        fs::write(dir.join("clusterquals.tsv"), "cluster\tpos1\n1\t30\n").unwrap();
    }

    #[test]
    fn exact_and_subnormal_and_rel_tol_pass() {
        let exp = temp_dir("pass_exp");
        let got = temp_dir("pass_got");
        write_minimal_dir(&exp, "1e-320", 10);
        write_minimal_dir(&got, "0", 10);
        let rep = compare_output_dirs(&got, &exp).unwrap();
        assert!(rep.is_pass());
        assert_eq!(rep.float_stats.subnormal_zero_equiv, 2);

        write_minimal_dir(&exp, "1.0", 10);
        write_minimal_dir(&got, "1.0000000000001", 10);
        assert!(compare_output_dirs(&got, &exp).unwrap().is_pass());
    }

    #[test]
    fn float_and_integer_mismatches_fail() {
        let exp = temp_dir("fail_exp");
        let got = temp_dir("fail_got");
        write_minimal_dir(&exp, "1.0", 10);
        write_minimal_dir(&got, "1.0001", 10);
        assert!(!compare_output_dirs(&got, &exp).unwrap().is_pass());

        write_minimal_dir(&got, "1.0", 11);
        assert!(!compare_output_dirs(&got, &exp).unwrap().is_pass());
    }

    #[test]
    fn missing_file_returns_error() {
        let exp = temp_dir("missing_exp");
        let got = temp_dir("missing_got");
        write_minimal_dir(&exp, "1.0", 10);
        assert!(compare_output_dirs(&got, &exp).is_err());
    }
}
