use dada2_core::align::{
    make_score_matrix, nwalign, nwalign_endsfree, nwalign_endsfree_homo, nwalign_vectorized2,
};
use dada2_core::kmers::nt2int;
use flate2::read::GzDecoder;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

/// Precedence: full uncompressed fixture, else committed gzip subset, else none.
/// Returns (path, is_gzip).
fn resolve_align_fixture() -> Option<(PathBuf, bool)> {
    let dir = repo_root().join("tests/baseline/unit");
    let full = dir.join("align.tsv");
    if full.exists() {
        return Some((full, false));
    }
    let subset = dir.join("align_subset.tsv.gz");
    if subset.exists() {
        return Some((subset, true));
    }
    None
}

fn open_fixture(path: &Path, gz: bool) -> Box<dyn BufRead> {
    let file = File::open(path).expect("open fixture");
    if gz {
        Box::new(BufReader::new(GzDecoder::new(file)))
    } else {
        Box::new(BufReader::new(file))
    }
}

#[test]
fn baseline_align_matches_r_exact() {
    let (path, gz) = match resolve_align_fixture() {
        Some(x) => x,
        None => {
            println!(
                "SKIP baseline_align_matches_r_exact: no fixture found (looked for \
                 tests/baseline/unit/align.tsv and tests/baseline/unit/align_subset.tsv.gz). \
                 Regenerate with: ALIGN_SUBSET_PAIRS=100 Rscript scripts/r/export_align_baseline.R \
                 (or run without ALIGN_SUBSET_PAIRS for the full fixture)."
            );
            return;
        }
    };
    println!(
        "baseline_align: using {} fixture: {}",
        if gz { "SUBSET (gzip)" } else { "FULL" },
        path.display()
    );
    let mut lines = open_fixture(&path, gz).lines();
    let header = lines.next().expect("header").expect("read header");
    let cols: Vec<&str> = header.split('\t').collect();
    assert_eq!(
        cols,
        [
            "param_set",
            "method",
            "sample",
            "match",
            "mismatch",
            "gap_p",
            "homo_gap_p",
            "band",
            "endsfree",
            "s1",
            "s2",
            "al0",
            "al1"
        ]
    );

    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut total = 0usize;

    for (line_idx, line_res) in lines.enumerate() {
        let line = line_res.expect("read line");
        if line.is_empty() {
            continue;
        }
        let fields: Vec<&str> = line.split('\t').collect();
        assert_eq!(fields.len(), 13, "row {} column count", line_idx + 2);

        let param_set = fields[0];
        let method = fields[1];
        let sample = fields[2];
        let match_score: i32 = fields[3].parse().unwrap();
        let mismatch: i32 = fields[4].parse().unwrap();
        let gap_p: i32 = fields[5].parse().unwrap();
        let homo_gap_p: i32 = fields[6].parse().unwrap();
        let band: i32 = fields[7].parse().unwrap();
        let endsfree: bool = fields[8] == "TRUE";
        let s1 = nt2int(fields[9].as_bytes()).unwrap();
        let s2 = nt2int(fields[10].as_bytes()).unwrap();
        let exp_al0 = fields[11];
        let exp_al1 = fields[12];

        let al = match method {
            "C_nwalign" => {
                let score = make_score_matrix(match_score, mismatch);
                if endsfree {
                    if gap_p == homo_gap_p {
                        nwalign_endsfree(&s1, &s2, &score, gap_p, band).unwrap()
                    } else {
                        nwalign_endsfree_homo(&s1, &s2, &score, gap_p, homo_gap_p, band).unwrap()
                    }
                } else {
                    nwalign(&s1, &s2, &score, gap_p, band).unwrap()
                }
            }
            "C_nwvec" => {
                let end_gap_p = if endsfree { 0 } else { gap_p as i16 };
                nwalign_vectorized2(
                    &s1,
                    &s2,
                    match_score as i16,
                    mismatch as i16,
                    gap_p as i16,
                    end_gap_p,
                    band,
                )
                .unwrap()
            }
            other => panic!("unknown method: {}", other),
        };

        let (got_al0, got_al1) = al.to_nt_strings().unwrap();
        assert_eq!(
            got_al0, exp_al0,
            "al0 mismatch at row {} ({}, {})",
            line_idx + 2,
            param_set,
            sample
        );
        assert_eq!(
            got_al1, exp_al1,
            "al1 mismatch at row {} ({}, {})",
            line_idx + 2,
            param_set,
            sample
        );

        *counts.entry(param_set.to_string()).or_insert(0) += 1;
        total += 1;
    }

    if gz {
        // Subset fixture: identical bitwise standard, just fewer rows. All six
        // parameter sets must be present with equal counts.
        assert!(total > 0, "subset fixture contained no rows");
        assert_eq!(counts.len(), 6, "expected all 6 parameter sets");
        let per_set = total / 6;
        assert_eq!(per_set * 6, total);
        for (k, v) in &counts {
            assert_eq!(*v, per_set, "unexpected count for {}", k);
        }
        println!(
            "baseline_align: SUBSET verified {} rows ({} per parameter set)",
            total, per_set
        );
    } else {
        assert_eq!(total, 16_632);
        for (k, v) in &counts {
            assert_eq!(*v, 2_772, "unexpected count for {}", k);
        }
        println!("baseline_align: FULL verified {} rows", total);
    }
}
