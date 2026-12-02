use dada2_core::derep::derep_fastq;
use std::fs;
use std::path::PathBuf;

fn baseline_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("tests")
        .join("baseline")
}

#[test]
fn test_baseline_derep_all_samples() {
    let root = baseline_dir();
    let mut samples: Vec<PathBuf> = fs::read_dir(&root)
        .expect("tests/baseline directory must exist")
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.is_dir() && p.file_name().is_some_and(|n| n != "unit"))
        .collect();
    samples.sort();

    assert_eq!(
        samples.len(),
        10,
        "Expected 10 baseline samples in {}",
        root.display()
    );

    for s_dir in samples {
        let sample_name = s_dir.file_name().unwrap().to_string_lossy().to_string();
        let fq_path = s_dir.join("filtered.fastq.gz");
        let res = derep_fastq(&fq_path)
            .unwrap_or_else(|e| panic!("[{}] derep_fastq failed: {}", sample_name, e));

        // 1. Compare derep_uniques.tsv
        let unq_txt = fs::read_to_string(s_dir.join("derep_uniques.tsv")).unwrap();
        let mut unq_lines = unq_txt.lines();
        assert_eq!(unq_lines.next().unwrap(), "index\tsequence\tabundance");
        let mut ref_unq_count = 0usize;
        for (i, line) in unq_lines.enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            ref_unq_count += 1;
            let cols: Vec<&str> = line.split('\t').collect();
            assert_eq!(cols.len(), 3, "[{}] bad derep_uniques row", sample_name);
            let idx: usize = cols[0].parse().unwrap();
            let seq = cols[1].as_bytes();
            let abund: usize = cols[2].parse().unwrap();
            assert_eq!(idx, i + 1);
            assert_eq!(
                res.uniques[i].sequence.as_slice(),
                seq,
                "[{}] sequence mismatch at unique {}",
                sample_name,
                i + 1
            );
            assert_eq!(
                res.uniques[i].abundance,
                abund,
                "[{}] abundance mismatch at unique {}",
                sample_name,
                i + 1
            );
        }
        assert_eq!(
            res.uniques.len(),
            ref_unq_count,
            "[{}] unique count mismatch",
            sample_name
        );

        // 2. Compare derep_quals.tsv
        let quals_txt = fs::read_to_string(s_dir.join("derep_quals.tsv")).unwrap();
        let mut q_lines = quals_txt.lines();
        assert_eq!(q_lines.next().unwrap(), "index\tquals");
        let mut max_abs_diff: f64 = 0.0;
        let mut q_rows = 0usize;
        for (i, line) in q_lines.enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            q_rows += 1;
            let cols: Vec<&str> = line.split('\t').collect();
            assert_eq!(cols.len(), 2);
            let idx: usize = cols[0].parse().unwrap();
            assert_eq!(idx, i + 1);
            let ref_quals: Vec<f64> = cols[1]
                .split(',')
                .map(|s| s.parse::<f64>().unwrap())
                .collect();
            assert_eq!(
                res.uniques[i].quals.len(),
                ref_quals.len(),
                "[{}] quals length mismatch at unique {}",
                sample_name,
                i + 1
            );
            for (pos, (&got, &expected)) in
                res.uniques[i].quals.iter().zip(ref_quals.iter()).enumerate()
            {
                let diff = (got - expected).abs();
                if diff > max_abs_diff {
                    max_abs_diff = diff;
                }
                if got != expected {
                    panic!(
                        "[{}] qual mismatch at unique {}, pos {}: got {:.17} vs expected {:.17} (diff={})",
                        sample_name,
                        i + 1,
                        pos + 1,
                        got,
                        expected,
                        diff
                    );
                }
            }
        }
        assert_eq!(q_rows, ref_unq_count);

        // 3. Compare derep_map.tsv
        let map_txt = fs::read_to_string(s_dir.join("derep_map.tsv")).unwrap();
        let mut m_lines = map_txt.lines();
        assert_eq!(m_lines.next().unwrap(), "read_index\tunique_index");
        let mut m_rows = 0usize;
        for (i, line) in m_lines.enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            m_rows += 1;
            let cols: Vec<&str> = line.split('\t').collect();
            assert_eq!(cols.len(), 2);
            let r_idx: usize = cols[0].parse().unwrap();
            let u_idx: usize = cols[1].parse().unwrap();
            assert_eq!(r_idx, i + 1);
            assert_eq!(
                res.map[i],
                Some(u_idx),
                "[{}] map mismatch at read {}",
                sample_name,
                i + 1
            );
        }
        assert_eq!(res.map.len(), m_rows);

        eprintln!(
            "[{}] uniques={}: order/abund=EXACT, quals=EXACT (max_abs_diff={:.3e}), map=EXACT (reads={})",
            sample_name,
            res.uniques.len(),
            max_abs_diff,
            res.map.len()
        );
    }
}
