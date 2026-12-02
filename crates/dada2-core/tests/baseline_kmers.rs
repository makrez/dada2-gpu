use dada2_core::kmers::{
    assign_kmer, assign_kmer8, assign_kmer_order, kmer_dist, kmer_dist_sse2_with_fallback,
    kmer_dist_ssei, kord_dist, kord_dist_ssei, nt2int, KMER_SIZE,
};
use flate2::read::GzDecoder;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

fn parse_c_hex_f64(s: &str) -> f64 {
    let s = s.trim();
    if s == "Inf" {
        return f64::INFINITY;
    }
    if s == "-Inf" {
        return f64::NEG_INFINITY;
    }
    if s == "NaN" || s == "NA" {
        return f64::NAN;
    }
    let (neg, rest) = if let Some(r) = s.strip_prefix('-') {
        (true, r)
    } else if let Some(r) = s.strip_prefix('+') {
        (false, r)
    } else {
        (false, s)
    };
    let rest = rest
        .strip_prefix("0x")
        .or_else(|| rest.strip_prefix("0X"))
        .expect("expected 0x prefix");
    let (mant_str, exp_str) = rest.split_once('p').expect("expected p exponent");
    let exp: i32 = exp_str.parse().expect("bad exponent");

    let (int_part, frac_part) = if let Some((i, f)) = mant_str.split_once('.') {
        (i, f)
    } else {
        (mant_str, "")
    };

    let int_val = u64::from_str_radix(int_part, 16).unwrap_or(0);
    if int_val == 0 && frac_part.chars().all(|c| c == '0') {
        return if neg { -0.0 } else { 0.0 };
    }

    let frac_bits = (frac_part.len() * 4) as i32;
    let frac_val = if frac_part.is_empty() {
        0u64
    } else {
        u64::from_str_radix(frac_part, 16).unwrap()
    };
    let total_mant = (int_val << (frac_part.len() * 4)) | frac_val;
    let total_exp = exp - frac_bits;
    let leading = 63 - total_mant.leading_zeros() as i32;
    let unbiased_exp = total_exp + leading;
    let biased_exp = (unbiased_exp + 1023) as u64;
    let frac = if leading >= 52 {
        let rshift = leading - 52;
        if rshift == 0 {
            total_mant & ((1u64 << 52) - 1)
        } else {
            let half = 1u64 << (rshift - 1);
            let mask = (1u64 << rshift) - 1;
            let rem = total_mant & mask;
            let base = total_mant >> rshift;
            let rounded = if rem > half || (rem == half && (base & 1) == 1) {
                base + 1
            } else {
                base
            };
            rounded & ((1u64 << 52) - 1)
        }
    } else {
        (total_mant << (52 - leading)) & ((1u64 << 52) - 1)
    };
    let val = f64::from_bits((biased_exp << 52) | frac);
    if neg {
        -val
    } else {
        val
    }
}

/// Precedence: full uncompressed fixture, else committed gzip subset, else none.
/// Returns (path, is_gzip).
fn resolve_kmer_fixture() -> Option<(PathBuf, bool)> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("tests")
        .join("baseline")
        .join("unit");
    let full = dir.join("kmer_dist.tsv");
    if full.exists() {
        return Some((full, false));
    }
    let subset = dir.join("kmer_dist_subset.tsv.gz");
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
fn test_baseline_kmers_bitwise() {
    let (path, gz) = match resolve_kmer_fixture() {
        Some(x) => x,
        None => {
            println!(
                "SKIP test_baseline_kmers_bitwise: no fixture found (looked for \
                 tests/baseline/unit/kmer_dist.tsv and tests/baseline/unit/kmer_dist_subset.tsv.gz). \
                 Regenerate with: KMER_SUBSET_ROWS=1000 Rscript scripts/r/export_unit_baseline.R \
                 (or run without KMER_SUBSET_ROWS for the full fixture)."
            );
            return;
        }
    };
    println!(
        "baseline_kmers: using {} fixture: {}",
        if gz { "SUBSET (gzip)" } else { "FULL" },
        path.display()
    );
    let mut lines = open_fixture(&path, gz).lines();
    let header = lines.next().unwrap().unwrap();
    assert_eq!(
        header,
        "seq1\tseq2\tlen1\tlen2\tkmer_dist\tkmer_dist_hex\tkord_sse0\tkord_sse0_hex\tkord_sse1\tkord_sse1_hex\tkord_sse2\tkord_sse2_hex"
    );

    let mut total = 0usize;
    let mut kmer_exact = 0usize;
    let mut kmer_ssei_exact = 0usize;
    let mut kmer_sse2_exact = 0usize;
    let mut kord0_exact = 0usize;
    let mut kord1_exact = 0usize;
    let mut kord2_exact = 0usize;

    for line in lines {
        let line = line.unwrap();
        if line.trim().is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        assert_eq!(cols.len(), 12);

        let s1 = nt2int(cols[0].as_bytes()).unwrap();
        let s2 = nt2int(cols[1].as_bytes()).unwrap();
        let len1: usize = cols[2].parse().unwrap();
        let len2: usize = cols[3].parse().unwrap();
        assert_eq!(s1.len(), len1);
        assert_eq!(s2.len(), len2);

        let exp_kmer = parse_c_hex_f64(cols[5]);
        let exp_kord0 = parse_c_hex_f64(cols[7]);
        let exp_kord1 = parse_c_hex_f64(cols[9]);
        let exp_kord2 = parse_c_hex_f64(cols[11]);

        let kv16_1 = assign_kmer(&s1, KMER_SIZE).unwrap();
        let kv16_2 = assign_kmer(&s2, KMER_SIZE).unwrap();
        let kv8_1 = assign_kmer8(&s1, KMER_SIZE).unwrap();
        let kv8_2 = assign_kmer8(&s2, KMER_SIZE).unwrap();
        let ko1 = assign_kmer_order(&s1, KMER_SIZE).unwrap();
        let ko2 = assign_kmer_order(&s2, KMER_SIZE).unwrap();

        let got_kmer = kmer_dist(&kv16_1, len1, &kv16_2, len2, KMER_SIZE);
        let got_kmer_ssei = kmer_dist_ssei(&kv16_1, len1, &kv16_2, len2, KMER_SIZE);
        let got_kmer_sse2 =
            kmer_dist_sse2_with_fallback(&kv8_1, &kv16_1, len1, &kv8_2, &kv16_2, len2, KMER_SIZE);
        let got_kord0 = kord_dist(&ko1, len1, &ko2, len2, KMER_SIZE);
        let got_kord1 = kord_dist_ssei(&ko1, len1, &ko2, len2, KMER_SIZE);

        total += 1;
        if got_kmer.to_bits() == exp_kmer.to_bits() {
            kmer_exact += 1;
        }
        if got_kmer_ssei.to_bits() == exp_kmer.to_bits() {
            kmer_ssei_exact += 1;
        }
        if got_kmer_sse2.to_bits() == exp_kmer.to_bits() {
            kmer_sse2_exact += 1;
        }
        if got_kord0.to_bits() == exp_kord0.to_bits() {
            kord0_exact += 1;
        }
        if got_kord1.to_bits() == exp_kord1.to_bits() {
            kord1_exact += 1;
        }
        // evaluate.cpp:kord_dist only dispatches to kord_dist_SSEi when SSE == 1;
        // SSE == 2 falls through to scalar kord_dist.
        if got_kord0.to_bits() == exp_kord2.to_bits() {
            kord2_exact += 1;
        }
    }

    eprintln!(
        "kmers baseline: total={}, kmer_dist={}/{}, kmer_ssei={}/{}, kmer_sse2={}/{}, kord0={}/{}, kord1(SSEi)={}/{}, kord2(wrapper->scalar)={}/{}",
        total,
        kmer_exact, total,
        kmer_ssei_exact, total,
        kmer_sse2_exact, total,
        kord0_exact, total,
        kord1_exact, total,
        kord2_exact, total
    );

    if gz {
        // Subset fixture: identical bitwise standard, just fewer rows.
        assert!(total > 0, "subset fixture contained no rows");
        println!("baseline_kmers: SUBSET verified {} rows", total);
    } else {
        assert_eq!(total, 5000);
        println!("baseline_kmers: FULL verified {} rows", total);
    }
    assert_eq!(kmer_exact, total);
    assert_eq!(kmer_ssei_exact, total);
    assert_eq!(kmer_sse2_exact, total);
    assert_eq!(kord0_exact, total);
    assert_eq!(kord1_exact, total);
    assert_eq!(kord2_exact, total);
}
