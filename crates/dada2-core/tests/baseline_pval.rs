use dada2_core::pval::ppois;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;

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

    // Reconstruct exact value using ldexp-equivalent scaling in f64:
    // mantissa has <= 14 hex digits (56 bits), so build exact integer + shift.
    let frac_bits = (frac_part.len() * 4) as i32;
    let frac_val = if frac_part.is_empty() {
        0u64
    } else {
        u64::from_str_radix(frac_part, 16).unwrap()
    };
    let total_mant = (int_val << (frac_part.len() * 4)) | frac_val;
    let total_exp = exp - frac_bits;

    // Normalize total_mant into IEEE-754 f64
    let leading = 63 - total_mant.leading_zeros() as i32;
    let unbiased_exp = total_exp + leading;
    let bits: u64 = if unbiased_exp >= 1024 {
        0x7ff0_0000_0000_0000
    } else if unbiased_exp <= -1023 {
        // Subnormal
        let shift = -1022 - total_exp;
        let mant = if shift >= 53 {
            // shift right
            let rshift = shift - 52;
            if rshift >= 64 {
                0
            } else {
                total_mant >> rshift
            }
        } else {
            let lshift = 52 - shift;
            total_mant << lshift
        };
        // Round to nearest even if any bits were shifted out
        let rshift = leading - (52 + (unbiased_exp + 1022));
        if rshift > 0 && rshift < 64 {
            let half = 1u64 << (rshift - 1);
            let mask = (1u64 << rshift) - 1;
            let rem = total_mant & mask;
            let base = total_mant >> rshift;
            if rem > half || (rem == half && (base & 1) == 1) {
                base + 1
            } else {
                base
            }
        } else {
            mant
        }
    } else {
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
        (biased_exp << 52) | frac
    };
    let val = f64::from_bits(bits);
    if neg {
        -val
    } else {
        val
    }
}

#[test]
fn test_baseline_ppois() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("tests")
        .join("baseline")
        .join("unit")
        .join("ppois.tsv");
    let file = File::open(&path).expect("tests/baseline/unit/ppois.tsv must exist");
    let mut lines = BufReader::new(file).lines();
    let header = lines.next().unwrap().unwrap();
    assert_eq!(header, "reads\tE\tE_hex\tppois_upper\tppois_upper_hex");

    let mut total = 0usize;
    let mut bitwise_exact = 0usize;
    let mut subnormal_zero_equiv = 0usize;
    let mut max_rel_diff = 0.0f64;
    let mut mismatches = Vec::new();

    for line in lines {
        let line = line.unwrap();
        if line.trim().is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        assert_eq!(cols.len(), 5);
        let reads: i32 = cols[0].parse().unwrap();
        let e = parse_c_hex_f64(cols[2]);
        let expected = parse_c_hex_f64(cols[4]);

        let got = ppois((reads - 1) as f64, e, false, false);
        total += 1;

        if got.to_bits() == expected.to_bits() {
            bitwise_exact += 1;
            continue;
        }

        let got_norm = if got.abs() < 1e-300 { 0.0 } else { got };
        let exp_norm = if expected.abs() < 1e-300 {
            0.0
        } else {
            expected
        };
        if got_norm == 0.0 && exp_norm == 0.0 {
            subnormal_zero_equiv += 1;
            continue;
        }

        let denom = exp_norm.abs().max(got_norm.abs());
        let rel = (got_norm - exp_norm).abs() / denom;
        if rel > max_rel_diff {
            max_rel_diff = rel;
        }
        if rel > 1e-12 || !rel.is_finite() {
            mismatches.push((reads, e, expected, got, rel));
        }
    }

    eprintln!(
        "ppois baseline: total={}, bitwise_exact={}/{}, subnormal_zero_equiv={}, max_rel_diff={:e}, mismatches={}",
        total,
        bitwise_exact,
        total,
        subnormal_zero_equiv,
        max_rel_diff,
        mismatches.len()
    );
    if !mismatches.is_empty() {
        for (r, e, exp, got, rel) in mismatches.iter().take(10) {
            eprintln!(
                "  MISMATCH reads={} E={:e} expected={:.17e} ({:#018x}) got={:.17e} ({:#018x}) rel={:e}",
                r, e, exp, exp.to_bits(), got, got.to_bits(), rel
            );
        }
    }
    assert!(total >= 5000, "expected >= 5000 pairs, got {}", total);
    assert!(
        mismatches.is_empty(),
        "{} pairs exceeded 1e-12 relative tolerance (max rel diff {:e})",
        mismatches.len(),
        max_rel_diff
    );
}
