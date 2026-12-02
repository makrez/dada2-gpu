//! Error-matrix padding and transition-probability (`lambda`) calculation,
//! ported from `upstream/dada2-1.40.0/src/pval.cpp:91-197` and
//! `upstream/dada2-1.40.0/R/dada.R:303-313`.

use anyhow::{bail, Context, Result};

use crate::align::Alignment;
use crate::containers::Raw;
use crate::subs::Sub;

/// Number of rows in DADA2's transition error matrix (`4 x 4` nucleotide transitions).
pub const ERR_NROW: usize = 16;

/// Extend a row-major `16 x ncol` error matrix if `ncol < qmax + 1` by repeating
/// the last column (`ncol - 1`) up to column index `qmax` (`R/dada.R:303-313`).
pub fn pad_err_matrix(err: &[f64], ncol: usize, qmax: usize) -> Result<(Vec<f64>, usize)> {
    if ncol == 0 {
        bail!("error matrix must have at least 1 column");
    }
    if err.len() != ERR_NROW * ncol {
        bail!(
            "error matrix length {} does not match 16 x {}",
            err.len(),
            ncol
        );
    }
    let target_ncol = qmax + 1;
    if ncol >= target_ncol {
        return Ok((err.to_vec(), ncol));
    }

    let mut padded = Vec::with_capacity(ERR_NROW * target_ncol);
    for row in 0..ERR_NROW {
        let row_start = row * ncol;
        let row_slice = &err[row_start..row_start + ncol];
        padded.extend_from_slice(row_slice);
        let last = row_slice[ncol - 1];
        padded.resize(padded.len() + (target_ncol - ncol), last);
    }
    Ok((padded, target_ncol))
}

/// Compute `lambda` from a row-major `16 x ncol` error lookup table (`err_mat[row * ncol + col]`).
///
/// Multiplies `err_mat` entries across positions `0..raw.length` in exact forward order.
/// Returns `0.0` when `sub` is `None` (outside k-mer threshold).
///
/// Source: `compute_lambda_ts` in `upstream/dada2-1.40.0/src/pval.cpp:144-197`.
pub fn compute_lambda_ts(
    raw: &Raw,
    sub: Option<&Sub>,
    ncol: usize,
    err_mat: &[f64],
    use_quals: bool,
) -> Result<f64> {
    compute_lambda_from_sub_slices(&raw.seq, raw.qual.as_deref(), sub, ncol, err_mat, use_quals)
}

/// Slice-based variant of [`compute_lambda_ts`] for SoA / `SeqStore` inputs.
pub fn compute_lambda_from_sub_slices(
    seq1: &[u8],
    qual1: Option<&[u8]>,
    sub: Option<&Sub>,
    ncol: usize,
    err_mat: &[f64],
    use_quals: bool,
) -> Result<f64> {
    let sub = match sub {
        Some(s) => s,
        None => return Ok(0.0),
    };

    if ncol == 0 {
        bail!("error matrix must have at least 1 column");
    }
    if err_mat.len() != ERR_NROW * ncol {
        bail!(
            "error matrix length {} does not match 16 x {}",
            err_mat.len(),
            ncol
        );
    }

    let len1 = seq1.len();
    let mut tvec = vec![0usize; len1];
    let mut qind = vec![0usize; len1];

    let quals = if use_quals {
        Some(qual1.context("use_quals=true requires Raw::qual to be present")?)
    } else {
        None
    };

    for pos1 in 0..len1 {
        let b1 = seq1[pos1];
        if !(1..=4).contains(&b1) {
            bail!("Non-ACGT sequences in compute_lambda.");
        }
        let nti1 = (b1 - 1) as usize;
        tvec[pos1] = nti1 * 4 + nti1;

        let q = match quals {
            Some(qvec) => qvec[pos1] as usize,
            None => 0,
        };
        if q > ncol - 1 {
            bail!(
                "Rounded quality ({}) exceeded range of err lookup table (ncol={}).",
                q,
                ncol
            );
        }
        qind[pos1] = q;
    }

    for s in 0..sub.nsubs {
        let pos0 = sub.pos[s] as usize;
        if pos0 >= sub.len0 {
            bail!("CL: Bad pos0: {} (len0={}).", pos0, sub.len0);
        }
        let pos1 = sub.map[pos0] as usize;
        if pos1 >= len1 {
            bail!("CL: Bad pos1: {} (len1={}).", pos1, len1);
        }

        let b0 = sub.nt0[s];
        let b1 = sub.nt1[s];
        if !(1..=4).contains(&b0) || !(1..=4).contains(&b1) {
            bail!("Non-ACGT substitution in compute_lambda: ({}, {}).", b0, b1);
        }
        let nti0 = (b0 - 1) as usize;
        let nti1 = (b1 - 1) as usize;
        tvec[pos1] = nti0 * 4 + nti1;
    }

    let mut lambda = 1.0_f64;
    for pos1 in 0..len1 {
        lambda *= err_mat[tvec[pos1] * ncol + qind[pos1]];
    }

    if !(0.0..=1.0).contains(&lambda) {
        bail!("Bad lambda: {}", lambda);
    }

    Ok(lambda)
}

/// Fused computation of `(lambda, hamming)` directly from an optional [`Alignment`]
/// and target sequence/quality slices, without allocating a [`Sub`] or temporary buffers.
///
/// Produces bitwise-identical `lambda` and exact `hamming` (`sub.nsubs`) compared to
/// `al2subs` + `compute_lambda_ts`.
pub fn compute_lambda_and_hamming_from_alignment(
    al: Option<&Alignment>,
    seq1: &[u8],
    qual1: Option<&[u8]>,
    ncol: usize,
    err_mat: &[f64],
    use_quals: bool,
) -> Result<(f64, Option<u32>)> {
    let al = match al {
        Some(a) => a,
        None => return Ok((0.0, None)),
    };

    if ncol == 0 {
        bail!("error matrix must have at least 1 column");
    }
    if err_mat.len() != ERR_NROW * ncol {
        bail!(
            "error matrix length {} does not match 16 x {}",
            err_mat.len(),
            ncol
        );
    }

    let quals = if use_quals {
        Some(qual1.context("use_quals=true requires Raw::qual to be present")?)
    } else {
        None
    };

    let len1 = seq1.len();
    let mut lambda = 1.0_f64;
    let mut hamming = 0u32;
    let mut pos1 = 0usize;

    for (&a0, &a1) in al.al0.iter().zip(al.al1.iter()) {
        let is_nt1 = matches!(a1, 1..=5);
        if !is_nt1 {
            continue;
        }
        if !(1..=4).contains(&a1) {
            bail!("Non-ACGT sequences in compute_lambda.");
        }
        let q = match quals {
            Some(qvec) => qvec[pos1] as usize,
            None => 0,
        };
        if q > ncol - 1 {
            bail!(
                "Rounded quality ({}) exceeded range of err lookup table (ncol={}).",
                q,
                ncol
            );
        }

        let is_nt0 = matches!(a0, 1..=5);
        let b0 = if is_nt0 && a0 != a1 && a0 != 5 {
            hamming += 1;
            a0
        } else {
            a1
        };

        let nti0 = (b0 - 1) as usize;
        let nti1 = (a1 - 1) as usize;
        lambda *= err_mat[(nti0 * 4 + nti1) * ncol + q];
        pos1 += 1;
    }

    if pos1 != len1 {
        bail!(
            "alignment query length {} does not match seq1 length {}",
            pos1,
            len1
        );
    }

    if !(0.0..=1.0).contains(&lambda) {
        bail!("Bad lambda: {}", lambda);
    }

    Ok((lambda, Some(hamming)))
}

/// Compute `lambda` from a row-major `16 x ncol` error matrix.
///
/// Source: `compute_lambda` in `upstream/dada2-1.40.0/src/pval.cpp:92-141`.
pub fn compute_lambda(
    raw: &Raw,
    sub: Option<&Sub>,
    err_mat: &[f64],
    ncol: usize,
    use_quals: bool,
) -> Result<f64> {
    compute_lambda_ts(raw, sub, ncol, err_mat, use_quals)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::subs::sub_new;

    #[test]
    fn pad_err_matrix_repeats_last_column() {
        let mut err = vec![0.0_f64; 16 * 3];
        for r in 0..16 {
            err[r * 3] = (r as f64) + 0.1;
            err[r * 3 + 1] = (r as f64) + 0.2;
            err[r * 3 + 2] = (r as f64) + 0.3;
        }
        let (padded, ncol) = pad_err_matrix(&err, 3, 4).unwrap();
        assert_eq!(ncol, 5);
        assert_eq!(padded.len(), 16 * 5);
        for r in 0..16 {
            assert_eq!(padded[r * 5], (r as f64) + 0.1);
            assert_eq!(padded[r * 5 + 1], (r as f64) + 0.2);
            assert_eq!(padded[r * 5 + 2], (r as f64) + 0.3);
            assert_eq!(padded[r * 5 + 3], (r as f64) + 0.3);
            assert_eq!(padded[r * 5 + 4], (r as f64) + 0.3);
        }

        // No-op when ncol >= qmax + 1
        let (same, same_ncol) = pad_err_matrix(&err, 3, 2).unwrap();
        assert_eq!(same_ncol, 3);
        assert_eq!(same, err);
    }

    #[test]
    fn compute_lambda_none_sub_is_zero() {
        let raw = Raw::new(b"ACGTAC", Some(&[30.0; 6]), 1, false).unwrap();
        let err = vec![0.25_f64; 16 * 41];
        let lam = compute_lambda_ts(&raw, None, 41, &err, true).unwrap();
        assert_eq!(lam, 0.0);
    }

    #[test]
    fn compute_lambda_exact_product_with_gap_and_sub() {
        // ref:  ACGTACGT (len 8)
        // raw1: AGGT-CGT (len 7: pos 1: C->G, pos 4: A deleted -> gap in raw1)
        // quals: [1, 2, 1, 1, 1, 1, 1] -> ncol = 3
        let raw0 = Raw::new(b"ACGTACGT", Some(&[1.0; 8]), 100, false).unwrap();
        let raw1 =
            Raw::new(b"AGGTCGT", Some(&[1.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0]), 5, false).unwrap();
        let sub = sub_new(&raw0, &raw1, 5, -4, -8, -1, false, 1.0, 16, false, 2, false)
            .unwrap()
            .unwrap();
        assert_eq!(sub.nsubs, 1);

        // 16 x 3 error matrix
        let ncol = 3;
        let mut err = vec![0.0_f64; 16 * ncol];
        // Self-transitions: A->A=0, C->C=5, G->G=10, T->T=15
        err[1] = 0.99; // A->A @ q=1
        err[10 * ncol + 1] = 0.98; // G->G @ q=1
        err[15 * ncol + 1] = 0.97; // T->T @ q=1
        err[5 * ncol + 1] = 0.96; // C->C @ q=1
                                  // Substitution C->G = 1*4 + 2 = 6 @ q=2
        err[6 * ncol + 2] = 0.01;

        let lam = compute_lambda_ts(&raw1, Some(&sub), ncol, &err, true).unwrap();
        let expected = 1.0_f64 * 0.99 * 0.01 * 0.98 * 0.97 * 0.96 * 0.98 * 0.97;
        assert_eq!(lam.to_bits(), expected.to_bits());
    }

    #[test]
    fn compute_lambda_errors_when_qual_exceeds_ncol() {
        let raw0 = Raw::new(b"ACGTAC", Some(&[10.0; 6]), 10, false).unwrap();
        let raw1 = Raw::new(b"ACGTAC", Some(&[40.0; 6]), 5, false).unwrap();
        let sub = sub_new(&raw0, &raw1, 5, -4, -8, -1, false, 1.0, 16, false, 2, false)
            .unwrap()
            .unwrap();
        let err = vec![0.5_f64; 16 * 40]; // max col = 39 < 40
        assert!(compute_lambda_ts(&raw1, Some(&sub), 40, &err, true).is_err());
    }
}
