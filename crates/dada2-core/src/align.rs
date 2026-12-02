//! Sequence alignment functions, ported from
//! `upstream/dada2-1.40.0/src/nwalign_endsfree.cpp` and
//! `upstream/dada2-1.40.0/src/nwalign_vectorized.cpp`.

use anyhow::{bail, Result};

use crate::containers::Raw;
use crate::kmers::{
    int2nt, kmer_dist, kmer_dist_ssei, kmer_dist_ssei_8, kord_dist, kord_dist_ssei, KMER_SIZE,
};

/// Pairwise alignment represented as two integer-encoded sequences (`1..=5` and `b'-'`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Alignment {
    pub al0: Vec<u8>,
    pub al1: Vec<u8>,
}

impl Alignment {
    /// Convert integer-encoded aligned sequences back to ASCII (`A`/`C`/`G`/`T`/`N`/`-`).
    pub fn to_nt_strings(&self) -> Result<(String, String)> {
        let s0 = String::from_utf8(int2nt(&self.al0)?)?;
        let s1 = String::from_utf8(int2nt(&self.al1)?)?;
        Ok((s0, s1))
    }
}

/// Dispatch path taken by `raw_align`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlignPath {
    KmerFiltered,
    Gapless,
    Vectorized,
    Homo,
    EndsFree,
}

/// Build the 4x4 nucleotide substitution score matrix from `match_score` and `mismatch`.
#[inline]
pub fn make_score_matrix(match_score: i32, mismatch: i32) -> [[i32; 4]; 4] {
    let mut score = [[mismatch; 4]; 4];
    for (i, row) in score.iter_mut().enumerate() {
        row[i] = match_score;
    }
    score
}

/// Banded Needleman-Wunsch alignment without free end gaps (`endsfree = FALSE`).
///
/// Source: `nwalign` in `upstream/dada2-1.40.0/src/nwalign_endsfree.cpp:403-537`.
pub fn nwalign(
    s1: &[u8],
    s2: &[u8],
    score: &[[i32; 4]; 4],
    gap_p: i32,
    band: i32,
) -> Result<Alignment> {
    let len1 = s1.len();
    let len2 = s2.len();
    let nrow = len1 + 1;
    let ncol = len2 + 1;

    let mut d = vec![0i32; nrow * ncol];
    let mut p = vec![0u8; nrow * ncol];

    d[0] = 0;
    p[0] = 0;

    for i in 1..=len1 {
        d[i * ncol] = d[(i - 1) * ncol] + gap_p;
        p[i * ncol] = 3;
    }

    for j in 1..=len2 {
        d[j] = d[j - 1] + gap_p;
        p[j] = 2;
    }

    let (lband, rband) = compute_bands(len1, len2, band);
    fill_band_boundaries(&mut d, len1, len2, ncol, band, lband, rband);

    for i in 1..=len1 {
        let (l, r) = row_bounds(i, len2, band, lband, rband);
        for j in l..=r {
            let left = d[i * ncol + j - 1] + gap_p;
            let up = d[(i - 1) * ncol + j] + gap_p;
            let diag = d[(i - 1) * ncol + j - 1] + lookup_score(score, s1[i - 1], s2[j - 1])?;

            if up >= diag && up >= left {
                d[i * ncol + j] = up;
                p[i * ncol + j] = 3;
            } else if left >= diag {
                d[i * ncol + j] = left;
                p[i * ncol + j] = 2;
            } else {
                d[i * ncol + j] = diag;
                p[i * ncol + j] = 1;
            }
        }
    }

    traceback_2d(s1, s2, &p, ncol)
}

/// Banded ends-free Needleman-Wunsch alignment.
///
/// Source: `nwalign_endsfree` in `upstream/dada2-1.40.0/src/nwalign_endsfree.cpp:76-216`.
pub fn nwalign_endsfree(
    s1: &[u8],
    s2: &[u8],
    score: &[[i32; 4]; 4],
    gap_p: i32,
    band: i32,
) -> Result<Alignment> {
    let len1 = s1.len();
    let len2 = s2.len();
    let nrow = len1 + 1;
    let ncol = len2 + 1;

    let mut d = vec![0i32; nrow * ncol];
    let mut p = vec![0u8; nrow * ncol];

    for i in 0..=len1 {
        d[i * ncol] = 0;
        p[i * ncol] = 3;
    }

    for j in 0..=len2 {
        d[j] = 0;
        p[j] = 2;
    }

    let (lband, rband) = compute_bands(len1, len2, band);
    fill_band_boundaries(&mut d, len1, len2, ncol, band, lband, rband);

    for i in 1..=len1 {
        let (l, r) = row_bounds(i, len2, band, lband, rband);
        for j in l..=r {
            let left = if i == len1 {
                d[i * ncol + j - 1]
            } else {
                d[i * ncol + j - 1] + gap_p
            };

            let up = if j == len2 {
                d[(i - 1) * ncol + j]
            } else {
                d[(i - 1) * ncol + j] + gap_p
            };

            let diag = d[(i - 1) * ncol + j - 1] + lookup_score(score, s1[i - 1], s2[j - 1])?;

            if up >= diag && up >= left {
                d[i * ncol + j] = up;
                p[i * ncol + j] = 3;
            } else if left >= diag {
                d[i * ncol + j] = left;
                p[i * ncol + j] = 2;
            } else {
                d[i * ncol + j] = diag;
                p[i * ncol + j] = 1;
            }
        }
    }

    traceback_2d(s1, s2, &p, ncol)
}

/// Banded ends-free Needleman-Wunsch alignment with homopolymer gap penalty
/// (homopolymer runs of length >= 3 use `homo_gap_p` instead of `gap_p`).
///
/// Source: `nwalign_endsfree_homo` in `upstream/dada2-1.40.0/src/nwalign_endsfree.cpp:220-396`.
pub fn nwalign_endsfree_homo(
    s1: &[u8],
    s2: &[u8],
    score: &[[i32; 4]; 4],
    gap_p: i32,
    homo_gap_p: i32,
    band: i32,
) -> Result<Alignment> {
    let len1 = s1.len();
    let len2 = s2.len();

    let homo1 = mark_homopolymers(s1);
    let homo2 = mark_homopolymers(s2);

    let nrow = len1 + 1;
    let ncol = len2 + 1;

    let mut d = vec![0i32; nrow * ncol];
    let mut p = vec![0u8; nrow * ncol];

    for i in 0..=len1 {
        d[i * ncol] = 0;
        p[i * ncol] = 3;
    }

    for j in 0..=len2 {
        d[j] = 0;
        p[j] = 2;
    }

    let (lband, rband) = compute_bands(len1, len2, band);
    fill_band_boundaries(&mut d, len1, len2, ncol, band, lband, rband);

    for i in 1..=len1 {
        let (l, r) = row_bounds(i, len2, band, lband, rband);
        for j in l..=r {
            let left = if i == len1 {
                d[i * ncol + j - 1]
            } else if homo2[j - 1] != 0 {
                d[i * ncol + j - 1] + homo_gap_p
            } else {
                d[i * ncol + j - 1] + gap_p
            };

            let up = if j == len2 {
                d[(i - 1) * ncol + j]
            } else if homo1[i - 1] != 0 {
                d[(i - 1) * ncol + j] + homo_gap_p
            } else {
                d[(i - 1) * ncol + j] + gap_p
            };

            let diag = d[(i - 1) * ncol + j - 1] + lookup_score(score, s1[i - 1], s2[j - 1])?;

            if up >= diag && up >= left {
                d[i * ncol + j] = up;
                p[i * ncol + j] = 3;
            } else if left >= diag {
                d[i * ncol + j] = left;
                p[i * ncol + j] = 2;
            } else {
                d[i * ncol + j] = diag;
                p[i * ncol + j] = 1;
            }
        }
    }

    traceback_2d(s1, s2, &p, ncol)
}

/// Gapless alignment, padding the shorter sequence on the right with `b'-'`.
///
/// Source: `nwalign_gapless` in `upstream/dada2-1.40.0/src/nwalign_endsfree.cpp:539-555`.
pub fn nwalign_gapless(s1: &[u8], s2: &[u8]) -> Alignment {
    let len1 = s1.len();
    let len2 = s2.len();
    let len_al = len1.max(len2);
    let mut al0 = Vec::with_capacity(len_al);
    let mut al1 = Vec::with_capacity(len_al);
    for i in 0..len_al {
        al0.push(if i < len1 { s1[i] } else { b'-' });
        al1.push(if i < len2 { s2[i] } else { b'-' });
    }
    Alignment { al0, al1 }
}

/// Anti-diagonal DP inner loop with precedence `up > left > diag`.
///
/// Source: `dploop_vec` in `upstream/dada2-1.40.0/src/nwalign_vectorized.cpp:8-32`.
#[inline]
pub fn dploop_vec(
    ptr_left: &[i16],
    ptr_diag: &[i16],
    ptr_up: &[i16],
    d: &mut [i16],
    p: &mut [i16],
    gap_p: i16,
) {
    let n = d.len();
    for i in 0..n {
        let left = ptr_left[i].wrapping_add(gap_p);
        let diag = ptr_diag[i];
        let up = ptr_up[i].wrapping_add(gap_p);

        let entry = if up >= left { up } else { left };
        let pentry = if up >= left { 3 } else { 2 };
        let pentry = if entry >= diag { pentry } else { 1 };
        let entry = if entry >= diag { entry } else { diag };

        d[i] = entry;
        p[i] = pentry;
    }
}

/// Anti-diagonal DP inner loop with precedence `left > up > diag` (used when `s1` and `s2` were swapped).
///
/// Source: `dploop_vec_swap` in `upstream/dada2-1.40.0/src/nwalign_vectorized.cpp:35-59`.
#[inline]
pub fn dploop_vec_swap(
    ptr_left: &[i16],
    ptr_diag: &[i16],
    ptr_up: &[i16],
    d: &mut [i16],
    p: &mut [i16],
    gap_p: i16,
) {
    let n = d.len();
    for i in 0..n {
        let left = ptr_left[i].wrapping_add(gap_p);
        let diag = ptr_diag[i];
        let up = ptr_up[i].wrapping_add(gap_p);

        let entry = if left >= up { left } else { up };
        let pentry = if left >= up { 2 } else { 3 };
        let pentry = if entry >= diag { pentry } else { 1 };
        let entry = if entry >= diag { entry } else { diag };

        d[i] = entry;
        p[i] = pentry;
    }
}

/// Anti-diagonal banded `int16_t` Needleman-Wunsch alignment.
///
/// Source: `nwalign_vectorized2` in `upstream/dada2-1.40.0/src/nwalign_vectorized.cpp:71-318`.
#[allow(clippy::too_many_arguments)]
pub fn nwalign_vectorized2<'a>(
    mut s1: &'a [u8],
    mut s2: &'a [u8],
    match_score: i16,
    mismatch: i16,
    gap_p: i16,
    end_gap_p: i16,
    band: i32,
) -> Result<Alignment> {
    let mut len1 = s1.len();
    let mut len2 = s2.len();
    let mut swap = false;

    if len1 > len2 {
        std::mem::swap(&mut s1, &mut s2);
        std::mem::swap(&mut len1, &mut len2);
        swap = true;
    }

    let band: usize = if band < 0 { len2 } else { band as usize };

    let start_col = 1 + band.min(len1).div_ceil(2);
    let ncol = 2 + start_col + (len2 - len1 + band).min(len2) / 2;
    let nrow = len1 + len2 + 1;

    let mut d = vec![0i16; ncol * nrow];
    let mut p = vec![0i16; ncol * nrow];
    let mut diag_buf = vec![0i16; ncol];

    let min_pen = mismatch.min(gap_p).min(match_score.min(0));
    let fill_val = i16::MIN.wrapping_sub(min_pen);
    for r in 0..nrow {
        d[r * ncol] = fill_val;
        d[r * ncol + 1] = fill_val;
        d[r * ncol + ncol - 2] = fill_val;
        d[r * ncol + ncol - 1] = fill_val;
    }

    d[start_col] = 0;
    p[start_col] = 0;

    // Fill out "left" "column" of d, p.
    {
        let mut r = 1usize;
        let mut c = start_col - 1;
        let mut d_free = end_gap_p;
        while r < 1 + band.min(len1) {
            d[r * ncol + c] = d_free;
            p[r * ncol + c] = 3;
            if r.is_multiple_of(2) {
                c -= 1;
            }
            r += 1;
            d_free = d_free.wrapping_add(end_gap_p);
        }
    }

    // Fill out "top" "row" of d, p.
    {
        let mut r = 1usize;
        let mut c = start_col;
        let mut d_free = end_gap_p;
        while r < 1 + (len2 - len1 + band).min(len2) {
            d[r * ncol + c] = d_free;
            p[r * ncol + c] = 2;
            if r % 2 == 1 {
                c += 1;
            }
            r += 1;
            d_free = d_free.wrapping_add(end_gap_p);
        }
    }

    let mut row = 2usize;
    let mut col_min = start_col;
    let mut col_max = start_col;
    let mut i_max = 0usize;
    let mut j_min = 0usize;
    let mut even = 1usize;
    let mut recalc_left = false;
    let mut recalc_right = false;

    while row <= len1 + len2 {
        let mut i = i_max;
        let mut j = j_min;
        for col in col_min..=col_max {
            let sc = if s1[i] == s2[j] {
                match_score
            } else {
                mismatch
            };
            diag_buf[col] = d[(row - 2) * ncol + col].wrapping_add(sc);
            i = i.wrapping_sub(1);
            j += 1;
        }

        let ptr_left_base = (row - 1) * ncol + col_min - even;
        let ptr_diag_base = col_min;
        let ptr_up_base = (row - 1) * ncol + col_min + 1 - even;
        let n = col_max - col_min + 1;

        let (prev_rows, curr_and_later) = d.split_at_mut(row * ncol);
        let ptr_left_slice = &prev_rows[ptr_left_base..ptr_left_base + n];
        let ptr_up_slice = &prev_rows[ptr_up_base..ptr_up_base + n];
        let ptr_diag_slice = &diag_buf[ptr_diag_base..ptr_diag_base + n];
        let out_d = &mut curr_and_later[col_min..col_min + n];
        let out_p = &mut p[row * ncol + col_min..row * ncol + col_min + n];

        if swap {
            dploop_vec_swap(
                ptr_left_slice,
                ptr_diag_slice,
                ptr_up_slice,
                out_d,
                out_p,
                gap_p,
            );
        } else {
            dploop_vec(
                ptr_left_slice,
                ptr_diag_slice,
                ptr_up_slice,
                out_d,
                out_p,
                gap_p,
            );
        }

        if row == band.min(len1) {
            col_min -= 1;
            i_max += 1;
            j_min = j_min.wrapping_sub(1);
        }
        if row == (len2 - len1 + band).min(len2) {
            col_max += 1;
        }

        if end_gap_p > gap_p {
            if recalc_left {
                let d_free = d[ptr_left_base].wrapping_add(end_gap_p);
                let idx = row * ncol + col_min;
                if d_free > d[idx] {
                    d[idx] = d_free;
                    p[idx] = 2;
                } else if d_free == d[idx] && ((!swap && p[idx] == 1) || (swap && p[idx] != 2)) {
                    p[idx] = 2;
                }
            }
            if i_max == len1 - 1 {
                recalc_left = true;
            }

            if recalc_right {
                let d_free = d[ptr_up_base + (col_max - col_min)].wrapping_add(end_gap_p);
                let idx = row * ncol + col_max;
                if d_free > d[idx] {
                    d[idx] = d_free;
                    p[idx] = 3;
                } else if d_free == d[idx] && ((!swap && p[idx] != 3) || (swap && p[idx] == 1)) {
                    p[idx] = 3;
                }
            }
            if row.div_ceil(2) + col_max - start_col == len2 {
                recalc_right = true;
            }
        }

        if row < band && row < len1 {
            if even != 0 {
                col_min -= 1;
            }
            i_max += 1;
        } else if i_max < len1 - 1 {
            if band.is_multiple_of(2) {
                if even != 0 {
                    j_min = j_min.wrapping_add(1);
                } else {
                    i_max += 1;
                }
            } else if even != 0 {
                col_min -= 1;
                i_max += 1;
            } else {
                col_min += 1;
                j_min = j_min.wrapping_add(1);
            }
        } else {
            if even == 0 {
                col_min += 1;
            }
            j_min = j_min.wrapping_add(1);
        }

        if row < (len2 - len1 + band).min(len2) {
            if even == 0 {
                col_max += 1;
            }
        } else if row.div_ceil(2) + col_max - start_col < len2 {
            if (len2 - len1 + band).is_multiple_of(2) {
                if even != 0 {
                    col_max -= 1;
                } else {
                    col_max += 1;
                }
            }
        } else if even != 0 {
            col_max -= 1;
        }

        row += 1;
        even = 1 - even;
    }

    let mut al0 = Vec::with_capacity(nrow);
    let mut al1 = Vec::with_capacity(nrow);
    let mut i = len1;
    let mut j = len2;

    while i > 0 || j > 0 {
        let col_idx = ((2 * start_col) as isize + j as isize - i as isize) as usize / 2;
        match p[(i + j) * ncol + col_idx] {
            1 => {
                i -= 1;
                j -= 1;
                al0.push(s1[i]);
                al1.push(s2[j]);
            }
            2 => {
                j -= 1;
                al0.push(b'-');
                al1.push(s2[j]);
            }
            3 => {
                i -= 1;
                al0.push(s1[i]);
                al1.push(b'-');
            }
            _ => bail!("N-W Align out of range."),
        }
    }

    if swap {
        std::mem::swap(&mut al0, &mut al1);
    }

    al0.reverse();
    al1.reverse();

    Ok(Alignment { al0, al1 })
}

/// Dispatch pairwise alignment between two `Raw` sequences with k-mer screening,
/// gapless shortcut, and aligner selection.
///
/// Source: `raw_align` in `upstream/dada2-1.40.0/src/nwalign_endsfree.cpp:10-73`.
#[allow(clippy::too_many_arguments)]
pub fn raw_align(
    raw1: &Raw,
    raw2: &Raw,
    match_score: i32,
    mismatch: i32,
    gap_p: i32,
    homo_gap_p: i32,
    use_kmers: bool,
    kdist_cutoff: f64,
    band: i32,
    vectorized_alignment: bool,
    sse: i32,
    gapless: bool,
) -> Result<Option<Alignment>> {
    let (al, _) = raw_align_with_path(
        raw1,
        raw2,
        match_score,
        mismatch,
        gap_p,
        homo_gap_p,
        use_kmers,
        kdist_cutoff,
        band,
        vectorized_alignment,
        sse,
        gapless,
    )?;
    Ok(al)
}

/// Actual DP cells evaluated for a `(len1, len2, band)` alignment.
#[inline]
pub fn count_dp_cells(len1: usize, len2: usize, band: i32) -> u64 {
    if band < 0 {
        return (len1 as u64) * (len2 as u64);
    }
    let (lband, rband) = compute_bands(len1, len2, band);
    let mut cells = 0u64;
    for i in 1..=len1 {
        let (l, r) = row_bounds(i, len2, band, lband, rband);
        if r >= l {
            cells += (r - l + 1) as u64;
        }
    }
    cells
}

/// Estimated DP cells for a single pair `(len_center, len_target)` as `align` would compute:
/// - If `band >= 0`: `len_center * (2 * band + |len_center - len_target| + 1)`
/// - If `band < 0` (unbanded): `len_center * len_target`
#[inline]
pub fn estimate_dp_cells(len_center: usize, len_target: usize, band: i32) -> u64 {
    if band < 0 {
        (len_center as u64) * (len_target as u64)
    } else {
        let dlen = len_center.abs_diff(len_target) as u64;
        let band_w = 2u64 * (band as u64) + dlen + 1;
        (len_center as u64) * band_w
    }
}

/// Same as [`raw_align`], also returning which [`AlignPath`] was selected.
#[allow(clippy::too_many_arguments)]
pub fn raw_align_with_path(
    raw1: &Raw,
    raw2: &Raw,
    match_score: i32,
    mismatch: i32,
    gap_p: i32,
    homo_gap_p: i32,
    use_kmers: bool,
    kdist_cutoff: f64,
    band: i32,
    vectorized_alignment: bool,
    sse: i32,
    gapless: bool,
) -> Result<(Option<Alignment>, AlignPath)> {
    align_slices_with_path(
        &raw1.seq,
        &raw1.kmer,
        &raw1.kmer8,
        &raw1.kord,
        &raw2.seq,
        &raw2.kmer,
        &raw2.kmer8,
        &raw2.kord,
        match_score,
        mismatch,
        gap_p,
        homo_gap_p,
        use_kmers,
        kdist_cutoff,
        band,
        vectorized_alignment,
        sse,
        gapless,
    )
}

/// Dispatch pairwise alignment from raw slice views (for SoA / `SeqStore`),
/// returning the optional [`Alignment`] and selected [`AlignPath`].
#[allow(clippy::too_many_arguments)]
pub fn align_slices_with_path(
    seq1: &[u8],
    kmer1: &[u16],
    kmer8_1: &[u8],
    kord1: &[u16],
    seq2: &[u8],
    kmer2: &[u16],
    kmer8_2: &[u8],
    kord2: &[u16],
    match_score: i32,
    mismatch: i32,
    gap_p: i32,
    homo_gap_p: i32,
    use_kmers: bool,
    kdist_cutoff: f64,
    band: i32,
    vectorized_alignment: bool,
    sse: i32,
    gapless: bool,
) -> Result<(Option<Alignment>, AlignPath)> {
    let len1 = seq1.len();
    let len2 = seq2.len();
    let mut kdist = 0.0_f64;
    let mut kodist = -1.0_f64;

    if use_kmers {
        #[cfg(feature = "profiling")]
        let t_kmer = std::time::Instant::now();

        if sse == 2 {
            kdist = kmer_dist_ssei_8(kmer8_1, len1, kmer8_2, len2, KMER_SIZE);
            if kdist < 0.0 {
                kdist = kmer_dist_ssei(kmer1, len1, kmer2, len2, KMER_SIZE);
            }
        } else if sse == 1 {
            kdist = kmer_dist_ssei(kmer1, len1, kmer2, len2, KMER_SIZE);
        } else {
            kdist = kmer_dist(kmer1, len1, kmer2, len2, KMER_SIZE);
        }

        #[cfg(feature = "profiling")]
        {
            let dt = t_kmer.elapsed().as_nanos();
            crate::profile::with_profile(|p| {
                if !p.in_final_subs {
                    p.kmer_dist_ns += dt;
                }
            });
        }
    }

    if use_kmers && gapless {
        #[cfg(feature = "profiling")]
        let t_kord = std::time::Instant::now();

        if sse >= 1 {
            kodist = kord_dist_ssei(kord1, len1, kord2, len2, KMER_SIZE);
        } else {
            kodist = kord_dist(kord1, len1, kord2, len2, KMER_SIZE);
        }

        #[cfg(feature = "profiling")]
        {
            let dt = t_kord.elapsed().as_nanos();
            crate::profile::with_profile(|p| {
                if !p.in_final_subs {
                    p.kord_dist_ns += dt;
                }
            });
        }
    }

    let score = make_score_matrix(match_score, mismatch);

    if use_kmers && kdist > kdist_cutoff {
        #[cfg(feature = "profiling")]
        crate::profile::with_profile(|p| {
            if !p.in_final_subs {
                p.pairs_rejected_kmer += 1;
                if let Some(r) = p.round_stats.last_mut() {
                    r.kmer_rejected += 1;
                }
            }
        });
        Ok((None, AlignPath::KmerFiltered))
    } else if band == 0 || (gapless && kodist == kdist) {
        #[cfg(feature = "profiling")]
        let t_al = std::time::Instant::now();
        let al = nwalign_gapless(seq1, seq2);
        #[cfg(feature = "profiling")]
        {
            let dt = t_al.elapsed().as_nanos();
            crate::profile::with_profile(|p| {
                if !p.in_final_subs {
                    p.pairs_gapless += 1;
                    p.align_gapless_ns += dt;
                    if let Some(r) = p.round_stats.last_mut() {
                        r.gapless += 1;
                    }
                }
            });
        }
        Ok((Some(al), AlignPath::Gapless))
    } else if vectorized_alignment {
        #[cfg(feature = "profiling")]
        let t_al = std::time::Instant::now();
        let al = nwalign_vectorized2(
            seq1,
            seq2,
            match_score as i16,
            mismatch as i16,
            gap_p as i16,
            0,
            band,
        )?;
        #[cfg(feature = "profiling")]
        {
            let dt = t_al.elapsed().as_nanos();
            let cells = count_dp_cells(len1, len2, band);
            crate::profile::with_profile(|p| {
                if !p.in_final_subs {
                    p.pairs_align_vectorized += 1;
                    p.align_vectorized_ns += dt;
                    p.dp_cells += cells;
                    if let Some(r) = p.round_stats.last_mut() {
                        r.full_align += 1;
                    }
                }
            });
        }
        Ok((Some(al), AlignPath::Vectorized))
    } else if homo_gap_p != gap_p && homo_gap_p <= 0 {
        #[cfg(feature = "profiling")]
        let t_al = std::time::Instant::now();
        let al = nwalign_endsfree_homo(seq1, seq2, &score, gap_p, homo_gap_p, band)?;
        #[cfg(feature = "profiling")]
        {
            let dt = t_al.elapsed().as_nanos();
            let cells = count_dp_cells(len1, len2, band);
            crate::profile::with_profile(|p| {
                if !p.in_final_subs {
                    p.pairs_align_homo += 1;
                    p.align_homo_ns += dt;
                    p.dp_cells += cells;
                    if let Some(r) = p.round_stats.last_mut() {
                        r.full_align += 1;
                    }
                }
            });
        }
        Ok((Some(al), AlignPath::Homo))
    } else {
        #[cfg(feature = "profiling")]
        let t_al = std::time::Instant::now();
        let al = nwalign_endsfree(seq1, seq2, &score, gap_p, band)?;
        #[cfg(feature = "profiling")]
        {
            let dt = t_al.elapsed().as_nanos();
            let cells = count_dp_cells(len1, len2, band);
            crate::profile::with_profile(|p| {
                if !p.in_final_subs {
                    p.pairs_align_endsfree += 1;
                    p.align_endsfree_ns += dt;
                    p.dp_cells += cells;
                    if let Some(r) = p.round_stats.last_mut() {
                        r.full_align += 1;
                    }
                }
            });
        }
        Ok((Some(al), AlignPath::EndsFree))
    }
}

#[inline]
fn lookup_score(score: &[[i32; 4]; 4], b1: u8, b2: u8) -> Result<i32> {
    if !(1..=4).contains(&b1) || !(1..=4).contains(&b2) {
        bail!("unexpected non-ACGT nucleotide code in alignment: ({}, {})", b1, b2);
    }
    Ok(score[(b1 - 1) as usize][(b2 - 1) as usize])
}

#[inline]
fn compute_bands(len1: usize, len2: usize, band: i32) -> (isize, isize) {
    let b = band as isize;
    if len2 > len1 {
        (b, b + (len2 - len1) as isize)
    } else if len1 > len2 {
        (b + (len1 - len2) as isize, b)
    } else {
        (b, b)
    }
}

#[inline]
fn fill_band_boundaries(
    d: &mut [i32],
    len1: usize,
    len2: usize,
    ncol: usize,
    band: i32,
    lband: isize,
    rband: isize,
) {
    if band >= 0 && ((band as usize) < len1 || (band as usize) < len2) {
        for i in 0..=len1 as isize {
            if i - lband > 0 {
                d[(i as usize) * ncol + (i - lband - 1) as usize] = -9999;
            }
            if i + rband < len2 as isize {
                d[(i as usize) * ncol + (i + rband + 1) as usize] = -9999;
            }
        }
    }
}

#[inline]
fn row_bounds(i: usize, len2: usize, band: i32, lband: isize, rband: isize) -> (usize, usize) {
    if band >= 0 {
        let l = (i as isize - lband).max(1) as usize;
        let r = (i as isize + rband).min(len2 as isize) as usize;
        (l, r)
    } else {
        (1, len2)
    }
}

#[inline]
fn mark_homopolymers(s: &[u8]) -> Vec<u8> {
    let len = s.len();
    let mut homo = vec![0u8; len];
    let mut i = 0usize;
    for j in 0..len {
        if j == len - 1 || s[j] != s[j + 1] {
            if j - i >= 2 {
                for item in homo.iter_mut().take(j + 1).skip(i) {
                    *item = 1;
                }
            }
            i = j + 1;
        }
    }
    homo
}

fn traceback_2d(s1: &[u8], s2: &[u8], p: &[u8], ncol: usize) -> Result<Alignment> {
    let mut i = s1.len();
    let mut j = s2.len();
    let mut al0 = Vec::with_capacity(i + j);
    let mut al1 = Vec::with_capacity(i + j);

    while i > 0 || j > 0 {
        match p[i * ncol + j] {
            1 => {
                i -= 1;
                j -= 1;
                al0.push(s1[i]);
                al1.push(s2[j]);
            }
            2 => {
                j -= 1;
                al0.push(b'-');
                al1.push(s2[j]);
            }
            3 => {
                i -= 1;
                al0.push(s1[i]);
                al1.push(b'-');
            }
            _ => bail!("N-W Align out of range."),
        }
    }

    al0.reverse();
    al1.reverse();
    Ok(Alignment { al0, al1 })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_align_dispatch_paths() {
        let s1 = b"ACGTACGTACGTACGT";
        let s1_1sub = b"ACGTACGTACGTACGA";
        let s2_diff = b"TTTTTTTTTTTTTTTT";
        let s1_indel = b"ACGTACGAAACGTACGT";

        let r1 = Raw::new(s1, None, 100, false).unwrap();
        let r1_sub = Raw::new(s1_1sub, None, 10, false).unwrap();
        let r2_diff = Raw::new(s2_diff, None, 5, false).unwrap();
        let r1_indel = Raw::new(s1_indel, None, 5, false).unwrap();

        // 1. KmerFiltered when use_kmers=true and kdist > kdist_cutoff
        let (al, path) =
            raw_align_with_path(&r1, &r2_diff, 5, -4, -8, -1, true, 0.42, 16, false, 2, true)
                .unwrap();
        assert!(al.is_none());
        assert_eq!(path, AlignPath::KmerFiltered);

        // 2. Gapless when band == 0
        let (al, path) =
            raw_align_with_path(&r1, &r1_sub, 5, -4, -8, -1, true, 0.42, 0, false, 2, false)
                .unwrap();
        assert!(al.is_some());
        assert_eq!(path, AlignPath::Gapless);

        // 3. Gapless shortcut when gapless=true and kodist == kdist (equal length, same kmer order)
        let (al, path) =
            raw_align_with_path(&r1, &r1_sub, 5, -4, -8, -1, true, 0.42, 16, false, 2, true)
                .unwrap();
        assert!(al.is_some());
        assert_eq!(path, AlignPath::Gapless);

        // 4. Homo path when vectorized_alignment=false and homo_gap_p != gap_p and homo_gap_p <= 0
        let (al, path) =
            raw_align_with_path(&r1, &r1_indel, 5, -4, -8, -1, true, 0.42, 16, false, 2, true)
                .unwrap();
        assert!(al.is_some());
        assert_eq!(path, AlignPath::Homo);

        // 5. EndsFree path when homo_gap_p == gap_p and vectorized_alignment=false
        let (al, path) =
            raw_align_with_path(&r1, &r1_indel, 5, -4, -8, -8, true, 0.42, 16, false, 2, true)
                .unwrap();
        assert!(al.is_some());
        assert_eq!(path, AlignPath::EndsFree);

        // 6. Vectorized path when vectorized_alignment=true
        let (al, path) =
            raw_align_with_path(&r1, &r1_indel, 5, -4, -8, -8, true, 0.42, 16, true, 2, true)
                .unwrap();
        assert!(al.is_some());
        assert_eq!(path, AlignPath::Vectorized);

        // 7. SSE=2 8-bit overflow fallback (long sequence with >=255 identical 5-mers)
        let long_a = vec![b'A'; 300];
        let mut long_a_end_c = long_a.clone();
        long_a_end_c[299] = b'C';
        let ra1 = Raw::new(&long_a, None, 10, false).unwrap();
        let ra2 = Raw::new(&long_a_end_c, None, 5, false).unwrap();
        // Verify kmer8 saturated to 255
        assert_eq!(ra1.kmer8[0], 255);
        let (al, path) =
            raw_align_with_path(&ra1, &ra2, 5, -4, -8, -1, true, 0.42, 16, false, 2, true)
                .unwrap();
        assert!(al.is_some());
        assert_eq!(path, AlignPath::Gapless);
    }
}
