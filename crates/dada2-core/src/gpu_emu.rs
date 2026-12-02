//! CPU emulator for the CUDA homopolymer banded Needleman-Wunsch + fused lambda kernel.
//!
//! Implements the exact algorithm, banded traceback scratch layout, anti-diagonal
//! wavefront DP fill, serial traceback, and forward-order FP64 lambda walk as
//! `crates/dada2-cuda/kernels/homo_align.cu` (documented in `docs/gpu_kernel_design.md`).

use anyhow::{bail, Context, Result};

use crate::align::{nwalign_gapless, nwalign_vectorized2, nwalign_endsfree, make_score_matrix, AlignPath};
use crate::cluster::CompareParams;
use crate::kmers::{kmer_dist, kmer_dist_ssei, kmer_dist_ssei_8, kord_dist, kord_dist_ssei, KMER_SIZE};
use crate::lambda::{compute_lambda_and_hamming_from_alignment, ERR_NROW};
use crate::soa::{CompareBackend, ErrMatrix, PairResult, SeqStore, SubBatch};
use crate::subs::{sub_from_alignment_with_quals, Sub, GAP_GLYPH};

type FusedAndPairResults = (Vec<(f64, u32)>, Vec<PairResult>);

/// Shared-memory anti-diagonal buffer limit (matching `SMEM_DIAG_LIMIT` in `dada2-cuda`).
/// Pairs with `diag_stride > SMEM_DIAG_LIMIT` fall back to global scratch (`d_global`).
pub const SMEM_DIAG_LIMIT: usize = 4000;

/// Band geometry for a `(len1, len2, band)` pair, matching C `nwalign_endsfree_homo`.
#[derive(Debug, Clone, Copy)]
pub struct BandGeom {
    pub apply_band: bool,
    pub lband: isize,
    pub rband: isize,
    pub band_w: usize,
    pub diag_stride: usize,
}

impl BandGeom {
    #[inline]
    pub fn new(len1: usize, len2: usize, band: i32) -> Self {
        let (apply_band, lband, rband) = if band >= 0 {
            let b = band as isize;
            if len2 > len1 {
                (true, b, b + (len2 - len1) as isize)
            } else if len1 > len2 {
                (true, b + (len1 - len2) as isize, b)
            } else {
                (true, b, b)
            }
        } else {
            (false, len1 as isize, len2 as isize)
        };
        let band_w = (lband + rband + 1) as usize;
        let diag_stride = ((lband + rband) / 2 + 1) as usize;
        Self {
            apply_band,
            lband,
            rband,
            band_w,
            diag_stride,
        }
    }
}

/// Reusable scratch buffers for the emulated GPU kernel (mirrors device global/shared scratch).
#[derive(Debug, Default)]
pub struct EmuScratch {
    /// Banded traceback pointer matrix `p`: `(len1 + 1) * band_w` bytes (or batch-concatenated).
    pub p: Vec<u8>,
    /// Shared-memory anti-diagonal buffer (`3 * diag_stride` `i32`s) when `diag_stride <= SMEM_DIAG_LIMIT`.
    pub smem: Vec<i32>,
    /// Global-memory fallback anti-diagonal buffer (`3 * diag_stride` `i32`s per large pair).
    pub d_global: Vec<i32>,
    /// Aligned `s1` bases (or `0` for gap) indexed by `pos1 in 0..len2` (or batch-concatenated).
    pub aligned_b0: Vec<u8>,
}

#[inline]
fn is_homo(s: &[u8], pos: usize) -> bool {
    let len = s.len();
    let b = s[pos];
    (pos >= 2 && b == s[pos - 1] && b == s[pos - 2])
        || (pos >= 1 && pos + 1 < len && b == s[pos - 1] && b == s[pos + 1])
        || (pos + 2 < len && b == s[pos + 1] && b == s[pos + 2])
}

#[inline]
fn diag_i_bounds(k: isize, len1: isize, len2: isize, lband: isize, rband: isize) -> (isize, isize) {
    let i_start = 1.max(k - len2).max((k - rband + 1).div_euclid(2));
    let i_end = len1.min(k - 1).min((k + lband).div_euclid(2));
    (i_start, i_end)
}

/// Fill the banded DP matrix in anti-diagonal wavefront order and record traceback pointers `p`.
///
/// Mirrors the DP fill phase of `homo_align.cu` line-for-line, including the
/// `3 * diag_stride` rotating buffer layout in `d_buf`.
#[allow(clippy::too_many_arguments)]
fn wavefront_fill_homo(
    s1: &[u8],
    s2: &[u8],
    match_score: i32,
    mismatch: i32,
    gap_p: i32,
    homo_gap_p: i32,
    geom: &BandGeom,
    d_buf: &mut [i32],
    p_buf: &mut [u8],
) -> Result<()> {
    let len1 = s1.len();
    let len2 = s2.len();
    let band_w = geom.band_w;
    let lband = geom.lband;
    let rband = geom.rband;
    let apply_band = geom.apply_band;
    let stride = geom.diag_stride;

    for &b in s1 {
        if !(1..=4).contains(&b) {
            bail!("unexpected non-ACGT nucleotide code in alignment: s1={}", b);
        }
    }
    for &b in s2 {
        if !(1..=4).contains(&b) {
            bail!("unexpected non-ACGT nucleotide code in alignment: s2={}", b);
        }
    }

    let p_len = (len1 + 1) * band_w;
    debug_assert!(p_buf.len() >= p_len);
    debug_assert!(d_buf.len() >= 3 * stride);
    p_buf[..p_len].fill(0);
    d_buf[..3 * stride].fill(0);

    // Initialize left column (i, 0) for i in 0..=min(len1, lband) -> p = 3
    let max_i0 = (len1 as isize).min(lband);
    for i in 0..=max_i0 {
        let col_off = (0 - i + lband) as usize;
        p_buf[(i as usize) * band_w + col_off] = 3;
    }

    // Initialize top row (0, j) for j in 0..=min(len2, rband) -> p = 2
    let max_j0 = (len2 as isize).min(rband);
    for j in 0..=max_j0 {
        let col_off = (j + lband) as usize;
        p_buf[col_off] = 2;
    }

    let len1_i = len1 as isize;
    let len2_i = len2 as isize;

    // Anti-diagonal wavefront loop: k = i + j from 2 to len1 + len2
    let mut o0 = 0usize;
    let mut o1 = stride;
    let mut o2 = 2 * stride;
    let mut prev2_start = 0isize;
    let mut prev1_start = 0isize;

    for k in 2..=(len1_i + len2_i) {
        let (i_start, i_end) = diag_i_bounds(k, len1_i, len2_i, lband, rband);

        for i in i_start..=i_end {
            let j = k - i;
            let iu = i as usize;
            let ju = j as usize;

            // Left predecessor: (i, j - 1) on anti-diagonal k - 1
            let d_left = if apply_band && j == i - lband {
                -9999
            } else if j == 1 {
                0
            } else {
                d_buf[o1 + (i - prev1_start) as usize]
            };

            let left = if iu == len1 {
                d_left
            } else if is_homo(s2, ju - 1) {
                d_left + homo_gap_p
            } else {
                d_left + gap_p
            };

            // Up predecessor: (i - 1, j) on anti-diagonal k - 1
            let d_up = if apply_band && j == i + rband {
                -9999
            } else if i == 1 {
                0
            } else {
                d_buf[o1 + ((i - 1) - prev1_start) as usize]
            };

            let up = if ju == len2 {
                d_up
            } else if is_homo(s1, iu - 1) {
                d_up + homo_gap_p
            } else {
                d_up + gap_p
            };

            // Diag predecessor: (i - 1, j - 1) on anti-diagonal k - 2
            let d_diag = if i == 1 || j == 1 {
                0
            } else {
                d_buf[o0 + ((i - 1) - prev2_start) as usize]
            };

            let sub_score = if s1[iu - 1] == s2[ju - 1] {
                match_score
            } else {
                mismatch
            };
            let diag = d_diag + sub_score;

            // Tie-breaking: up > left > diag
            let (best, dir) = if up >= diag && up >= left {
                (up, 3u8)
            } else if left >= diag {
                (left, 2u8)
            } else {
                (diag, 1u8)
            };

            d_buf[o2 + (i - i_start) as usize] = best;
            let col_off = (j - i + lband) as usize;
            p_buf[iu * band_w + col_off] = dir;
        }

        // Rotate anti-diagonal buffer offsets: (o0, o1, o2) <- (o1, o2, o0)
        let tmp = o0;
        o0 = o1;
        o1 = o2;
        o2 = tmp;
        prev2_start = prev1_start;
        prev1_start = i_start;
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emu_homo_align_and_lambda_with_bufs(
    s1: &[u8],
    s2: &[u8],
    qual2: Option<&[u8]>,
    match_score: i32,
    mismatch: i32,
    gap_p: i32,
    homo_gap_p: i32,
    geom: &BandGeom,
    ncol: usize,
    err_mat: &[f64],
    use_quals: bool,
    d_buf: &mut [i32],
    p_buf: &mut [u8],
    b0_buf: &mut [u8],
) -> Result<(f64, u32)> {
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
        Some(qual2.context("use_quals=true requires Raw::qual to be present")?)
    } else {
        None
    };

    let len1 = s1.len();
    let len2 = s2.len();

    wavefront_fill_homo(
        s1,
        s2,
        match_score,
        mismatch,
        gap_p,
        homo_gap_p,
        geom,
        d_buf,
        p_buf,
    )?;

    // Serial traceback by one thread into `b0_buf[0..len2]`
    let mut i = len1 as isize;
    let mut j = len2 as isize;
    let band_w = geom.band_w;
    let lband = geom.lband;

    while i > 0 || j > 0 {
        let col_off = j - i + lband;
        if col_off < 0 || col_off >= band_w as isize {
            bail!("N-W Align out of band range during traceback.");
        }
        let dir = p_buf[(i as usize) * band_w + (col_off as usize)];
        match dir {
            1 => {
                i -= 1;
                j -= 1;
                b0_buf[j as usize] = s1[i as usize];
            }
            2 => {
                j -= 1;
                b0_buf[j as usize] = 0;
            }
            3 => {
                i -= 1;
            }
            _ => bail!("N-W Align out of range."),
        }
    }

    // Forward-order FP64 lambda and hamming walk
    let mut lambda = 1.0_f64;
    let mut hamming = 0u32;
    for pos1 in 0..len2 {
        let a1 = s2[pos1];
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

        let a0 = b0_buf[pos1];
        let b0 = if (1..=4).contains(&a0) && a0 != a1 {
            hamming += 1;
            a0
        } else {
            a1
        };

        let nti0 = (b0 - 1) as usize;
        let nti1 = (a1 - 1) as usize;
        lambda *= err_mat[(nti0 * 4 + nti1) * ncol + q];
    }

    if !(0.0..=1.0).contains(&lambda) {
        bail!("Bad lambda: {}", lambda);
    }

    Ok((lambda, hamming))
}

/// Emulated GPU kernel for `compare_batch` (`AlignPath::Homo`):
/// wavefront DP + serial traceback into `aligned_b0` + forward-order FP64 `lambda` & `hamming`.
#[allow(clippy::too_many_arguments)]
pub fn emu_homo_align_and_lambda(
    s1: &[u8],
    s2: &[u8],
    qual2: Option<&[u8]>,
    match_score: i32,
    mismatch: i32,
    gap_p: i32,
    homo_gap_p: i32,
    band: i32,
    ncol: usize,
    err_mat: &[f64],
    use_quals: bool,
    scratch: &mut EmuScratch,
) -> Result<(f64, u32)> {
    let geom = BandGeom::new(s1.len(), s2.len(), band);
    let p_len = (s1.len() + 1) * geom.band_w;
    scratch.p.resize(p_len, 0);
    scratch.aligned_b0.resize(s2.len(), 0);
    let d_len = 3 * geom.diag_stride;
    let d_buf = if geom.diag_stride <= SMEM_DIAG_LIMIT {
        scratch.smem.resize(d_len, 0);
        &mut scratch.smem[..d_len]
    } else {
        scratch.d_global.resize(d_len, 0);
        &mut scratch.d_global[..d_len]
    };
    emu_homo_align_and_lambda_with_bufs(
        s1,
        s2,
        qual2,
        match_score,
        mismatch,
        gap_p,
        homo_gap_p,
        &geom,
        ncol,
        err_mat,
        use_quals,
        d_buf,
        &mut scratch.p[..p_len],
        &mut scratch.aligned_b0[..s2.len()],
    )
}

#[allow(clippy::too_many_arguments)]
fn emu_homo_align_and_subs_with_bufs(
    s1: &[u8],
    s2: &[u8],
    rq0: Option<&[u8]>,
    rq1: Option<&[u8]>,
    match_score: i32,
    mismatch: i32,
    gap_p: i32,
    homo_gap_p: i32,
    geom: &BandGeom,
    d_buf: &mut [i32],
    p_buf: &mut [u8],
) -> Result<Sub> {
    let len1 = s1.len();
    let len2 = s2.len();

    wavefront_fill_homo(
        s1,
        s2,
        match_score,
        mismatch,
        gap_p,
        homo_gap_p,
        geom,
        d_buf,
        p_buf,
    )?;

    let mut map = vec![GAP_GLYPH; len1];
    let mut pos = Vec::new();
    let mut nt0 = Vec::new();
    let mut nt1 = Vec::new();

    let mut i = len1 as isize;
    let mut j = len2 as isize;
    let band_w = geom.band_w;
    let lband = geom.lband;

    while i > 0 || j > 0 {
        let col_off = j - i + lband;
        if col_off < 0 || col_off >= band_w as isize {
            bail!("N-W Align out of band range during traceback.");
        }
        let dir = p_buf[(i as usize) * band_w + (col_off as usize)];
        match dir {
            1 => {
                i -= 1;
                j -= 1;
                let iu = i as usize;
                let ju = j as usize;
                map[iu] = ju as u16;
                let b0 = s1[iu];
                let b1 = s2[ju];
                if b0 != b1 && b0 != 5 && b1 != 5 {
                    pos.push(iu as u16);
                    nt0.push(b0);
                    nt1.push(b1);
                }
            }
            2 => {
                j -= 1;
            }
            3 => {
                i -= 1;
                map[i as usize] = GAP_GLYPH;
            }
            _ => bail!("N-W Align out of range."),
        }
    }

    pos.reverse();
    nt0.reverse();
    nt1.reverse();

    let nsubs = pos.len();
    let (q0, q1) = if let (Some(rq0), Some(rq1)) = (rq0, rq1) {
        let mut q0_v = Vec::with_capacity(nsubs);
        let mut q1_v = Vec::with_capacity(nsubs);
        for &p0_u16 in &pos {
            let p0 = p0_u16 as usize;
            let p1 = map[p0] as usize;
            q0_v.push(rq0[p0]);
            q1_v.push(rq1[p1]);
        }
        (Some(q0_v), Some(q1_v))
    } else {
        (None, None)
    };

    Ok(Sub {
        nsubs,
        len0: len1,
        map,
        pos,
        nt0,
        nt1,
        q0,
        q1,
    })
}

/// Emulated GPU kernel for `subs_batch` (`AlignPath::Homo`):
/// wavefront DP + serial traceback directly into `Sub`.
#[allow(clippy::too_many_arguments)]
pub fn emu_homo_align_and_subs(
    s1: &[u8],
    s2: &[u8],
    rq0: Option<&[u8]>,
    rq1: Option<&[u8]>,
    match_score: i32,
    mismatch: i32,
    gap_p: i32,
    homo_gap_p: i32,
    band: i32,
    scratch: &mut EmuScratch,
) -> Result<Sub> {
    let geom = BandGeom::new(s1.len(), s2.len(), band);
    let p_len = (s1.len() + 1) * geom.band_w;
    scratch.p.resize(p_len, 0);
    let d_len = 3 * geom.diag_stride;
    let d_buf = if geom.diag_stride <= SMEM_DIAG_LIMIT {
        scratch.smem.resize(d_len, 0);
        &mut scratch.smem[..d_len]
    } else {
        scratch.d_global.resize(d_len, 0);
        &mut scratch.d_global[..d_len]
    };
    emu_homo_align_and_subs_with_bufs(
        s1,
        s2,
        rq0,
        rq1,
        match_score,
        mismatch,
        gap_p,
        homo_gap_p,
        &geom,
        d_buf,
        &mut scratch.p[..p_len],
    )
}

/// Dispatch helper: k-mer screen + gapless check, returning `Some(AlignPath)` if handled
/// without `Homo`, or `None` if `Homo` should be executed on the emulator/GPU.
#[allow(clippy::too_many_arguments)]
pub fn select_align_path(
    seq1: &[u8],
    kmer1: &[u16],
    kmer8_1: &[u8],
    kord1: &[u16],
    seq2: &[u8],
    kmer2: &[u16],
    kmer8_2: &[u8],
    kord2: &[u16],
    params: &CompareParams,
) -> AlignPath {
    let len1 = seq1.len();
    let len2 = seq2.len();
    let mut kdist = 0.0_f64;
    let mut kodist = -1.0_f64;

    if params.use_kmers {
        if params.sse == 2 {
            kdist = kmer_dist_ssei_8(kmer8_1, len1, kmer8_2, len2, KMER_SIZE);
            if kdist < 0.0 {
                kdist = kmer_dist_ssei(kmer1, len1, kmer2, len2, KMER_SIZE);
            }
        } else if params.sse == 1 {
            kdist = kmer_dist_ssei(kmer1, len1, kmer2, len2, KMER_SIZE);
        } else {
            kdist = kmer_dist(kmer1, len1, kmer2, len2, KMER_SIZE);
        }
    }

    if params.use_kmers && params.gapless {
        if params.sse >= 1 {
            kodist = kord_dist_ssei(kord1, len1, kord2, len2, KMER_SIZE);
        } else {
            kodist = kord_dist(kord1, len1, kord2, len2, KMER_SIZE);
        }
    }

    if params.use_kmers && kdist > params.kdist_cutoff {
        AlignPath::KmerFiltered
    } else if params.band_size == 0 || (params.gapless && kodist == kdist) {
        AlignPath::Gapless
    } else if params.vectorized_alignment {
        AlignPath::Vectorized
    } else if params.homo_gap_pen != params.gap_pen && params.homo_gap_pen <= 0 {
        AlignPath::Homo
    } else {
        AlignPath::EndsFree
    }
}

/// CPU emulator backend implementing [`CompareBackend`] using the GPU kernel algorithm
/// for `AlignPath::Homo` and delegating other paths to CPU reference functions.
#[derive(Debug, Clone, Copy)]
pub struct EmuBackend {
    pub num_threads: usize,
}

impl Default for EmuBackend {
    fn default() -> Self {
        Self { num_threads: 1 }
    }
}

impl EmuBackend {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_threads(num_threads: usize) -> Self {
        Self {
            num_threads: num_threads.max(1),
        }
    }
}

fn compare_one_non_homo(
    seq1: &[u8],
    seq2: &[u8],
    qual2: Option<&[u8]>,
    path: AlignPath,
    params: &CompareParams,
    err: &ErrMatrix<'_>,
    use_quals: bool,
) -> Result<PairResult> {
    match path {
        AlignPath::KmerFiltered => Ok(PairResult {
            lambda: 0.0,
            hamming: None,
            path,
        }),
        AlignPath::Gapless => {
            let al = nwalign_gapless(seq1, seq2);
            let (lambda, hamming) = compute_lambda_and_hamming_from_alignment(
                Some(&al),
                seq2,
                qual2,
                err.ncol,
                err.data,
                use_quals,
            )?;
            Ok(PairResult {
                lambda,
                hamming,
                path,
            })
        }
        AlignPath::Vectorized => {
            let al = nwalign_vectorized2(
                seq1,
                seq2,
                params.match_score as i16,
                params.mismatch as i16,
                params.gap_pen as i16,
                0,
                params.band_size,
            )?;
            let (lambda, hamming) = compute_lambda_and_hamming_from_alignment(
                Some(&al),
                seq2,
                qual2,
                err.ncol,
                err.data,
                use_quals,
            )?;
            Ok(PairResult {
                lambda,
                hamming,
                path,
            })
        }
        AlignPath::EndsFree => {
            let score = make_score_matrix(params.match_score, params.mismatch);
            let al = nwalign_endsfree(seq1, seq2, &score, params.gap_pen, params.band_size)?;
            let (lambda, hamming) = compute_lambda_and_hamming_from_alignment(
                Some(&al),
                seq2,
                qual2,
                err.ncol,
                err.data,
                use_quals,
            )?;
            Ok(PairResult {
                lambda,
                hamming,
                path,
            })
        }
        AlignPath::Homo => bail!("compare_one_non_homo called with AlignPath::Homo"),
    }
}

fn sub_one_non_homo(
    store: &SeqStore,
    ref_idx: usize,
    query_idx: usize,
    path: AlignPath,
    params: &CompareParams,
) -> Result<Option<Sub>> {
    let seq1 = store.seq(ref_idx);
    let seq2 = store.seq(query_idx);
    let al = match path {
        AlignPath::KmerFiltered => None,
        AlignPath::Gapless => Some(nwalign_gapless(seq1, seq2)),
        AlignPath::Vectorized => Some(nwalign_vectorized2(
            seq1,
            seq2,
            params.match_score as i16,
            params.mismatch as i16,
            params.gap_pen as i16,
            0,
            params.band_size,
        )?),
        AlignPath::EndsFree => {
            let score = make_score_matrix(params.match_score, params.mismatch);
            Some(nwalign_endsfree(
                seq1,
                seq2,
                &score,
                params.gap_pen,
                params.band_size,
            )?)
        }
        AlignPath::Homo => bail!("sub_one_non_homo called with AlignPath::Homo"),
    };
    Ok(sub_from_alignment_with_quals(
        al.as_ref(),
        store.qual(ref_idx),
        store.qual(query_idx),
    ))
}

fn classify_compare_paths(
    store: &SeqStore,
    center: usize,
    targets: &[usize],
    params: &CompareParams,
    num_threads: usize,
) -> Result<Vec<AlignPath>> {
    let seq1 = store.seq(center);
    let kmer1 = store.kmer(center);
    let kmer8_1 = store.kmer8(center);
    let kord1 = store.kord(center);

    let threads = num_threads.max(1).min(targets.len());
    if threads <= 1 {
        let mut paths = Vec::with_capacity(targets.len());
        for &target in targets {
            if target >= store.len() {
                bail!("target index {} out of range (nraw={})", target, store.len());
            }
            paths.push(select_align_path(
                seq1,
                kmer1,
                kmer8_1,
                kord1,
                store.seq(target),
                store.kmer(target),
                store.kmer8(target),
                store.kord(target),
                params,
            ));
        }
        return Ok(paths);
    }

    let mut paths = vec![AlignPath::KmerFiltered; targets.len()];
    let chunk_size = targets.len().div_ceil(threads);
    std::thread::scope(|scope| -> Result<()> {
        let mut handles = Vec::with_capacity(threads);
        for (t_chunk, p_chunk) in targets.chunks(chunk_size).zip(paths.chunks_mut(chunk_size)) {
            handles.push(scope.spawn(move || -> Result<()> {
                for (&target, slot) in t_chunk.iter().zip(p_chunk.iter_mut()) {
                    if target >= store.len() {
                        bail!("target index {} out of range (nraw={})", target, store.len());
                    }
                    *slot = select_align_path(
                        seq1,
                        kmer1,
                        kmer8_1,
                        kord1,
                        store.seq(target),
                        store.kmer(target),
                        store.kmer8(target),
                        store.kord(target),
                        params,
                    );
                }
                Ok(())
            }));
        }
        for h in handles {
            h.join()
                .map_err(|_| anyhow::anyhow!("worker thread panicked in classify_compare_paths"))??;
        }
        Ok(())
    })?;
    Ok(paths)
}

fn run_cpu_compare_slots(
    store: &SeqStore,
    center: usize,
    cpu_slots: &[(usize, usize, AlignPath)],
    params: &CompareParams,
    err: &ErrMatrix<'_>,
    use_quals: bool,
    num_threads: usize,
) -> Result<Vec<PairResult>> {
    if cpu_slots.is_empty() {
        return Ok(Vec::new());
    }
    let seq1 = store.seq(center);
    let threads = num_threads.max(1).min(cpu_slots.len());
    if threads <= 1 {
        let mut res = Vec::with_capacity(cpu_slots.len());
        for &(_, target, path) in cpu_slots {
            res.push(compare_one_non_homo(
                seq1,
                store.seq(target),
                store.qual(target),
                path,
                params,
                err,
                use_quals,
            )?);
        }
        return Ok(res);
    }

    let mut res = vec![
        PairResult {
            lambda: 0.0,
            hamming: None,
            path: AlignPath::KmerFiltered,
        };
        cpu_slots.len()
    ];
    let chunk_size = cpu_slots.len().div_ceil(threads);
    std::thread::scope(|scope| -> Result<()> {
        let mut handles = Vec::with_capacity(threads);
        for (s_chunk, r_chunk) in cpu_slots.chunks(chunk_size).zip(res.chunks_mut(chunk_size)) {
            handles.push(scope.spawn(move || -> Result<()> {
                for (&(_, target, path), slot) in s_chunk.iter().zip(r_chunk.iter_mut()) {
                    *slot = compare_one_non_homo(
                        seq1,
                        store.seq(target),
                        store.qual(target),
                        path,
                        params,
                        err,
                        use_quals,
                    )?;
                }
                Ok(())
            }));
        }
        for h in handles {
            h.join()
                .map_err(|_| anyhow::anyhow!("worker thread panicked in run_cpu_compare_slots"))??;
        }
        Ok(())
    })?;
    Ok(res)
}

/// Shared host/accelerator dispatch for `compare_batch` (used by both [`EmuBackend`] and `CudaBackend`).
///
/// Screens k-mers and runs non-`Homo` paths (`Gapless`, `Vectorized`, `EndsFree`) using `num_threads`
/// concurrently with `homo_fn` (which executes `AlignPath::Homo` pairs on the accelerator/emulator).
#[allow(clippy::too_many_arguments)]
pub fn dispatch_compare_batch<F>(
    store: &SeqStore,
    center: usize,
    targets: &[usize],
    params: &CompareParams,
    err: &ErrMatrix<'_>,
    use_quals: bool,
    num_threads: usize,
    homo_fn: F,
) -> Result<Vec<PairResult>>
where
    F: FnOnce(&[(usize, usize)]) -> Result<Vec<(f64, u32)>> + Send,
{
    if targets.is_empty() {
        return Ok(Vec::new());
    }
    if center >= store.len() {
        bail!(
            "center index {} out of range (nraw={})",
            center,
            store.len()
        );
    }

    let paths = classify_compare_paths(store, center, targets, params, num_threads)?;

    let mut out = vec![
        PairResult {
            lambda: 0.0,
            hamming: None,
            path: AlignPath::KmerFiltered,
        };
        targets.len()
    ];
    let mut homo_slots: Vec<(usize, usize)> = Vec::new();
    let mut cpu_slots: Vec<(usize, usize, AlignPath)> = Vec::new();

    for (slot_idx, (&target, &path)) in targets.iter().zip(paths.iter()).enumerate() {
        match path {
            AlignPath::KmerFiltered => {}
            AlignPath::Homo => homo_slots.push((slot_idx, target)),
            other => cpu_slots.push((slot_idx, target, other)),
        }
    }

    let (homo_results, cpu_results) = match (homo_slots.is_empty(), cpu_slots.is_empty()) {
        (true, true) => (Vec::new(), Vec::new()),
        (false, true) => (homo_fn(&homo_slots)?, Vec::new()),
        (true, false) => (
            Vec::new(),
            run_cpu_compare_slots(store, center, &cpu_slots, params, err, use_quals, num_threads)?,
        ),
        (false, false) => std::thread::scope(|scope| -> Result<FusedAndPairResults> {
            let homo_handle = scope.spawn(|| homo_fn(&homo_slots));
            let cpu_res = run_cpu_compare_slots(
                store,
                center,
                &cpu_slots,
                params,
                err,
                use_quals,
                num_threads,
            );
            let homo_res = homo_handle
                .join()
                .map_err(|_| anyhow::anyhow!("homo_fn thread panicked in dispatch_compare_batch"))??;
            Ok((homo_res, cpu_res?))
        })?,
    };

    for (&(slot_idx, _), (lambda, hamming)) in homo_slots.iter().zip(homo_results) {
        out[slot_idx] = PairResult {
            lambda,
            hamming: Some(hamming),
            path: AlignPath::Homo,
        };
    }
    for (&(slot_idx, _, _), pr) in cpu_slots.iter().zip(cpu_results) {
        out[slot_idx] = pr;
    }

    Ok(out)
}

fn classify_subs_paths(
    store: &SeqStore,
    pairs: &[(usize, usize)],
    params: &CompareParams,
    num_threads: usize,
) -> Result<Vec<AlignPath>> {
    let threads = num_threads.max(1).min(pairs.len());
    if threads <= 1 {
        let mut paths = Vec::with_capacity(pairs.len());
        for &(ref_idx, query_idx) in pairs {
            if ref_idx >= store.len() || query_idx >= store.len() {
                bail!(
                    "pair ({}, {}) out of range (nraw={})",
                    ref_idx,
                    query_idx,
                    store.len()
                );
            }
            paths.push(select_align_path(
                store.seq(ref_idx),
                store.kmer(ref_idx),
                store.kmer8(ref_idx),
                store.kord(ref_idx),
                store.seq(query_idx),
                store.kmer(query_idx),
                store.kmer8(query_idx),
                store.kord(query_idx),
                params,
            ));
        }
        return Ok(paths);
    }

    let mut paths = vec![AlignPath::KmerFiltered; pairs.len()];
    let chunk_size = pairs.len().div_ceil(threads);
    std::thread::scope(|scope| -> Result<()> {
        let mut handles = Vec::with_capacity(threads);
        for (p_chunk, out_chunk) in pairs.chunks(chunk_size).zip(paths.chunks_mut(chunk_size)) {
            handles.push(scope.spawn(move || -> Result<()> {
                for (&(ref_idx, query_idx), slot) in p_chunk.iter().zip(out_chunk.iter_mut()) {
                    if ref_idx >= store.len() || query_idx >= store.len() {
                        bail!(
                            "pair ({}, {}) out of range (nraw={})",
                            ref_idx,
                            query_idx,
                            store.len()
                        );
                    }
                    *slot = select_align_path(
                        store.seq(ref_idx),
                        store.kmer(ref_idx),
                        store.kmer8(ref_idx),
                        store.kord(ref_idx),
                        store.seq(query_idx),
                        store.kmer(query_idx),
                        store.kmer8(query_idx),
                        store.kord(query_idx),
                        params,
                    );
                }
                Ok(())
            }));
        }
        for h in handles {
            h.join()
                .map_err(|_| anyhow::anyhow!("worker thread panicked in classify_subs_paths"))??;
        }
        Ok(())
    })?;
    Ok(paths)
}

fn run_cpu_subs_slots(
    store: &SeqStore,
    cpu_slots: &[(usize, usize, usize, AlignPath)],
    params: &CompareParams,
    num_threads: usize,
) -> Result<Vec<Option<Sub>>> {
    if cpu_slots.is_empty() {
        return Ok(Vec::new());
    }
    let threads = num_threads.max(1).min(cpu_slots.len());
    if threads <= 1 {
        let mut res = Vec::with_capacity(cpu_slots.len());
        for &(_, ref_idx, query_idx, path) in cpu_slots {
            res.push(sub_one_non_homo(store, ref_idx, query_idx, path, params)?);
        }
        return Ok(res);
    }

    let mut res: Vec<Option<Sub>> = vec![None; cpu_slots.len()];
    let chunk_size = cpu_slots.len().div_ceil(threads);
    std::thread::scope(|scope| -> Result<()> {
        let mut handles = Vec::with_capacity(threads);
        for (s_chunk, r_chunk) in cpu_slots.chunks(chunk_size).zip(res.chunks_mut(chunk_size)) {
            handles.push(scope.spawn(move || -> Result<()> {
                for (&(_, ref_idx, query_idx, path), slot) in s_chunk.iter().zip(r_chunk.iter_mut()) {
                    *slot = sub_one_non_homo(store, ref_idx, query_idx, path, params)?;
                }
                Ok(())
            }));
        }
        for h in handles {
            h.join()
                .map_err(|_| anyhow::anyhow!("worker thread panicked in run_cpu_subs_slots"))??;
        }
        Ok(())
    })?;
    Ok(res)
}

/// Shared host/accelerator dispatch for `subs_batch` (used by both [`EmuBackend`] and `CudaBackend`).
pub fn dispatch_subs_batch<F>(
    store: &SeqStore,
    pairs: &[(usize, usize)],
    params: &CompareParams,
    num_threads: usize,
    homo_fn: F,
) -> Result<SubBatch>
where
    F: FnOnce(&[(usize, usize, usize)]) -> Result<Vec<Sub>> + Send,
{
    if pairs.is_empty() {
        return Ok(SubBatch {
            has_quals: store.has_quals,
            ..Default::default()
        });
    }

    let paths = classify_subs_paths(store, pairs, params, num_threads)?;

    let mut subs: Vec<Option<Sub>> = vec![None; pairs.len()];
    let mut homo_slots: Vec<(usize, usize, usize)> = Vec::new();
    let mut cpu_slots: Vec<(usize, usize, usize, AlignPath)> = Vec::new();

    for (idx, (&(ref_idx, query_idx), &path)) in pairs.iter().zip(paths.iter()).enumerate() {
        if path == AlignPath::Homo {
            homo_slots.push((idx, ref_idx, query_idx));
        } else if path != AlignPath::KmerFiltered {
            cpu_slots.push((idx, ref_idx, query_idx, path));
        }
    }

    let (homo_results, cpu_results) = match (homo_slots.is_empty(), cpu_slots.is_empty()) {
        (true, true) => (Vec::new(), Vec::new()),
        (false, true) => (homo_fn(&homo_slots)?, Vec::new()),
        (true, false) => (
            Vec::new(),
            run_cpu_subs_slots(store, &cpu_slots, params, num_threads)?,
        ),
        (false, false) => std::thread::scope(|scope| -> Result<(Vec<Sub>, Vec<Option<Sub>>)> {
            let homo_handle = scope.spawn(|| homo_fn(&homo_slots));
            let cpu_res = run_cpu_subs_slots(store, &cpu_slots, params, num_threads);
            let homo_res = homo_handle
                .join()
                .map_err(|_| anyhow::anyhow!("homo_fn thread panicked in dispatch_subs_batch"))??;
            Ok((homo_res, cpu_res?))
        })?,
    };

    for (&(slot_idx, _, _), sub) in homo_slots.iter().zip(homo_results) {
        subs[slot_idx] = Some(sub);
    }
    for (&(slot_idx, _, _, _), sub_opt) in cpu_slots.iter().zip(cpu_results) {
        subs[slot_idx] = sub_opt;
    }

    Ok(SubBatch::from_subs(subs, store.has_quals))
}

impl CompareBackend for EmuBackend {
    fn compare_batch(
        &self,
        store: &SeqStore,
        center: usize,
        targets: &[usize],
        params: &CompareParams,
        err: &ErrMatrix<'_>,
        use_quals: bool,
    ) -> Result<Vec<PairResult>> {
        let seq1 = if center < store.len() {
            store.seq(center)
        } else {
            &[]
        };
        dispatch_compare_batch(
            store,
            center,
            targets,
            params,
            err,
            use_quals,
            self.num_threads,
            |homo_slots| {
                let mut scratch = EmuScratch::default();
                let len1 = seq1.len();
                let mut geoms = Vec::with_capacity(homo_slots.len());
                let mut p_offsets = Vec::with_capacity(homo_slots.len());
                let mut b0_offsets = Vec::with_capacity(homo_slots.len());
                let mut d_global_offsets = Vec::with_capacity(homo_slots.len());
                let mut total_p = 0usize;
                let mut total_b0 = 0usize;
                let mut total_d_global = 0usize;
                let mut max_smem_diag = 1usize;

                for &(_, target) in homo_slots {
                    let len2 = store.seq_lens[target];
                    let geom = BandGeom::new(len1, len2, params.band_size);
                    p_offsets.push(total_p);
                    b0_offsets.push(total_b0);
                    d_global_offsets.push(total_d_global);
                    total_p += (len1 + 1) * geom.band_w;
                    total_b0 += len2;
                    if geom.diag_stride <= SMEM_DIAG_LIMIT {
                        max_smem_diag = max_smem_diag.max(geom.diag_stride);
                    } else {
                        total_d_global += 3 * geom.diag_stride;
                    }
                    geoms.push(geom);
                }

                scratch.p.resize(total_p.max(1), 0);
                scratch.aligned_b0.resize(total_b0.max(1), 0);
                scratch.d_global.resize(total_d_global.max(1), 0);
                scratch.smem.resize(3 * max_smem_diag, 0);

                let mut res = Vec::with_capacity(homo_slots.len());
                for (k, &(_, target)) in homo_slots.iter().enumerate() {
                    let geom = &geoms[k];
                    let seq2 = store.seq(target);
                    let p_len = (len1 + 1) * geom.band_w;
                    let p_off = p_offsets[k];
                    let b0_off = b0_offsets[k];
                    let d_len = 3 * geom.diag_stride;
                    let d_buf = if geom.diag_stride <= SMEM_DIAG_LIMIT {
                        &mut scratch.smem[..d_len]
                    } else {
                        let d_off = d_global_offsets[k];
                        &mut scratch.d_global[d_off..d_off + d_len]
                    };

                    let (lambda, hamming) = emu_homo_align_and_lambda_with_bufs(
                        seq1,
                        seq2,
                        store.qual(target),
                        params.match_score,
                        params.mismatch,
                        params.gap_pen,
                        params.homo_gap_pen,
                        geom,
                        err.ncol,
                        err.data,
                        use_quals,
                        d_buf,
                        &mut scratch.p[p_off..p_off + p_len],
                        &mut scratch.aligned_b0[b0_off..b0_off + seq2.len()],
                    )?;
                    res.push((lambda, hamming));
                }
                Ok(res)
            },
        )
    }

    fn subs_batch(
        &self,
        store: &SeqStore,
        pairs: &[(usize, usize)],
        params: &CompareParams,
    ) -> Result<SubBatch> {
        dispatch_subs_batch(store, pairs, params, self.num_threads, |homo_slots| {
            let mut scratch = EmuScratch::default();
            let mut geoms = Vec::with_capacity(homo_slots.len());
            let mut p_offsets = Vec::with_capacity(homo_slots.len());
            let mut d_global_offsets = Vec::with_capacity(homo_slots.len());
            let mut total_p = 0usize;
            let mut total_d_global = 0usize;
            let mut max_smem_diag = 1usize;

            for &(_, ref_idx, query_idx) in homo_slots {
                let len1 = store.seq_lens[ref_idx];
                let len2 = store.seq_lens[query_idx];
                let geom = BandGeom::new(len1, len2, params.band_size);
                p_offsets.push(total_p);
                d_global_offsets.push(total_d_global);
                total_p += (len1 + 1) * geom.band_w;
                if geom.diag_stride <= SMEM_DIAG_LIMIT {
                    max_smem_diag = max_smem_diag.max(geom.diag_stride);
                } else {
                    total_d_global += 3 * geom.diag_stride;
                }
                geoms.push(geom);
            }

            scratch.p.resize(total_p.max(1), 0);
            scratch.d_global.resize(total_d_global.max(1), 0);
            scratch.smem.resize(3 * max_smem_diag, 0);

            let mut res = Vec::with_capacity(homo_slots.len());
            for (k, &(_, ref_idx, query_idx)) in homo_slots.iter().enumerate() {
                let geom = &geoms[k];
                let len1 = store.seq_lens[ref_idx];
                let p_len = (len1 + 1) * geom.band_w;
                let p_off = p_offsets[k];
                let d_len = 3 * geom.diag_stride;
                let d_buf = if geom.diag_stride <= SMEM_DIAG_LIMIT {
                    &mut scratch.smem[..d_len]
                } else {
                    let d_off = d_global_offsets[k];
                    &mut scratch.d_global[d_off..d_off + d_len]
                };

                res.push(emu_homo_align_and_subs_with_bufs(
                    store.seq(ref_idx),
                    store.seq(query_idx),
                    store.qual(ref_idx),
                    store.qual(query_idx),
                    params.match_score,
                    params.mismatch,
                    params.gap_pen,
                    params.homo_gap_pen,
                    geom,
                    d_buf,
                    &mut scratch.p[p_off..p_off + p_len],
                )?);
            }
            Ok(res)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::containers::Raw;
    use crate::soa::CpuBackend;

    #[test]
    fn emu_backend_empty_targets_and_pairs() {
        let store = SeqStore::default();
        let emu = EmuBackend::new();
        let err_data = vec![0.25_f64; 16 * 5];
        let err = ErrMatrix::new(&err_data, 5);
        let params = CompareParams {
            match_score: 5,
            mismatch: -4,
            gap_pen: -8,
            homo_gap_pen: -1,
            use_kmers: true,
            kdist_cutoff: 0.42,
            band_size: 16,
            vectorized_alignment: false,
            sse: 2,
            gapless: true,
            greedy: true,
        };

        assert!(emu
            .compare_batch(&store, 0, &[], &params, &err, true)
            .unwrap()
            .is_empty());
        assert!(emu.subs_batch(&store, &[], &params).unwrap().is_empty());
    }

    #[test]
    fn emu_vs_cpu_homo_edge_cases() {
        let seqs: &[&[u8]] = &[
            b"AAAACCCCGGGGTTTT",
            b"AAACCCGGGTTT",
            b"AAAACCCCGGGGTTTTACGT",
            b"ACGTAAAACCCC",
            b"ACGTGA",
        ];
        let raws: Vec<Raw> = seqs
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let q = vec![30.0; s.len()];
                Raw::new(s, Some(&q), (100 - i) as u32, false).unwrap()
            })
            .collect();
        let store = SeqStore::from_raws(&raws);
        let mut err_data = vec![0.001_f64; 16 * 41];
        for b in 0..4 {
            for q in 0..41 {
                err_data[(b * 4 + b) * 41 + q] = 0.997;
            }
        }
        let err = ErrMatrix::new(&err_data, 41);

        let cpu = CpuBackend::new(1);
        let emu = EmuBackend::new();

        for band_size in [-1, 2, 16] {
            let params = CompareParams {
                match_score: 5,
                mismatch: -4,
                gap_pen: -8,
                homo_gap_pen: -1,
                use_kmers: false,
                kdist_cutoff: 1.0,
                band_size,
                vectorized_alignment: false,
                sse: 2,
                gapless: false,
                greedy: true,
            };

            for center in 0..store.len() {
                let targets: Vec<usize> = (0..store.len()).collect();
                let rc = cpu
                    .compare_batch(&store, center, &targets, &params, &err, true)
                    .unwrap();
                let re = emu
                    .compare_batch(&store, center, &targets, &params, &err, true)
                    .unwrap();
                for (t, (pc, pe)) in rc.iter().zip(re.iter()).enumerate() {
                    assert_eq!(
                        pc.lambda.to_bits(),
                        pe.lambda.to_bits(),
                        "band={} center={} target={}",
                        band_size,
                        center,
                        t
                    );
                    assert_eq!(pc.hamming, pe.hamming);
                    assert_eq!(pc.path, pe.path);
                }

                let pairs: Vec<(usize, usize)> =
                    targets.iter().map(|&t| (center, t)).collect();
                let sc = cpu.subs_batch(&store, &pairs, &params).unwrap();
                let se = emu.subs_batch(&store, &pairs, &params).unwrap();
                assert_eq!(sc, se, "subs_batch band={} center={}", band_size, center);
            }
        }
    }

    fn make_synthetic_homo_seq(len: usize, variant: usize) -> Vec<u8> {
        let motifs: [&[u8]; 4] = [b"AAAACGT", b"CCCCGTA", b"GGGGATC", b"TTTTACG"];
        let mut s = Vec::with_capacity(len + 16);
        let mut idx = 0usize;
        while s.len() < len {
            s.extend_from_slice(motifs[(idx + variant) % 4]);
            if variant == 1 && idx % 40 == 7 {
                // Substitution
                let last = s.len() - 1;
                s[last] = if s[last] == b'A' { b'G' } else { b'A' };
            }
            if variant == 1 && idx % 65 == 13 {
                // Indel inside homopolymer
                s.push(b'A');
            }
            if variant == 2 && idx % 50 == 11 {
                s.pop();
            }
            idx += 1;
        }
        s.truncate(len);
        s
    }

    #[test]
    fn emu_vs_cpu_diag_stride_gt_4000_unbanded() {
        let s0 = make_synthetic_homo_seq(4100, 0);
        let s1 = make_synthetic_homo_seq(4120, 1);
        let geom = BandGeom::new(s0.len(), s1.len(), -1);
        assert!(geom.diag_stride > SMEM_DIAG_LIMIT);

        let r0 = Raw::new(&s0, Some(&vec![32.0; s0.len()]), 200, false).unwrap();
        let r1 = Raw::new(&s1, Some(&vec![28.0; s1.len()]), 40, false).unwrap();
        let store = SeqStore::from_raws(&[r0, r1]);

        let mut err_data = vec![0.001_f64; 16 * 41];
        for b in 0..4 {
            for q in 0..41 {
                err_data[(b * 4 + b) * 41 + q] = 0.997;
            }
        }
        let err = ErrMatrix::new(&err_data, 41);

        let params = CompareParams {
            match_score: 5,
            mismatch: -4,
            gap_pen: -8,
            homo_gap_pen: -1,
            use_kmers: false,
            kdist_cutoff: 1.0,
            band_size: -1,
            vectorized_alignment: false,
            sse: 2,
            gapless: false,
            greedy: true,
        };

        let cpu = CpuBackend::new(1);
        let emu = EmuBackend::new();

        let rc = cpu.compare_batch(&store, 0, &[0, 1], &params, &err, true).unwrap();
        let re = emu.compare_batch(&store, 0, &[0, 1], &params, &err, true).unwrap();
        for (k, (pc, pe)) in rc.iter().zip(re.iter()).enumerate() {
            assert_eq!(pc.lambda.to_bits(), pe.lambda.to_bits(), "pair {}", k);
            assert_eq!(pc.hamming, pe.hamming, "pair {}", k);
            assert_eq!(pc.path, pe.path, "pair {}", k);
        }

        let sc = cpu.subs_batch(&store, &[(0, 1), (1, 0)], &params).unwrap();
        let se = emu.subs_batch(&store, &[(0, 1), (1, 0)], &params).unwrap();
        assert_eq!(sc, se);
    }

    #[test]
    fn emu_vs_cpu_mixed_batch_smem_and_global() {
        // Center len 120, targets: 120 (diag_stride=17 <= 4000), 8200 (diag_stride=4057 > 4000), 135 (diag_stride=24 <= 4000)
        let s0 = make_synthetic_homo_seq(120, 0);
        let s1 = make_synthetic_homo_seq(120, 1);
        let s2 = make_synthetic_homo_seq(8200, 0);
        let s3 = make_synthetic_homo_seq(135, 2);

        assert!(BandGeom::new(s0.len(), s1.len(), 16).diag_stride <= SMEM_DIAG_LIMIT);
        assert!(BandGeom::new(s0.len(), s2.len(), 16).diag_stride > SMEM_DIAG_LIMIT);
        assert!(BandGeom::new(s0.len(), s3.len(), 16).diag_stride <= SMEM_DIAG_LIMIT);

        let raws = vec![
            Raw::new(&s0, Some(&vec![32.0; s0.len()]), 500, false).unwrap(),
            Raw::new(&s1, Some(&vec![30.0; s1.len()]), 100, false).unwrap(),
            Raw::new(&s2, Some(&vec![25.0; s2.len()]), 50, false).unwrap(),
            Raw::new(&s3, Some(&vec![28.0; s3.len()]), 25, false).unwrap(),
        ];
        let store = SeqStore::from_raws(&raws);

        let mut err_data = vec![0.001_f64; 16 * 41];
        for b in 0..4 {
            for q in 0..41 {
                err_data[(b * 4 + b) * 41 + q] = 0.997;
            }
        }
        let err = ErrMatrix::new(&err_data, 41);

        let params = CompareParams {
            match_score: 5,
            mismatch: -4,
            gap_pen: -8,
            homo_gap_pen: -1,
            use_kmers: false,
            kdist_cutoff: 1.0,
            band_size: 16,
            vectorized_alignment: false,
            sse: 2,
            gapless: false,
            greedy: true,
        };

        let cpu = CpuBackend::new(1);
        let emu = EmuBackend::new();

        let rc = cpu
            .compare_batch(&store, 0, &[1, 2, 3], &params, &err, true)
            .unwrap();
        let re = emu
            .compare_batch(&store, 0, &[1, 2, 3], &params, &err, true)
            .unwrap();
        for (k, (pc, pe)) in rc.iter().zip(re.iter()).enumerate() {
            assert_eq!(pc.lambda.to_bits(), pe.lambda.to_bits(), "pair {}", k);
            assert_eq!(pc.hamming, pe.hamming, "pair {}", k);
            assert_eq!(pc.path, pe.path, "pair {}", k);
        }

        let sc = cpu
            .subs_batch(&store, &[(0, 1), (0, 2), (0, 3)], &params)
            .unwrap();
        let se = emu
            .subs_batch(&store, &[(0, 1), (0, 2), (0, 3)], &params)
            .unwrap();
        assert_eq!(sc, se);
    }

    #[test]
    fn emu_multithread_mixed_paths_bitwise_identical() {
        // Mix identical (gapless), near-identical homopolymer (homo), and distant (kmer filtered)
        let base = b"ACGTACGTAAAACCCCGGGGTTTTACGTACGT".to_vec();
        let mut near = base.clone();
        near[10] = b'G'; // 1 sub -> homo
        let mut identical = base.clone();
        identical[0] = b'A'; // identical -> gapless
        let distant = b"TTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT".to_vec(); // kmer filtered when cutoff=0.42

        let seqs = [base, identical, near, distant];
        let raws: Vec<Raw> = seqs
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let q = vec![30.0; s.len()];
                Raw::new(s, Some(&q), (100 - i) as u32, false).unwrap()
            })
            .collect();
        let store = SeqStore::from_raws(&raws);

        let mut err_data = vec![0.001_f64; 16 * 41];
        for b in 0..4 {
            for q in 0..41 {
                err_data[(b * 4 + b) * 41 + q] = 0.997;
            }
        }
        let err = ErrMatrix::new(&err_data, 41);

        let cpu = CpuBackend::new(1);
        let emu = EmuBackend::with_threads(4);

        let targets: Vec<usize> = (0..store.len()).collect();
        let pairs: Vec<(usize, usize)> = (0..store.len()).map(|t| (0, t)).collect();

        // 1. Homo + Gapless + KmerFiltered concurrently
        let params_homo = CompareParams {
            match_score: 5,
            mismatch: -4,
            gap_pen: -8,
            homo_gap_pen: -1,
            use_kmers: true,
            kdist_cutoff: 0.42,
            band_size: 16,
            vectorized_alignment: false,
            sse: 2,
            gapless: true,
            greedy: true,
        };
        let rc = cpu
            .compare_batch(&store, 0, &targets, &params_homo, &err, true)
            .unwrap();
        let re = emu
            .compare_batch(&store, 0, &targets, &params_homo, &err, true)
            .unwrap();
        assert_eq!(rc.len(), re.len());
        for (k, (pc, pe)) in rc.iter().zip(re.iter()).enumerate() {
            assert_eq!(pc.lambda.to_bits(), pe.lambda.to_bits(), "homo pair {}", k);
            assert_eq!(pc.hamming, pe.hamming, "homo pair {}", k);
            assert_eq!(pc.path, pe.path, "homo pair {}", k);
        }
        assert_eq!(
            cpu.subs_batch(&store, &pairs, &params_homo).unwrap(),
            emu.subs_batch(&store, &pairs, &params_homo).unwrap()
        );

        // 2. EndsFree + Vectorized + unbanded (band_size=-1)
        for (vectorized, homo_gap, band) in [
            (false, -8, 16), // EndsFree
            (true, -8, 16),  // Vectorized
            (false, -1, -1), // Unbanded Homo
        ] {
            let params = CompareParams {
                vectorized_alignment: vectorized,
                homo_gap_pen: homo_gap,
                band_size: band,
                ..params_homo
            };
            let rc = cpu
                .compare_batch(&store, 0, &targets, &params, &err, true)
                .unwrap();
            let re = emu
                .compare_batch(&store, 0, &targets, &params, &err, true)
                .unwrap();
            for (k, (pc, pe)) in rc.iter().zip(re.iter()).enumerate() {
                assert_eq!(pc.lambda.to_bits(), pe.lambda.to_bits(), "mode {:?} pair {}", (vectorized, homo_gap, band), k);
                assert_eq!(pc.hamming, pe.hamming);
                assert_eq!(pc.path, pe.path);
            }
            assert_eq!(
                cpu.subs_batch(&store, &pairs, &params).unwrap(),
                emu.subs_batch(&store, &pairs, &params).unwrap()
            );
        }
    }
}
