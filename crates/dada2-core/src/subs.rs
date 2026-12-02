//! Substitution representation and extraction from alignments,
//! ported from `upstream/dada2-1.40.0/src/nwalign_endsfree.cpp:570-672`
//! and `upstream/dada2-1.40.0/src/dada.h:49-62`.

use anyhow::Result;

use crate::align::{raw_align, Alignment};
use crate::containers::Raw;

/// Sentinel value in `Sub::map` indicating a gap in the aligned sequence (`GAP_GLYPH` in `dada.h:31`).
pub const GAP_GLYPH: u16 = 9999;

/// Compressed representation of substitutions of `seq1` relative to reference `seq0`.
///
/// Source: `Sub` in `upstream/dada2-1.40.0/src/dada.h:53-62`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sub {
    /// Number of substitutions (excluding gaps and `N`s).
    pub nsubs: usize,
    /// Length of the reference sequence (`seq0`).
    pub len0: usize,
    /// Map from 0-based position in `seq0` to 0-based position in `seq1`, or [`GAP_GLYPH`].
    pub map: Vec<u16>,
    /// 0-based positions in `seq0` where substitutions occur.
    pub pos: Vec<u16>,
    /// Reference nucleotide (`1..=4`) at each substitution.
    pub nt0: Vec<u8>,
    /// Aligned nucleotide (`1..=4`) at each substitution.
    pub nt1: Vec<u8>,
    /// Rounded quality score in `raw0` at each substitution.
    pub q0: Option<Vec<u8>>,
    /// Rounded quality score in `raw1` at each substitution.
    pub q1: Option<Vec<u8>>,
}

/// Extract a [`Sub`] from an optional pairwise [`Alignment`].
/// Returns `None` if `al` is `None`.
///
/// Source: `al2subs` in `upstream/dada2-1.40.0/src/nwalign_endsfree.cpp:570-639`.
pub fn al2subs(al: Option<&Alignment>) -> Option<Sub> {
    let al = al?;
    let al0 = &al.al0;
    let al1 = &al.al1;
    let align_length = al0.len();

    let mut len0 = 0usize;
    let mut nsubs = 0usize;
    for i in 0..align_length {
        let is_nt0 = matches!(al0[i], 1..=5);
        let is_nt1 = matches!(al1[i], 1..=5);
        if is_nt0 {
            len0 += 1;
        }
        if is_nt0 && is_nt1 && al0[i] != al1[i] && al0[i] != 5 && al1[i] != 5 {
            nsubs += 1;
        }
    }

    let mut map = vec![0u16; len0];
    let mut pos = Vec::with_capacity(nsubs);
    let mut nt0 = Vec::with_capacity(nsubs);
    let mut nt1 = Vec::with_capacity(nsubs);

    let mut i0: isize = -1;
    let mut i1: isize = -1;
    for i in 0..align_length {
        let is_nt0 = matches!(al0[i], 1..=5);
        let is_nt1 = matches!(al1[i], 1..=5);
        if is_nt0 {
            i0 += 1;
        }
        if is_nt1 {
            i1 += 1;
        }

        if is_nt0 {
            map[i0 as usize] = if is_nt1 { i1 as u16 } else { GAP_GLYPH };
        }

        if is_nt0 && is_nt1 && al0[i] != al1[i] && al0[i] != 5 && al1[i] != 5 {
            pos.push(i0 as u16);
            nt0.push(al0[i]);
            nt1.push(al1[i]);
        }
    }

    Some(Sub {
        nsubs,
        len0,
        map,
        pos,
        nt0,
        nt1,
        q0: None,
        q1: None,
    })
}

/// Attach rounded quality scores `rq0`/`rq1` to an optional [`Alignment`] and build a [`Sub`].
pub fn sub_from_alignment_with_quals(
    al: Option<&Alignment>,
    rq0: Option<&[u8]>,
    rq1: Option<&[u8]>,
) -> Option<Sub> {
    #[cfg(feature = "profiling")]
    let t_sub = std::time::Instant::now();

    let mut sub = match al2subs(al) {
        Some(s) => s,
        None => {
            #[cfg(feature = "profiling")]
            {
                let dt = t_sub.elapsed().as_nanos();
                crate::profile::with_profile(|p| {
                    if !p.in_final_subs {
                        p.al2subs_sub_new_ns += dt;
                    }
                });
            }
            return None;
        }
    };

    if let (Some(rq0), Some(rq1)) = (rq0, rq1) {
        let mut q0 = Vec::with_capacity(sub.nsubs);
        let mut q1 = Vec::with_capacity(sub.nsubs);
        for s in 0..sub.nsubs {
            let p0 = sub.pos[s] as usize;
            let p1 = sub.map[p0] as usize;
            q0.push(rq0[p0]);
            q1.push(rq1[p1]);
        }
        sub.q0 = Some(q0);
        sub.q1 = Some(q1);
    }

    #[cfg(feature = "profiling")]
    {
        let dt = t_sub.elapsed().as_nanos();
        crate::profile::with_profile(|p| {
            if !p.in_final_subs {
                p.al2subs_sub_new_ns += dt;
            }
        });
    }

    Some(sub)
}

/// Align `raw0` and `raw1` via `raw_align`, convert to [`Sub`], and attach `q0`/`q1`
/// from rounded quality scores when both `Raw`s have qualities.
///
/// Source: `sub_new` in `upstream/dada2-1.40.0/src/nwalign_endsfree.cpp:642-672`.
#[allow(clippy::too_many_arguments)]
pub fn sub_new(
    raw0: &Raw,
    raw1: &Raw,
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
) -> Result<Option<Sub>> {
    let al = raw_align(
        raw0,
        raw1,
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

    Ok(sub_from_alignment_with_quals(
        al.as_ref(),
        raw0.qual.as_deref(),
        raw1.qual.as_deref(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn al2subs_none_returns_none() {
        assert!(al2subs(None).is_none());
    }

    #[test]
    fn al2subs_gaps_and_n_handling() {
        // seq0: A C - G N T  (len0 = 5: A=0, C=1, G=2, N=3, T=4)
        // seq1: A G T - C A  (len1 = 5: A=0, G=1, T=2, C=3, A=4)
        let al = Alignment {
            al0: vec![1, 2, b'-', 3, 5, 4],
            al1: vec![1, 3, 4, b'-', 2, 1],
        };
        let sub = al2subs(Some(&al)).unwrap();
        assert_eq!(sub.len0, 5);
        assert_eq!(sub.map, vec![0, 1, GAP_GLYPH, 3, 4]);
        // Substitutions: C->G at pos0=1, T->A at pos0=4 (N->C ignored)
        assert_eq!(sub.nsubs, 2);
        assert_eq!(sub.pos, vec![1, 4]);
        assert_eq!(sub.nt0, vec![2, 4]);
        assert_eq!(sub.nt1, vec![3, 1]);
        assert!(sub.q0.is_none());
        assert!(sub.q1.is_none());
    }

    #[test]
    fn sub_new_populates_quals() {
        let q0 = [
            30.0, 20.4, 25.5, 40.0, 35.0, 38.0, 30.0, 30.0, 30.0, 30.0, 30.0, 30.0,
        ];
        let q1 = [
            31.0, 15.5, 26.0, 40.0, 35.0, 38.0, 30.0, 30.0, 30.0, 30.0, 30.0, 30.0,
        ];
        let r0 = Raw::new(b"ACGTACGTACGT", Some(&q0), 100, false).unwrap();
        let r1 = Raw::new(b"AGGTACGTACGT", Some(&q1), 10, false).unwrap();
        let sub = sub_new(&r0, &r1, 5, -4, -8, -1, true, 0.42, 16, false, 2, true)
            .unwrap()
            .unwrap();
        assert_eq!(sub.nsubs, 1);
        assert_eq!(sub.pos, vec![1]);
        assert_eq!(sub.q0.unwrap(), vec![20]);
        assert_eq!(sub.q1.unwrap(), vec![16]);
    }
}
