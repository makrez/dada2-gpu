//! K-mer assignment and distance functions, ported from `upstream/dada2-1.40.0/src/kmers.cpp`
//! and `upstream/dada2-1.40.0/src/misc.cpp`.
//!
//! All distance functions are implemented in portable scalar Rust while reproducing the
//! exact behavior (including SSE2 8-bit saturation overflow, `kord_dist_SSEi` missing
//! `len1 != len2` check, and floating-point operation order) of the C/SSE2 reference.

use anyhow::{bail, Result};

/// Maximum sequence length supported by DADA2 (`SEQLEN` in `dada.h:24`).
pub const SEQLEN: usize = 9999;

/// Default k-mer size used in DADA2 (`KMER_SIZE` in `dada.h`).
pub const KMER_SIZE: usize = 5;

/// Convert ASCII DNA sequence (`A`, `C`, `G`, `T`, `N`, `-`) to DADA2 integer encoding:
/// `A -> 1`, `C -> 2`, `G -> 3`, `T -> 4`, `N -> 5`, `- -> b'-'`.
///
/// Source: `nt2int` in `upstream/dada2-1.40.0/src/misc.cpp:38-68`.
pub fn nt2int(iseq: &[u8]) -> Result<Vec<u8>> {
    let mut oseq = Vec::with_capacity(iseq.len());
    for &b in iseq {
        let v = match b {
            b'A' => 1,
            b'C' => 2,
            b'G' => 3,
            b'T' => 4,
            b'N' => 5,
            b'-' => b'-',
            _ => bail!("invalid nucleotide character in input: {:?}", b as char),
        };
        oseq.push(v);
    }
    Ok(oseq)
}

/// Convert DADA2 integer encoding (`1..=5`, `b'-'`) back to ASCII DNA (`A`, `C`, `G`, `T`, `N`, `-`).
///
/// Source: `int2nt` in `upstream/dada2-1.40.0/src/misc.cpp:71-99`.
pub fn int2nt(iseq: &[u8]) -> Result<Vec<u8>> {
    let mut oseq = Vec::with_capacity(iseq.len());
    for &b in iseq {
        let v = match b {
            1 => b'A',
            2 => b'C',
            3 => b'G',
            4 => b'T',
            5 => b'N',
            b'-' => b'-',
            _ => bail!("invalid integer nucleotide code: {}", b),
        };
        oseq.push(v);
    }
    Ok(oseq)
}

/// Assign 16-bit k-mer count vector from an integer-encoded sequence (`1..=4`).
///
/// Source: `assign_kmer` in `upstream/dada2-1.40.0/src/kmers.cpp:207-243`.
pub fn assign_kmer(seq: &[u8], k: usize) -> Result<Vec<u16>> {
    let len = seq.len();
    if len == 0 || len > SEQLEN {
        bail!("Unexpected sequence length: {}", len);
    }
    if k >= len || !(3..=8).contains(&k) {
        bail!("Invalid kmer-size: {} for len {}", k, len);
    }
    let klen = len - k + 1;
    let n_kmers = 1usize << (2 * k);
    let mut kvec = vec![0u16; n_kmers];

    for i in 0..klen {
        let mut kmer = 0usize;
        for &b in &seq[i..i + k] {
            if !(1..=4).contains(&b) {
                bail!("Unexpected nucleotide: {}", b);
            }
            let nti = (b - 1) as usize;
            kmer = 4 * kmer + nti;
        }
        if kmer >= n_kmers {
            bail!("Kmer index out of range: {}", kmer);
        }
        kvec[kmer] += 1;
    }

    Ok(kvec)
}

/// Assign 8-bit k-mer count vector (clamping counts `>= 255` to `255`) from an
/// integer-encoded sequence (`1..=4`).
///
/// Source: `assign_kmer8` in `upstream/dada2-1.40.0/src/kmers.cpp:158-205`.
pub fn assign_kmer8(seq: &[u8], k: usize) -> Result<Vec<u8>> {
    let kvec = assign_kmer(seq, k)?;
    let mut kvec8 = Vec::with_capacity(kvec.len());
    for count in kvec {
        if count < 255 {
            kvec8.push(count as u8);
        } else {
            kvec8.push(255);
        }
    }
    Ok(kvec8)
}

/// Assign ordered k-mer index vector from an integer-encoded sequence (`1..=4`).
///
/// Source: `assign_kmer_order` in `upstream/dada2-1.40.0/src/kmers.cpp:246-279`.
pub fn assign_kmer_order(seq: &[u8], k: usize) -> Result<Vec<u16>> {
    let len = seq.len();
    if len == 0 || len > SEQLEN {
        bail!("Unexpected sequence length: {}", len);
    }
    if k >= len || !(1..=8).contains(&k) {
        bail!("Invalid kmer-size: {} for len {}", k, len);
    }
    let klen = len - k + 1;
    let n_kmers = 1usize << (2 * k);
    let mut kord = vec![0u16; klen];

    for i in 0..klen {
        let mut kmer = 0usize;
        for &b in &seq[i..i + k] {
            if !(1..=4).contains(&b) {
                bail!("Unexpected nucleotide: {}", b);
            }
            let nti = (b - 1) as usize;
            kmer = 4 * kmer + nti;
        }
        if kmer >= n_kmers {
            bail!("Kmer index out of range: {}", kmer);
        }
        kord[i] = kmer as u16;
    }

    Ok(kord)
}

#[inline]
fn finish_dist(dotsum: u16, len1: usize, len2: usize, k: usize) -> f64 {
    let min_len = len1.min(len2);
    let denom = ((min_len - k) as f64) + 1.0;
    let dot = (dotsum as f64) / denom;
    1.0 - dot
}

/// Scalar 16-bit k-mer distance.
///
/// Source: `kmer_dist` in `upstream/dada2-1.40.0/src/kmers.cpp:13-26`.
pub fn kmer_dist(kv1: &[u16], len1: usize, kv2: &[u16], len2: usize, k: usize) -> f64 {
    let n_kmer = 1usize << (2 * k);
    let mut dotsum: u16 = 0;
    for i in 0..n_kmer {
        dotsum = dotsum.wrapping_add(kv1[i].min(kv2[i]));
    }
    finish_dist(dotsum, len1, len2, k)
}

/// Portable scalar equivalent of `kmer_dist_SSEi` (16-bit SSE2).
///
/// Source: `kmer_dist_SSEi` in `upstream/dada2-1.40.0/src/kmers.cpp:29-49`.
pub fn kmer_dist_ssei(kv1: &[u16], len1: usize, kv2: &[u16], len2: usize, k: usize) -> f64 {
    let n_kmer = 1usize << (2 * k);
    let mut vsum = [0i16; 8];
    for (c1, c2) in kv1[..n_kmer]
        .chunks_exact(8)
        .zip(kv2[..n_kmer].chunks_exact(8))
    {
        for lane in 0..8 {
            let kmin = (c1[lane] as i16).min(c2[lane] as i16);
            vsum[lane] = vsum[lane].wrapping_add(kmin);
        }
    }
    let mut dotsum: u16 = 0;
    for &v in &vsum {
        dotsum = dotsum.wrapping_add(v as u16);
    }
    finish_dist(dotsum, len1, len2, k)
}

/// Portable scalar equivalent of `kmer_dist_SSEi_8` (8-bit SSE2 with saturation check).
/// Returns `-1.0` if any of the 16 accumulator lanes saturates at `255`.
///
/// Source: `kmer_dist_SSEi_8` in `upstream/dada2-1.40.0/src/kmers.cpp:58-93`.
pub fn kmer_dist_ssei_8(kv1: &[u8], len1: usize, kv2: &[u8], len2: usize, k: usize) -> f64 {
    let n_kmer = 1usize << (2 * k);
    let mut vsum = [0u8; 16];
    for (c1, c2) in kv1[..n_kmer]
        .chunks_exact(16)
        .zip(kv2[..n_kmer].chunks_exact(16))
    {
        for lane in 0..16 {
            let kmin = c1[lane].min(c2[lane]);
            vsum[lane] = vsum[lane].saturating_add(kmin);
        }
    }
    let mut dotsum: u16 = 0;
    for &v in &vsum {
        if v == 255 {
            return -1.0;
        }
        dotsum += v as u16;
    }
    finish_dist(dotsum, len1, len2, k)
}

/// Exact `raw_align(..., SSE=2)` k-mer distance: calls `kmer_dist_ssei_8` and falls back to
/// `kmer_dist_ssei` on `-1.0` overflow.
///
/// Source: `upstream/dada2-1.40.0/src/nwalign_endsfree.cpp:22-26`.
pub fn kmer_dist_sse2_with_fallback(
    kv8_1: &[u8],
    kv16_1: &[u16],
    len1: usize,
    kv8_2: &[u8],
    kv16_2: &[u16],
    len2: usize,
    k: usize,
) -> f64 {
    let d = kmer_dist_ssei_8(kv8_1, len1, kv8_2, len2, k);
    if d < 0.0 {
        kmer_dist_ssei(kv16_1, len1, kv16_2, len2, k)
    } else {
        d
    }
}

/// Ordered k-mer distance (scalar). Returns `-1.0` when `len1 != len2`.
///
/// Source: `kord_dist` in `upstream/dada2-1.40.0/src/kmers.cpp:102-116`.
pub fn kord_dist(kord1: &[u16], len1: usize, kord2: &[u16], len2: usize, k: usize) -> f64 {
    if len1 != len2 {
        return -1.0;
    }
    let klen = len1 - k + 1;
    let mut dotsum: u16 = 0;
    for i in 0..klen {
        if kord1[i] == kord2[i] {
            dotsum += 1;
        }
    }
    finish_dist(dotsum, len1, len2, k)
}

/// Portable scalar equivalent of `kord_dist_SSEi`.
/// Note: Intentionally omits the `len1 != len2` check to match `kmers.cpp:121-150`,
/// comparing the prefix of length `min(len1, len2) - k + 1`.
///
/// Source: `kord_dist_SSEi` in `upstream/dada2-1.40.0/src/kmers.cpp:121-150`.
pub fn kord_dist_ssei(kord1: &[u16], len1: usize, kord2: &[u16], len2: usize, k: usize) -> f64 {
    let klen = len1.min(len2) - k + 1;
    let mut dotsum: u16 = 0;
    for i in 0..klen {
        if kord1[i] == kord2[i] {
            dotsum += 1;
        }
    }
    finish_dist(dotsum, len1, len2, k)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_nt2int() {
        assert_eq!(nt2int(b"ACGTN-").unwrap(), vec![1, 2, 3, 4, 5, b'-']);
        assert!(nt2int(b"ACGTX").is_err());
        assert_eq!(nt2int(b"").unwrap(), Vec::<u8>::new());
    }

    #[test]
    fn test_assign_kmer_error_cases() {
        assert!(assign_kmer(&[], 5).is_err());
        assert!(assign_kmer(&[1, 2, 3, 4, 1], 5).is_err()); // k >= len
        assert!(assign_kmer(&[1, 2, 3, 4, 1, 2], 2).is_err()); // k < 3
        assert!(assign_kmer(&[1, 2, 3, 4, 1, 2], 9).is_err()); // k > 8
        assert!(assign_kmer(&[1, 2, 5, 4, 1, 2], 5).is_err()); // N not allowed
        assert!(assign_kmer_order(&[1, 2, 3], 1).is_ok()); // k=1 allowed in kord
    }

    #[test]
    fn test_analytic_kmer_and_kord() {
        // Two identical 6-nt sequences: "AAAAAA"
        let s1 = nt2int(b"AAAAAA").unwrap();
        let s2 = nt2int(b"AAAAAA").unwrap();
        let kv1 = assign_kmer(&s1, 5).unwrap();
        let kv2 = assign_kmer(&s2, 5).unwrap();
        let kv8_1 = assign_kmer8(&s1, 5).unwrap();
        let kv8_2 = assign_kmer8(&s2, 5).unwrap();
        let ko1 = assign_kmer_order(&s1, 5).unwrap();
        let ko2 = assign_kmer_order(&s2, 5).unwrap();

        assert_eq!(kmer_dist(&kv1, 6, &kv2, 6, 5), 0.0);
        assert_eq!(kmer_dist_ssei(&kv1, 6, &kv2, 6, 5), 0.0);
        assert_eq!(kmer_dist_ssei_8(&kv8_1, 6, &kv8_2, 6, 5), 0.0);
        assert_eq!(kord_dist(&ko1, 6, &ko2, 6, 5), 0.0);
        assert_eq!(kord_dist_ssei(&ko1, 6, &ko2, 6, 5), 0.0);

        // "AAAAAA" vs "AAAAAC": 2 5-mers in each: (AAAAA, AAAAA) vs (AAAAA, AAAAC) -> 1 shared / 2 = 0.5
        let s3 = nt2int(b"AAAAAC").unwrap();
        let kv3 = assign_kmer(&s3, 5).unwrap();
        let ko3 = assign_kmer_order(&s3, 5).unwrap();
        assert_eq!(kmer_dist(&kv1, 6, &kv3, 6, 5), 0.5);
        assert_eq!(kord_dist(&ko1, 6, &ko3, 6, 5), 0.5);

        // Unequal lengths: "AAAAAA" (len 6) vs "AAAAAAA" (len 7)
        // kord_dist returns -1.0; kord_dist_ssei compares min(6,7)-5+1 = 2 kmers -> 0.0
        let s4 = nt2int(b"AAAAAAA").unwrap();
        let ko4 = assign_kmer_order(&s4, 5).unwrap();
        assert_eq!(kord_dist(&ko1, 6, &ko4, 7, 5), -1.0);
        assert_eq!(kord_dist_ssei(&ko1, 6, &ko4, 7, 5), 0.0);
    }

    #[test]
    fn test_kmer8_overflow_fallback() {
        // 300 'A's -> 296 'AAAAA' kmers -> clamped to 255 in kmer8 -> lane 0 saturates at 255 -> returns -1.0
        let seq = vec![1u8; 300];
        let kv8 = assign_kmer8(&seq, 5).unwrap();
        let kv16 = assign_kmer(&seq, 5).unwrap();
        assert_eq!(kv8[0], 255);
        assert_eq!(kv16[0], 296);

        let d8 = kmer_dist_ssei_8(&kv8, 300, &kv8, 300, 5);
        assert_eq!(d8, -1.0);

        let d_fallback = kmer_dist_sse2_with_fallback(&kv8, &kv16, 300, &kv8, &kv16, 300, 5);
        assert_eq!(d_fallback, 0.0);
    }
}
