//! Structure-of-Arrays (`SeqStore`) and backend abstraction (`CompareBackend`, `CpuBackend`)
//! for GPU-ready pairwise comparison and substitution extraction.

use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{bail, Result};

use crate::align::{align_slices_with_path, AlignPath};
use crate::cluster::CompareParams;
use crate::containers::{DadaRaw, Raw};
use crate::kmers::KMER_SIZE;
use crate::lambda::{compute_lambda_and_hamming_from_alignment, compute_lambda_from_sub_slices};
use crate::subs::{sub_from_alignment_with_quals, Sub};

/// Fixed number of 5-mer counts per sequence (`4^KMER_SIZE = 1024`).
pub const KMER_VEC_LEN: usize = 1 << (2 * KMER_SIZE);

static NEXT_STORE_ID: AtomicU64 = AtomicU64::new(1);

#[inline]
fn next_store_id() -> u64 {
    NEXT_STORE_ID.fetch_add(1, Ordering::Relaxed)
}

/// Flat Structure-of-Arrays container holding all unique sequences for a sample.
///
/// Built once per sample from `&[Raw]` or `&[DadaRaw]` so host/GPU kernels can
/// index contiguous buffers without per-sequence heap indirection.
#[derive(Debug)]
pub struct SeqStore {
    id: u64,
    pub nraw: usize,
    /// Concatenated integer-encoded sequences (`1..=5`).
    pub seqs: Vec<u8>,
    /// Start offset in `seqs` (and `quals` if `has_quals`) for each unique.
    pub seq_offsets: Vec<usize>,
    /// Sequence length for each unique.
    pub seq_lens: Vec<usize>,
    /// Concatenated rounded quality scores (`u8`), same offsets/lengths as `seqs` when `has_quals`.
    pub quals: Vec<u8>,
    /// Whether all uniques have quality scores.
    pub has_quals: bool,
    /// Flat 16-bit 5-mer counts (`nraw * 1024`).
    pub kmer: Vec<u16>,
    /// Flat 8-bit saturated 5-mer counts (`nraw * 1024`).
    pub kmer8: Vec<u8>,
    /// Concatenated ordered 5-mer indices.
    pub kord: Vec<u16>,
    /// Start offset in `kord` for each unique.
    pub kord_offsets: Vec<usize>,
    /// Length in `kord` for each unique.
    pub kord_lens: Vec<usize>,
    /// Read abundance for each unique.
    pub reads: Vec<u32>,
    /// Prior flag for each unique.
    pub prior: Vec<bool>,
}

impl Default for SeqStore {
    fn default() -> Self {
        Self {
            id: next_store_id(),
            nraw: 0,
            seqs: Vec::new(),
            seq_offsets: Vec::new(),
            seq_lens: Vec::new(),
            quals: Vec::new(),
            has_quals: false,
            kmer: Vec::new(),
            kmer8: Vec::new(),
            kord: Vec::new(),
            kord_offsets: Vec::new(),
            kord_lens: Vec::new(),
            reads: Vec::new(),
            prior: Vec::new(),
        }
    }
}

impl Clone for SeqStore {
    fn clone(&self) -> Self {
        Self {
            id: next_store_id(),
            nraw: self.nraw,
            seqs: self.seqs.clone(),
            seq_offsets: self.seq_offsets.clone(),
            seq_lens: self.seq_lens.clone(),
            quals: self.quals.clone(),
            has_quals: self.has_quals,
            kmer: self.kmer.clone(),
            kmer8: self.kmer8.clone(),
            kord: self.kord.clone(),
            kord_offsets: self.kord_offsets.clone(),
            kord_lens: self.kord_lens.clone(),
            reads: self.reads.clone(),
            prior: self.prior.clone(),
        }
    }
}

impl SeqStore {
    /// Build a `SeqStore` from a slice of [`Raw`]s.
    pub fn from_raws(raws: &[Raw]) -> Self {
        let nraw = raws.len();
        if nraw == 0 {
            return Self::default();
        }
        let has_quals = raws.iter().all(|r| r.qual.is_some());
        let total_seq_len: usize = raws.iter().map(|r| r.length).sum();
        let total_kord_len: usize = raws.iter().map(|r| r.kord.len()).sum();

        let mut seqs = Vec::with_capacity(total_seq_len);
        let mut seq_offsets = Vec::with_capacity(nraw);
        let mut seq_lens = Vec::with_capacity(nraw);
        let mut quals = if has_quals {
            Vec::with_capacity(total_seq_len)
        } else {
            Vec::new()
        };
        let mut kmer = Vec::with_capacity(nraw * KMER_VEC_LEN);
        let mut kmer8 = Vec::with_capacity(nraw * KMER_VEC_LEN);
        let mut kord = Vec::with_capacity(total_kord_len);
        let mut kord_offsets = Vec::with_capacity(nraw);
        let mut kord_lens = Vec::with_capacity(nraw);
        let mut reads = Vec::with_capacity(nraw);
        let mut prior = Vec::with_capacity(nraw);

        for r in raws {
            seq_offsets.push(seqs.len());
            seq_lens.push(r.length);
            seqs.extend_from_slice(&r.seq);
            if has_quals {
                if let Some(q) = &r.qual {
                    quals.extend_from_slice(q);
                }
            }
            debug_assert_eq!(r.kmer.len(), KMER_VEC_LEN);
            debug_assert_eq!(r.kmer8.len(), KMER_VEC_LEN);
            kmer.extend_from_slice(&r.kmer);
            kmer8.extend_from_slice(&r.kmer8);

            kord_offsets.push(kord.len());
            kord_lens.push(r.kord.len());
            kord.extend_from_slice(&r.kord);

            reads.push(r.reads);
            prior.push(r.prior);
        }

        Self {
            id: next_store_id(),
            nraw,
            seqs,
            seq_offsets,
            seq_lens,
            quals,
            has_quals,
            kmer,
            kmer8,
            kord,
            kord_offsets,
            kord_lens,
            reads,
            prior,
        }
    }

    /// Build a `SeqStore` from a slice of [`DadaRaw`]s.
    pub fn from_dada_raws(raws: &[DadaRaw]) -> Self {
        let raw_refs: Vec<Raw> = raws.iter().map(|dr| dr.raw.clone()).collect();
        Self::from_raws(&raw_refs)
    }

    #[inline]
    pub fn id(&self) -> u64 {
        self.id
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.nraw
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nraw == 0
    }

    #[inline]
    pub fn seq(&self, idx: usize) -> &[u8] {
        let start = self.seq_offsets[idx];
        let len = self.seq_lens[idx];
        &self.seqs[start..start + len]
    }

    #[inline]
    pub fn qual(&self, idx: usize) -> Option<&[u8]> {
        if !self.has_quals {
            return None;
        }
        let start = self.seq_offsets[idx];
        let len = self.seq_lens[idx];
        Some(&self.quals[start..start + len])
    }

    #[inline]
    pub fn kmer(&self, idx: usize) -> &[u16] {
        let start = idx * KMER_VEC_LEN;
        &self.kmer[start..start + KMER_VEC_LEN]
    }

    #[inline]
    pub fn kmer8(&self, idx: usize) -> &[u8] {
        let start = idx * KMER_VEC_LEN;
        &self.kmer8[start..start + KMER_VEC_LEN]
    }

    #[inline]
    pub fn kord(&self, idx: usize) -> &[u16] {
        let start = self.kord_offsets[idx];
        let len = self.kord_lens[idx];
        &self.kord[start..start + len]
    }
}

/// Borrowed view of a row-major `16 x ncol` error matrix.
#[derive(Debug, Clone, Copy)]
pub struct ErrMatrix<'a> {
    pub data: &'a [f64],
    pub ncol: usize,
    content_hash: u64,
}

impl<'a> ErrMatrix<'a> {
    pub fn new(data: &'a [f64], ncol: usize) -> Self {
        // FNV-1a 64-bit hash over dimensions and bit-exact f64 contents
        let mut h: u64 = 0xcbf29ce484222325;
        let prime: u64 = 0x100000001b3;
        h ^= ncol as u64;
        h = h.wrapping_mul(prime);
        h ^= data.len() as u64;
        h = h.wrapping_mul(prime);
        for &v in data {
            h ^= v.to_bits();
            h = h.wrapping_mul(prime);
        }
        Self {
            data,
            ncol,
            content_hash: h,
        }
    }

    #[inline]
    pub fn content_hash(&self) -> u64 {
        self.content_hash
    }
}

/// Per-pair result returned by [`CompareBackend::compare_batch`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PairResult {
    pub lambda: f64,
    /// Substitution count (`sub.nsubs`), or `None` when alignment was rejected (null `Sub`).
    pub hamming: Option<u32>,
    pub path: AlignPath,
}

/// Compact flat-buffer representation of a batch of `Option<Sub>` results.
///
/// Designed so a future GPU backend can return flat device-to-host buffers + offsets
/// without per-pair heap allocations.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SubBatch {
    pub is_some: Vec<bool>,
    pub nsubs: Vec<u32>,
    pub len0: Vec<u32>,
    pub map_offsets: Vec<usize>,
    pub map_data: Vec<u16>,
    pub sub_offsets: Vec<usize>,
    pub pos: Vec<u16>,
    pub nt0: Vec<u8>,
    pub nt1: Vec<u8>,
    pub has_quals: bool,
    pub q0: Vec<u8>,
    pub q1: Vec<u8>,
}

impl SubBatch {
    pub fn len(&self) -> usize {
        self.is_some.len()
    }

    pub fn is_empty(&self) -> bool {
        self.is_some.is_empty()
    }

    /// Pack a `Vec<Option<Sub>>` into compact flat buffers.
    pub fn from_subs(subs: Vec<Option<Sub>>, has_quals: bool) -> Self {
        let n = subs.len();
        let total_map: usize = subs.iter().flatten().map(|s| s.len0).sum();
        let total_subs: usize = subs.iter().flatten().map(|s| s.nsubs).sum();

        let mut is_some = Vec::with_capacity(n);
        let mut nsubs = Vec::with_capacity(n);
        let mut len0 = Vec::with_capacity(n);
        let mut map_offsets = Vec::with_capacity(n);
        let mut map_data = Vec::with_capacity(total_map);
        let mut sub_offsets = Vec::with_capacity(n);
        let mut pos = Vec::with_capacity(total_subs);
        let mut nt0 = Vec::with_capacity(total_subs);
        let mut nt1 = Vec::with_capacity(total_subs);
        let mut q0 = if has_quals {
            Vec::with_capacity(total_subs)
        } else {
            Vec::new()
        };
        let mut q1 = if has_quals {
            Vec::with_capacity(total_subs)
        } else {
            Vec::new()
        };

        for opt in subs {
            map_offsets.push(map_data.len());
            sub_offsets.push(pos.len());
            match opt {
                Some(s) => {
                    is_some.push(true);
                    nsubs.push(s.nsubs as u32);
                    len0.push(s.len0 as u32);
                    map_data.extend_from_slice(&s.map);
                    pos.extend_from_slice(&s.pos);
                    nt0.extend_from_slice(&s.nt0);
                    nt1.extend_from_slice(&s.nt1);
                    if has_quals {
                        if let (Some(sq0), Some(sq1)) = (&s.q0, &s.q1) {
                            q0.extend_from_slice(sq0);
                            q1.extend_from_slice(sq1);
                        }
                    }
                }
                None => {
                    is_some.push(false);
                    nsubs.push(0);
                    len0.push(0);
                }
            }
        }

        Self {
            is_some,
            nsubs,
            len0,
            map_offsets,
            map_data,
            sub_offsets,
            pos,
            nt0,
            nt1,
            has_quals,
            q0,
            q1,
        }
    }

    /// Reconstruct `Vec<Option<Sub>>` from the compact buffers.
    pub fn to_subs(&self) -> Vec<Option<Sub>> {
        let mut out = Vec::with_capacity(self.len());
        for i in 0..self.len() {
            if !self.is_some[i] {
                out.push(None);
                continue;
            }
            let len0 = self.len0[i] as usize;
            let nsubs = self.nsubs[i] as usize;
            let m_start = self.map_offsets[i];
            let s_start = self.sub_offsets[i];

            let (q0, q1) = if self.has_quals {
                (
                    Some(self.q0[s_start..s_start + nsubs].to_vec()),
                    Some(self.q1[s_start..s_start + nsubs].to_vec()),
                )
            } else {
                (None, None)
            };

            out.push(Some(Sub {
                nsubs,
                len0,
                map: self.map_data[m_start..m_start + len0].to_vec(),
                pos: self.pos[s_start..s_start + nsubs].to_vec(),
                nt0: self.nt0[s_start..s_start + nsubs].to_vec(),
                nt1: self.nt1[s_start..s_start + nsubs].to_vec(),
                q0,
                q1,
            }));
        }
        out
    }
}

/// Execution backend for batched pairwise comparison (`b_compare`) and final `Sub` extraction.
pub trait CompareBackend {
    fn compare_batch(
        &self,
        store: &SeqStore,
        center: usize,
        targets: &[usize],
        params: &CompareParams,
        err: &ErrMatrix<'_>,
        use_quals: bool,
    ) -> Result<Vec<PairResult>>;

    fn subs_batch(
        &self,
        store: &SeqStore,
        pairs: &[(usize, usize)],
        params: &CompareParams,
    ) -> Result<SubBatch>;
}

/// CPU comparison mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CpuPathMode {
    /// Fused path: computes `lambda` and `hamming` directly from alignment without allocating `Sub`.
    #[default]
    Fused,
    /// Legacy path: allocates `Sub` via `al2subs` and calls `compute_lambda_from_sub_slices`.
    Legacy,
}

/// CPU implementation of [`CompareBackend`] supporting serial and `std::thread::scope` execution.
#[derive(Debug, Clone, Copy)]
pub struct CpuBackend {
    pub num_threads: usize,
    pub mode: CpuPathMode,
}

impl Default for CpuBackend {
    fn default() -> Self {
        Self {
            num_threads: 1,
            mode: CpuPathMode::Fused,
        }
    }
}

impl CpuBackend {
    pub fn new(num_threads: usize) -> Self {
        Self {
            num_threads: num_threads.max(1),
            mode: CpuPathMode::Fused,
        }
    }

    pub fn with_mode(num_threads: usize, mode: CpuPathMode) -> Self {
        Self {
            num_threads: num_threads.max(1),
            mode,
        }
    }

    fn compare_one(
        &self,
        store: &SeqStore,
        center: usize,
        target: usize,
        params: &CompareParams,
        err: &ErrMatrix<'_>,
        use_quals: bool,
    ) -> Result<PairResult> {
        let (al, path) = align_slices_with_path(
            store.seq(center),
            store.kmer(center),
            store.kmer8(center),
            store.kord(center),
            store.seq(target),
            store.kmer(target),
            store.kmer8(target),
            store.kord(target),
            params.match_score,
            params.mismatch,
            params.gap_pen,
            params.homo_gap_pen,
            params.use_kmers,
            params.kdist_cutoff,
            params.band_size,
            params.vectorized_alignment,
            params.sse,
            params.gapless,
        )?;

        match self.mode {
            CpuPathMode::Fused => {
                #[cfg(feature = "profiling")]
                let t_lam = std::time::Instant::now();
                let (lambda, hamming) = compute_lambda_and_hamming_from_alignment(
                    al.as_ref(),
                    store.seq(target),
                    store.qual(target),
                    err.ncol,
                    err.data,
                    use_quals,
                )?;
                #[cfg(feature = "profiling")]
                {
                    let dt = t_lam.elapsed().as_nanos();
                    crate::profile::with_profile(|p| {
                        p.lambda_ns += dt;
                    });
                }
                Ok(PairResult {
                    lambda,
                    hamming,
                    path,
                })
            }
            CpuPathMode::Legacy => {
                let sub = sub_from_alignment_with_quals(
                    al.as_ref(),
                    store.qual(center),
                    store.qual(target),
                );
                #[cfg(feature = "profiling")]
                let t_lam = std::time::Instant::now();
                let lambda = compute_lambda_from_sub_slices(
                    store.seq(target),
                    store.qual(target),
                    sub.as_ref(),
                    err.ncol,
                    err.data,
                    use_quals,
                )?;
                #[cfg(feature = "profiling")]
                {
                    let dt = t_lam.elapsed().as_nanos();
                    crate::profile::with_profile(|p| {
                        p.lambda_ns += dt;
                    });
                }
                Ok(PairResult {
                    lambda,
                    hamming: sub.as_ref().map(|s| s.nsubs as u32),
                    path,
                })
            }
        }
    }

    fn sub_one(
        store: &SeqStore,
        ref_idx: usize,
        query_idx: usize,
        params: &CompareParams,
    ) -> Result<Option<Sub>> {
        let (al, _path) = align_slices_with_path(
            store.seq(ref_idx),
            store.kmer(ref_idx),
            store.kmer8(ref_idx),
            store.kord(ref_idx),
            store.seq(query_idx),
            store.kmer(query_idx),
            store.kmer8(query_idx),
            store.kord(query_idx),
            params.match_score,
            params.mismatch,
            params.gap_pen,
            params.homo_gap_pen,
            params.use_kmers,
            params.kdist_cutoff,
            params.band_size,
            params.vectorized_alignment,
            params.sse,
            params.gapless,
        )?;
        Ok(sub_from_alignment_with_quals(
            al.as_ref(),
            store.qual(ref_idx),
            store.qual(query_idx),
        ))
    }
}

impl CompareBackend for CpuBackend {
    fn compare_batch(
        &self,
        store: &SeqStore,
        center: usize,
        targets: &[usize],
        params: &CompareParams,
        err: &ErrMatrix<'_>,
        use_quals: bool,
    ) -> Result<Vec<PairResult>> {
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
        let threads = self.num_threads.max(1).min(targets.len());
        if threads == 1 {
            let mut out = Vec::with_capacity(targets.len());
            for &target in targets {
                out.push(self.compare_one(store, center, target, params, err, use_quals)?);
            }
            return Ok(out);
        }

        let mut out = vec![
            PairResult {
                lambda: 0.0,
                hamming: None,
                path: AlignPath::KmerFiltered,
            };
            targets.len()
        ];
        let chunk_size = targets.len().div_ceil(threads);
        std::thread::scope(|scope| -> Result<()> {
            let mut handles = Vec::with_capacity(threads);
            for (t_chunk, out_chunk) in targets.chunks(chunk_size).zip(out.chunks_mut(chunk_size)) {
                handles.push(scope.spawn(move || -> Result<()> {
                    for (&target, slot) in t_chunk.iter().zip(out_chunk.iter_mut()) {
                        *slot = self.compare_one(store, center, target, params, err, use_quals)?;
                    }
                    Ok(())
                }));
            }
            for h in handles {
                h.join()
                    .map_err(|_| anyhow::anyhow!("worker thread panicked in CpuBackend::compare_batch"))??;
            }
            Ok(())
        })?;

        Ok(out)
    }

    fn subs_batch(
        &self,
        store: &SeqStore,
        pairs: &[(usize, usize)],
        params: &CompareParams,
    ) -> Result<SubBatch> {
        if pairs.is_empty() {
            return Ok(SubBatch {
                has_quals: store.has_quals,
                ..Default::default()
            });
        }

        let threads = self.num_threads.max(1).min(pairs.len());
        let subs = if threads == 1 {
            let mut out = Vec::with_capacity(pairs.len());
            for &(ref_idx, query_idx) in pairs {
                out.push(Self::sub_one(store, ref_idx, query_idx, params)?);
            }
            out
        } else {
            let mut out: Vec<Option<Sub>> = vec![None; pairs.len()];
            let chunk_size = pairs.len().div_ceil(threads);
            std::thread::scope(|scope| -> Result<()> {
                let mut handles = Vec::with_capacity(threads);
                for (p_chunk, out_chunk) in pairs.chunks(chunk_size).zip(out.chunks_mut(chunk_size)) {
                    handles.push(scope.spawn(move || -> Result<()> {
                        for (&(ref_idx, query_idx), slot) in p_chunk.iter().zip(out_chunk.iter_mut())
                        {
                            *slot = Self::sub_one(store, ref_idx, query_idx, params)?;
                        }
                        Ok(())
                    }));
                }
                for h in handles {
                    h.join()
                        .map_err(|_| anyhow::anyhow!("worker thread panicked in CpuBackend::subs_batch"))??;
                }
                Ok(())
            })?;
            out
        };

        Ok(SubBatch::from_subs(subs, store.has_quals))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_test_err() -> Vec<f64> {
        let mut err = vec![0.001_f64; 16 * 41];
        for b in 0..4 {
            for q in 0..41 {
                err[(b * 4 + b) * 41 + q] = 0.997;
            }
        }
        err
    }

    fn default_params() -> CompareParams {
        CompareParams {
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
        }
    }

    #[test]
    fn seq_store_empty_and_populated() {
        let empty = SeqStore::from_raws(&[]);
        assert!(empty.is_empty());
        assert_eq!(empty.len(), 0);

        let r0 = Raw::new(b"ACGTACGTACGT", Some(&[30.0; 12]), 100, false).unwrap();
        let r1 = Raw::new(b"AGGTACGTACGT", Some(&[25.0; 12]), 10, true).unwrap();
        let store = SeqStore::from_raws(&[r0.clone(), r1.clone()]);
        assert_eq!(store.len(), 2);
        assert!(store.has_quals);
        assert_eq!(store.seq(0), r0.seq.as_slice());
        assert_eq!(store.seq(1), r1.seq.as_slice());
        assert_eq!(store.qual(0), r0.qual.as_deref());
        assert_eq!(store.qual(1), r1.qual.as_deref());
        assert_eq!(store.kmer(0), r0.kmer.as_slice());
        assert_eq!(store.kmer8(1), r1.kmer8.as_slice());
        assert_eq!(store.kord(0), r0.kord.as_slice());
        assert_eq!(store.reads, vec![100, 10]);
        assert_eq!(store.prior, vec![false, true]);

        let cloned = store.clone();
        assert_ne!(empty.id(), store.id());
        assert_ne!(store.id(), cloned.id());
    }

    #[test]
    fn err_matrix_content_hash_distinguishes_contents() {
        let mut a = make_test_err();
        let b = a.clone();
        let ea = ErrMatrix::new(&a, 41);
        let eb = ErrMatrix::new(&b, 41);
        assert_eq!(ea.content_hash(), eb.content_hash());
        a[0] += 1e-9;
        let ea2 = ErrMatrix::new(&a, 41);
        assert_ne!(ea2.content_hash(), eb.content_hash());
    }

    #[test]
    fn cpu_backend_fused_vs_legacy_and_subs_batch_roundtrip() {
        let r0 = Raw::new(b"ACGTACGTACGT", Some(&[35.0; 12]), 1000, false).unwrap();
        let r1 = Raw::new(b"AGGTACGTACGA", Some(&[30.0; 12]), 50, false).unwrap();
        let r2 = Raw::new(b"TTTTTTTTTTTT", Some(&[20.0; 12]), 10, false).unwrap();
        let store = SeqStore::from_raws(&[r0, r1, r2]);
        let err_data = make_test_err();
        let err = ErrMatrix::new(&err_data, 41);
        let params = default_params();

        let fused = CpuBackend::with_mode(1, CpuPathMode::Fused);
        let legacy = CpuBackend::with_mode(1, CpuPathMode::Legacy);
        let fused_par = CpuBackend::with_mode(2, CpuPathMode::Fused);

        let res_fused = fused
            .compare_batch(&store, 0, &[0, 1, 2], &params, &err, true)
            .unwrap();
        let res_legacy = legacy
            .compare_batch(&store, 0, &[0, 1, 2], &params, &err, true)
            .unwrap();
        let res_par = fused_par
            .compare_batch(&store, 0, &[0, 1, 2], &params, &err, true)
            .unwrap();

        assert_eq!(res_fused.len(), 3);
        assert_eq!(res_fused[2].path, AlignPath::KmerFiltered);
        assert_eq!(res_fused[2].hamming, None);
        assert_eq!(res_fused[2].lambda, 0.0);

        for k in 0..3 {
            assert_eq!(res_fused[k].lambda.to_bits(), res_legacy[k].lambda.to_bits());
            assert_eq!(res_fused[k].hamming, res_legacy[k].hamming);
            assert_eq!(res_fused[k].path, res_legacy[k].path);
            assert_eq!(res_fused[k].lambda.to_bits(), res_par[k].lambda.to_bits());
            assert_eq!(res_fused[k].hamming, res_par[k].hamming);
        }

        let batch = fused.subs_batch(&store, &[(0, 0), (0, 1), (0, 2)], &params).unwrap();
        let subs = batch.to_subs();
        assert_eq!(subs.len(), 3);
        assert!(subs[0].is_some());
        assert!(subs[1].is_some());
        assert!(subs[2].is_none());
        assert_eq!(subs[1].as_ref().unwrap().nsubs, 2);
    }

    #[test]
    fn cpu_backend_empty_targets_and_pairs() {
        let store = SeqStore::from_raws(&[]);
        let err_data = make_test_err();
        let err = ErrMatrix::new(&err_data, 41);
        let params = default_params();
        let backend = CpuBackend::new(4);

        assert!(backend
            .compare_batch(&store, 0, &[], &params, &err, true)
            .unwrap()
            .is_empty());
        assert!(backend
            .subs_batch(&store, &[], &params)
            .unwrap()
            .is_empty());
    }
}
