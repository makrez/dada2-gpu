//! Core data containers, ported from `upstream/dada2-1.40.0/src/containers.cpp`
//! and `upstream/dada2-1.40.0/src/Rmain.cpp`.

use anyhow::{bail, Result};

use crate::kmers::{assign_kmer, assign_kmer8, assign_kmer_order, nt2int, KMER_SIZE};

/// Unique sequence container (`Raw` in `dada.h:65-80`, `raw_new` in `containers.cpp:19-43`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Raw {
    /// Integer-encoded sequence (`1=A, 2=C, 3=G, 4=T, 5=N`).
    pub seq: Vec<u8>,
    /// Rounded average quality scores per position (`C round()` half-away-from-zero to `u8`).
    pub qual: Option<Vec<u8>>,
    /// 16-bit 5-mer count vector.
    pub kmer: Vec<u16>,
    /// 8-bit saturated 5-mer count vector (counts >= 255 clamped to 255).
    pub kmer8: Vec<u8>,
    /// Ordered 5-mer index vector of length `length - KMER_SIZE + 1`.
    pub kord: Vec<u16>,
    /// Sequence length (`seq.len()`).
    pub length: usize,
    /// Number of reads for this unique sequence.
    pub reads: u32,
    /// Whether prior evidence exists for this sequence.
    pub prior: bool,
}

impl Raw {
    /// Construct a `Raw` from an ASCII DNA sequence (`A`/`C`/`G`/`T`/`N`),
    /// optional unrounded `f64` quality scores, read count, and prior flag.
    ///
    /// Mirrors `raw_new` (`containers.cpp:19-43`) plus k-mer precomputation
    /// from `dada_uniques` (`Rmain.cpp:108-155`).
    pub fn new(seq_ascii: &[u8], qual: Option<&[f64]>, reads: u32, prior: bool) -> Result<Self> {
        let seq = nt2int(seq_ascii)?;
        Self::from_encoded(seq, qual, reads, prior)
    }

    /// Construct a `Raw` from an already `nt2int`-encoded sequence (`1..=5`).
    pub fn from_encoded(
        seq: Vec<u8>,
        qual: Option<&[f64]>,
        reads: u32,
        prior: bool,
    ) -> Result<Self> {
        let length = seq.len();
        let qual_u8 = match qual {
            Some(q) => {
                if q.len() < length {
                    bail!(
                        "quality vector length {} is shorter than sequence length {}",
                        q.len(),
                        length
                    );
                }
                let mut out = Vec::with_capacity(length);
                for &v in &q[..length] {
                    // C `(uint8_t) round(qual[i])`: f64::round() rounds half-away-from-zero.
                    if !v.is_finite() || !(0.0..=255.0).contains(&v) {
                        bail!("invalid quality value for u8 rounding: {}", v);
                    }
                    out.push(v.round() as u8);
                }
                Some(out)
            }
            None => None,
        };

        let kmer = assign_kmer(&seq, KMER_SIZE)?;
        let kmer8 = assign_kmer8(&seq, KMER_SIZE)?;
        let kord = assign_kmer_order(&seq, KMER_SIZE)?;

        Ok(Self {
            seq,
            qual: qual_u8,
            kmer,
            kmer8,
            kord,
            length,
            reads,
            prior,
        })
    }
}

/// Summary of the comparison between a cluster `Bi` and a `Raw`
/// (`Comparison` in `dada.h:42-47`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Comparison {
    /// Cluster index (`Bi::i`).
    pub i: usize,
    /// Raw index (`DadaRaw::index` in `B::raws`).
    pub index: usize,
    /// Transition probability `lambda`.
    pub lambda: f64,
    /// Hamming distance (`sub->nsubs`, or `u32::MAX` when no alignment was performed).
    pub hamming: u32,
}

/// Per-unique sequence state during clustering (`Raw` clustering fields in `dada.h:65-80`).
#[derive(Debug, Clone)]
pub struct DadaRaw {
    pub raw: Raw,
    /// Index of this raw in `B::raws`.
    pub index: usize,
    /// Abundance p-value relative to its current `Bi`.
    pub p: f64,
    /// Best `lambda * center->reads` seen so far (initialized to `-999.0`).
    pub e_minmax: f64,
    /// Comparison between this raw and its current `Bi` center.
    pub comp: Comparison,
    /// Greedy lock flag.
    pub lock: bool,
    /// Whether this raw is corrected to its cluster center (`OMEGA_C` check).
    pub correct: bool,
}

impl DadaRaw {
    pub fn new(raw: Raw, index: usize) -> Self {
        Self {
            raw,
            index,
            p: 0.0,
            e_minmax: -999.0,
            comp: Comparison::default(),
            lock: false,
            correct: true,
        }
    }
}

/// One cluster/partition (`Bi` in `dada.h:85-105`).
#[derive(Debug, Clone)]
pub struct Bi {
    /// Representative sequence (`1..=5` encoded, equal to `center.raw.seq`).
    pub seq: Vec<u8>,
    /// Index of the center raw in `B::raws`.
    pub center: Option<usize>,
    /// Total reads in this cluster.
    pub reads: u64,
    /// Cluster index in `B::bi`.
    pub i: usize,
    /// Indices of member raws in `B::raws`.
    pub raw_indices: Vec<usize>,
    /// Recalculate abundance p-values when contents change.
    pub update_e: bool,
    /// Check greedy locks on next `b_p_update`.
    pub check_locks: bool,
    /// Self-production genotype error probability.
    pub self_lambda: f64,
    /// Birth type (`"I"`, `"A"`, or `"P"`).
    pub birth_type: [u8; 2],
    /// Cluster index from which this cluster was born.
    pub birth_from: usize,
    /// Bonferroni-corrected (or prior) p-value at birth.
    pub birth_pval: f64,
    /// Fold over-abundance at birth.
    pub birth_fold: f64,
    /// Expected number of reads at birth.
    pub birth_e: f64,
    /// Comparison object at birth.
    pub birth_comp: Comparison,
    /// Comparisons with raws that could potentially join this `Bi`.
    pub comp: Vec<Comparison>,
}

impl Bi {
    /// `bi_new` (`containers.cpp:53-69`).
    pub fn new(totraw: usize) -> Self {
        let _ = totraw;
        Self {
            seq: Vec::new(),
            center: None,
            reads: 0,
            i: 0,
            raw_indices: Vec::new(),
            update_e: true,
            check_locks: true,
            self_lambda: 0.0,
            birth_type: [0, 0],
            birth_from: 0,
            birth_pval: 0.0,
            birth_fold: 0.0,
            birth_e: 0.0,
            birth_comp: Comparison::default(),
            comp: Vec::new(),
        }
    }

    pub fn nraw(&self) -> usize {
        self.raw_indices.len()
    }

    /// `bi_add_raw` (`containers.cpp:150-162`). Returns index within `self.raw_indices`.
    pub fn add_raw(&mut self, raw_index: usize, raws: &[DadaRaw]) -> usize {
        let idx = self.raw_indices.len();
        self.raw_indices.push(raw_index);
        self.reads += raws[raw_index].raw.reads as u64;
        self.update_e = true;
        idx
    }

    /// `bi_pop_raw` (`containers.cpp:183-197`) with swap-pop semantics.
    pub fn pop_raw(&mut self, r: usize, raws: &[DadaRaw]) -> Result<usize> {
        if r >= self.raw_indices.len() {
            bail!("Container Error (Bi): Tried to pop out-of-range raw.");
        }
        let pop_idx = self.raw_indices.swap_remove(r);
        self.reads -= raws[pop_idx].raw.reads as u64;
        self.update_e = true;
        Ok(pop_idx)
    }

    /// `bi_census` (`cluster.cpp:355-366`).
    pub fn census(&mut self, raws: &[DadaRaw]) {
        let mut reads = 0u64;
        for &idx in &self.raw_indices {
            reads += raws[idx].raw.reads as u64;
        }
        if reads != self.reads {
            self.update_e = true;
        }
        self.reads = reads;
    }

    /// `bi_assign_center` (`cluster.cpp:371-386`): unlocks all member raws and picks most abundant.
    pub fn assign_center(&mut self, raws: &mut [DadaRaw]) {
        self.center = None;
        let mut max_reads = 0u32;
        for &idx in &self.raw_indices {
            raws[idx].lock = false; // Unlock everything as center is changing
            if raws[idx].raw.reads > max_reads {
                self.center = Some(idx);
                max_reads = raws[idx].raw.reads;
            }
        }
        if let Some(c_idx) = self.center {
            self.seq = raws[c_idx].raw.seq.clone();
        }
        self.check_locks = true;
    }
}

/// Full clustering container (`B` in `dada.h:108-123`).
#[derive(Debug, Clone)]
pub struct B {
    pub reads: u64,
    pub nalign: usize,
    pub nshroud: usize,
    pub omega_a: f64,
    pub omega_p: f64,
    pub use_quals: bool,
    pub raws: Vec<DadaRaw>,
    pub bi: Vec<Bi>,
}

impl B {
    /// `b_new` (`containers.cpp:78-107`).
    pub fn new(raws: Vec<Raw>, omega_a: f64, omega_p: f64, use_quals: bool) -> Self {
        let mut dada_raws = Vec::with_capacity(raws.len());
        let mut total_reads = 0u64;
        for (index, raw) in raws.into_iter().enumerate() {
            total_reads += raw.reads as u64;
            dada_raws.push(DadaRaw::new(raw, index));
        }
        let mut b = Self {
            reads: total_reads,
            nalign: 0,
            nshroud: 0,
            omega_a,
            omega_p,
            use_quals,
            raws: dada_raws,
            bi: Vec::new(),
        };
        b.init();
        b
    }

    /// `b_init` (`containers.cpp:111-137`).
    pub fn init(&mut self) {
        self.bi.clear();
        let nraw = self.raws.len();
        let mut bi0 = Bi::new(nraw);
        bi0.birth_type = [b'I', 0];
        bi0.birth_from = 0;
        bi0.birth_pval = 0.0;
        bi0.birth_fold = 1.0;
        bi0.birth_e = self.reads as f64;
        self.nalign = 0;
        self.nshroud = 0;

        for index in 0..nraw {
            bi0.add_raw(index, &self.raws);
        }
        bi0.census(&self.raws);
        bi0.assign_center(&mut self.raws);
        self.add_bi(bi0);
    }

    /// `b_add_bi` (`containers.cpp:166-177`). Returns index of added `Bi`.
    pub fn add_bi(&mut self, mut bi: Bi) -> usize {
        let idx = self.bi.len();
        bi.i = idx;
        self.bi.push(bi);
        idx
    }

    pub fn nclust(&self) -> usize {
        self.bi.len()
    }

    pub fn nraw(&self) -> usize {
        self.raws.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_new_rounds_half_away_from_zero() {
        let seq = b"ACGTACGT";
        let quals = [0.4, 0.5, 1.5, 2.5, 3.5, 30.49, 30.5, 40.0];
        let raw = Raw::new(seq, Some(&quals), 42, true).unwrap();
        assert_eq!(raw.seq, vec![1, 2, 3, 4, 1, 2, 3, 4]);
        assert_eq!(raw.qual.unwrap(), vec![0, 1, 2, 3, 4, 30, 31, 40]);
        assert_eq!(raw.length, 8);
        assert_eq!(raw.reads, 42);
        assert!(raw.prior);
        assert_eq!(raw.kmer.len(), 1024);
        assert_eq!(raw.kmer8.len(), 1024);
        assert_eq!(raw.kord.len(), 8 - KMER_SIZE + 1);
    }

    #[test]
    fn raw_new_no_quals() {
        let raw = Raw::new(b"ACGTAC", None, 1, false).unwrap();
        assert!(raw.qual.is_none());
        assert_eq!(raw.length, 6);
        assert_eq!(raw.kord.len(), 2);
    }
}
