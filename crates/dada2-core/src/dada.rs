//! End-to-end `dada()` pipeline: options parsing, `run_dada` / `dada_uniques`,
//! R-side pre/post-processing, and TSV I/O.
//!
//! Ported from `upstream/dada2-1.40.0/src/Rmain.cpp` and `upstream/dada2-1.40.0/R/dada.R`.

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use anyhow::{bail, Context, Result};

use crate::align::{count_dp_cells, AlignPath};
use crate::cluster::{
    b_bud, b_compare_with_backend_and_stats, b_shuffle2, CompareParams,
};
use crate::containers::{Raw, B};
use crate::derep::DerepResult;
use crate::error::{
    b_make_birth_subs_df, b_make_cluster_quality_matrix, b_make_clustering_df,
    b_make_transition_by_quality_matrix, BirthSubRow, ClusteringRow,
};
use crate::gpu_emu::select_align_path;
use crate::kmers::KMER_SIZE;
use crate::lambda::{pad_err_matrix, ERR_NROW};
use crate::pval::{b_p_update, calc_pa};
use crate::soa::{CompareBackend, CpuBackend, ErrMatrix, SeqStore};
use crate::subs::Sub;

/// Maximum number of shuffle iterations per budding round (`MAX_SHUFFLE` in `dada.h:30`).
pub const MAX_SHUFFLE: usize = 10;

/// Maximum sequence length supported (`SEQLEN` in `dada.h:24`).
pub const SEQLEN: usize = 9999;

/// Transition row labels in `err` / `trans` matrices (`R/dada.R:364`).
pub const TRANSITION_NAMES: [&str; 16] = [
    "A2A", "A2C", "A2G", "A2T", "C2A", "C2C", "C2G", "C2T", "G2A", "G2C", "G2G", "G2T", "T2A",
    "T2C", "T2G", "T2T",
];

/// DADA2 options (`setDadaOpt` / `opts` in `R/dada.R`).
#[derive(Debug, Clone, PartialEq)]
pub struct DadaOpts {
    pub band_size: i32,
    pub detect_singletons: bool,
    pub gap_penalty: i32,
    pub gapless: bool,
    pub greedy: bool,
    pub homopolymer_gap_penalty: Option<i32>,
    pub kdist_cutoff: f64,
    pub match_score: i32,
    pub max_clust: i32,
    pub max_consist: i32,
    pub min_abundance: u32,
    pub min_fold: f64,
    pub min_hamming: u32,
    pub mismatch: i32,
    pub omega_a: f64,
    pub omega_c: f64,
    pub omega_p: f64,
    pub pseudo_abundance: f64,
    pub pseudo_prevalence: u32,
    pub sse: i32,
    pub use_kmers: bool,
    pub use_quals: bool,
    pub vectorized_alignment: bool,
}

impl Default for DadaOpts {
    fn default() -> Self {
        Self {
            band_size: 16,
            detect_singletons: false,
            gap_penalty: -8,
            gapless: true,
            greedy: true,
            homopolymer_gap_penalty: None,
            kdist_cutoff: 0.42,
            match_score: 5,
            max_clust: 0,
            max_consist: 10,
            min_abundance: 1,
            min_fold: 1.0,
            min_hamming: 1,
            mismatch: -4,
            omega_a: 1e-40,
            omega_c: 1e-40,
            omega_p: 1e-4,
            pseudo_abundance: f64::INFINITY,
            pseudo_prevalence: 2,
            sse: 2,
            use_kmers: true,
            use_quals: true,
            vectorized_alignment: true,
        }
    }
}

impl DadaOpts {
    /// Normalize options as done in `R/dada.R:223-237`.
    pub fn normalize(&self) -> Result<NormalizedOpts> {
        if self.omega_a < 0.0 || self.omega_a >= 1.0 {
            bail!("OMEGA_A must be between zero and one.");
        }
        if self.omega_p < 0.0 || self.omega_p >= 1.0 {
            bail!("OMEGA_P must be between zero and one.");
        }
        let mut gap_penalty = self.gap_penalty;
        if gap_penalty > 0 {
            gap_penalty = -gap_penalty;
        }
        let mut homo_gap_penalty = self.homopolymer_gap_penalty.unwrap_or(gap_penalty);
        if homo_gap_penalty > 0 {
            homo_gap_penalty = -homo_gap_penalty;
        }
        let mut vectorized_alignment = self.vectorized_alignment;
        if homo_gap_penalty != gap_penalty {
            vectorized_alignment = false;
        }
        if vectorized_alignment && self.band_size == 0 {
            vectorized_alignment = false;
        }
        Ok(NormalizedOpts {
            band_size: self.band_size,
            detect_singletons: self.detect_singletons,
            gap_penalty,
            gapless: self.gapless,
            greedy: self.greedy,
            homo_gap_penalty,
            kdist_cutoff: self.kdist_cutoff,
            match_score: self.match_score,
            max_clust: self.max_clust,
            min_abundance: self.min_abundance,
            min_fold: self.min_fold,
            min_hamming: self.min_hamming,
            mismatch: self.mismatch,
            omega_a: self.omega_a,
            omega_c: self.omega_c,
            omega_p: self.omega_p,
            sse: self.sse,
            use_kmers: self.use_kmers,
            // R/dada.R:344 hardcodes `TRUE` for `use_quals` when calling `dada_uniques`.
            use_quals: true,
            vectorized_alignment,
        })
    }

    /// Parse `opts.json` exported by `jsonlite::toJSON(obj$opts, ...)`.
    pub fn from_json_file(path: &Path) -> Result<Self> {
        let content = fs::read_to_string(path)
            .with_context(|| format!("failed to read opts JSON: {}", path.display()))?;
        Self::from_json_str(&content)
    }

    /// Parse a flat JSON object into `DadaOpts`.
    pub fn from_json_str(s: &str) -> Result<Self> {
        let trimmed = s.trim();
        let inner = trimmed
            .strip_prefix('{')
            .and_then(|x| x.strip_suffix('}'))
            .context("opts.json must be a JSON object")?;

        let mut opts = Self::default();
        for entry in split_top_level_commas(inner) {
            let entry = entry.trim();
            if entry.is_empty() {
                continue;
            }
            let (k_raw, v_raw) = entry
                .split_once(':')
                .with_context(|| format!("invalid JSON key:value pair: {}", entry))?;
            let key = unquote_json_str(k_raw.trim())?;
            let val = v_raw.trim();

            match key {
                "BAND_SIZE" => opts.band_size = parse_json_i32(val)?,
                "DETECT_SINGLETONS" => opts.detect_singletons = parse_json_bool(val)?,
                "GAP_PENALTY" => opts.gap_penalty = parse_json_i32(val)?,
                "GAPLESS" => opts.gapless = parse_json_bool(val)?,
                "GREEDY" => opts.greedy = parse_json_bool(val)?,
                "HOMOPOLYMER_GAP_PENALTY" => {
                    opts.homopolymer_gap_penalty = if val == "null" {
                        None
                    } else {
                        Some(parse_json_i32(val)?)
                    };
                }
                "KDIST_CUTOFF" => opts.kdist_cutoff = parse_json_f64(val)?,
                "MATCH" => opts.match_score = parse_json_i32(val)?,
                "MAX_CLUST" => opts.max_clust = parse_json_i32(val)?,
                "MAX_CONSIST" => opts.max_consist = parse_json_i32(val)?,
                "MIN_ABUNDANCE" => opts.min_abundance = parse_json_u32(val)?,
                "MIN_FOLD" => opts.min_fold = parse_json_f64(val)?,
                "MIN_HAMMING" => opts.min_hamming = parse_json_u32(val)?,
                "MISMATCH" => opts.mismatch = parse_json_i32(val)?,
                "OMEGA_A" => opts.omega_a = parse_json_f64(val)?,
                "OMEGA_C" => opts.omega_c = parse_json_f64(val)?,
                "OMEGA_P" => opts.omega_p = parse_json_f64(val)?,
                "PSEUDO_ABUNDANCE" => opts.pseudo_abundance = parse_json_f64(val)?,
                "PSEUDO_PREVALENCE" => opts.pseudo_prevalence = parse_json_u32(val)?,
                "SSE" => opts.sse = parse_json_i32(val)?,
                "USE_KMERS" => opts.use_kmers = parse_json_bool(val)?,
                "USE_QUALS" => opts.use_quals = parse_json_bool(val)?,
                "VECTORIZED_ALIGNMENT" => opts.vectorized_alignment = parse_json_bool(val)?,
                _ => {} // Ignore unknown options for forward compatibility
            }
        }
        Ok(opts)
    }
}

/// Normalized options passed to `run_dada` / `dada_uniques`.
#[derive(Debug, Clone, Copy)]
pub struct NormalizedOpts {
    pub band_size: i32,
    pub detect_singletons: bool,
    pub gap_penalty: i32,
    pub gapless: bool,
    pub greedy: bool,
    pub homo_gap_penalty: i32,
    pub kdist_cutoff: f64,
    pub match_score: i32,
    pub max_clust: i32,
    pub min_abundance: u32,
    pub min_fold: f64,
    pub min_hamming: u32,
    pub mismatch: i32,
    pub omega_a: f64,
    pub omega_c: f64,
    pub omega_p: f64,
    pub sse: i32,
    pub use_kmers: bool,
    pub use_quals: bool,
    pub vectorized_alignment: bool,
}

/// Pair counts per alignment dispatch path across `b_compare` rounds.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PathCounts {
    pub kmer_filtered: u64,
    pub gapless: u64,
    pub vectorized: u64,
    pub homo: u64,
    pub endsfree: u64,
}

/// Always-on run statistics collected during `dada()` execution.
#[derive(Debug, Clone, Default)]
pub struct DadaStats {
    pub nraw: usize,
    pub total_reads: u64,
    pub nclust: usize,
    pub rounds: usize,
    pub pairs_per_path: PathCounts,
    /// Estimated banded-DP cells (via `align::estimate_dp_cells`) for `Homo` and `EndsFree`
    /// pairs in the FIRST `b_compare` round only (`rounds == 0`), excluding `Gapless`,
    /// `KmerFiltered`, and `Vectorized` pairs.
    /// Formula per pair: `len_center * (2 * band + |len_center - len_target| + 1)` for `band >= 0`,
    /// or `len_center * len_target` for `band < 0`.
    pub est_dp_cells_round1: u64,
    /// Actual DP cells (via `align::count_dp_cells`) counted for `Homo`, `EndsFree`, and
    /// `Vectorized` pairs across all `b_compare` rounds and final `subs_batch` / `birth_subs`
    /// (excluding `Gapless` and `KmerFiltered` pairs).
    pub actual_dp_cells: u64,
    pub clustering_sec: f64,
    pub final_subs_sec: f64,
}

/// Complete output of `dada()` for one sample, matching the R `dada` object fields.
#[derive(Debug, Clone)]
pub struct DadaResult {
    /// `(sequence, abundance)` per cluster (`$denoised` / `$sequence`).
    pub denoised: Vec<(String, u32)>,
    /// Cluster summary table (`$clustering`).
    pub clustering: Vec<ClusteringRow>,
    /// Birth substitutions (`$birth_subs`).
    pub birth_subs: Vec<BirthSubRow>,
    /// `16 x ncol` observed transition-by-quality matrix (`$trans`).
    pub trans: Vec<Vec<u64>>,
    /// `nclust x maxlen` cluster average quality matrix (`$quality` = `t(clusterquals)`).
    pub clusterquals: Vec<Vec<Option<f64>>>,
    /// 1-based cluster index per unique, or `None` (`NA`) if not corrected (`$map`).
    pub map: Vec<Option<usize>>,
    /// Final within-cluster p-value per unique (`$pval`).
    pub pval: Vec<f64>,
}

/// Read a `16 x ncol` `err_in.tsv` file into row-major `Vec<f64>` and `ncol`.
pub fn read_err_tsv(path: &Path) -> Result<(Vec<f64>, usize)> {
    let f = File::open(path)
        .with_context(|| format!("failed to open err TSV: {}", path.display()))?;
    let reader = BufReader::new(f);
    let mut lines = reader.lines();

    let header = lines
        .next()
        .context("err TSV is empty")?
        .context("failed to read err TSV header")?;
    let header_cols: Vec<&str> = header.split('\t').collect();
    if header_cols.len() < 2 {
        bail!("err TSV must have transition column and at least one quality column");
    }
    let ncol = header_cols.len() - 1;

    let mut err = Vec::with_capacity(ERR_NROW * ncol);
    let mut row_idx = 0usize;
    for line_res in lines {
        let line = line_res?;
        if line.trim().is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.split('\t').collect();
        if parts.len() != ncol + 1 {
            bail!(
                "err TSV row {} has {} columns, expected {}",
                row_idx,
                parts.len(),
                ncol + 1
            );
        }
        if row_idx >= ERR_NROW {
            bail!("err TSV has more than 16 rows");
        }
        if parts[0] != TRANSITION_NAMES[row_idx] {
            bail!(
                "err TSV row {} expected transition {}, got {}",
                row_idx,
                TRANSITION_NAMES[row_idx],
                parts[0]
            );
        }
        for &val_str in &parts[1..] {
            let v: f64 = val_str
                .parse()
                .with_context(|| format!("invalid float in err TSV: {}", val_str))?;
            err.push(v);
        }
        row_idx += 1;
    }
    if row_idx != ERR_NROW {
        bail!("err TSV has {} rows, expected 16", row_idx);
    }

    Ok((err, ncol))
}

/// Run `dada()` on a `DerepResult` with an unpadded `16 x ncol` error matrix and options.
///
/// Mirrors `R/dada.R:266-366` + `dada_uniques` / `run_dada` in `Rmain.cpp`.
pub fn run_dada_from_derep(
    derep: &DerepResult,
    err: &[f64],
    ncol: usize,
    opts: &DadaOpts,
    priors: &[bool],
    num_threads: usize,
) -> Result<DadaResult> {
    let backend = CpuBackend::new(num_threads);
    run_dada_from_derep_with_backend(derep, err, ncol, opts, priors, &backend)
}

/// Run `dada()` on a `DerepResult` using a caller-supplied [`CompareBackend`].
pub fn run_dada_from_derep_with_backend(
    derep: &DerepResult,
    err: &[f64],
    ncol: usize,
    opts: &DadaOpts,
    priors: &[bool],
    backend: &dyn CompareBackend,
) -> Result<DadaResult> {
    let mut stats = DadaStats::default();
    run_dada_from_derep_with_backend_and_stats(derep, err, ncol, opts, priors, backend, &mut stats)
}

/// Run `dada()` on a `DerepResult` using a caller-supplied [`CompareBackend`],
/// populating always-on [`DadaStats`].
pub fn run_dada_from_derep_with_backend_and_stats(
    derep: &DerepResult,
    err: &[f64],
    ncol: usize,
    opts: &DadaOpts,
    priors: &[bool],
    backend: &dyn CompareBackend,
    stats: &mut DadaStats,
) -> Result<DadaResult> {
    *stats = DadaStats::default();
    #[cfg(feature = "profiling")]
    let t_total = std::time::Instant::now();

    let nraw = derep.uniques.len();
    if nraw == 0 {
        bail!("Zero input sequences.");
    }
    if priors.len() != nraw {
        bail!(
            "priors length {} does not match uniques length {}",
            priors.len(),
            nraw
        );
    }

    if !opts.use_quals {
        bail!(
            "USE_QUALS=FALSE is unsupported because R dada2 1.40.0 behaviour is undefined \
             (pval.cpp indexes raw->qual unconditionally)"
        );
    }
    let has_quals = derep.uniques.iter().all(|u| !u.quals.is_empty());
    if !has_quals {
        bail!(
            "No-quality input is unsupported because R dada2 1.40.0 behaviour is undefined \
             (pval.cpp indexes raw->qual unconditionally)"
        );
    }

    let nopts = opts.normalize()?;
    let mut maxlen = 0usize;
    let mut minlen = SEQLEN;
    for u in &derep.uniques {
        maxlen = maxlen.max(u.sequence.len());
        minlen = minlen.min(u.sequence.len());
    }
    if maxlen >= SEQLEN {
        bail!("Input sequences exceed the maximum allowed string length.");
    }
    if minlen <= KMER_SIZE {
        bail!(
            "Input sequences must all be longer than the kmer-size ({}).",
            KMER_SIZE
        );
    }

    let qmax = {
        let mut max_q = 0.0_f64;
        for u in &derep.uniques {
            for &q in &u.quals {
                if q > max_q {
                    max_q = q;
                }
            }
        }
        let qceil = max_q.ceil() as usize;
        if qceil > 250 {
            bail!("Invalid maximum Phred quality score: {}", qceil);
        }
        qceil
    };

    let (err_padded, err_ncol) = pad_err_matrix(err, ncol, qmax)?;

    let mut raws = Vec::with_capacity(nraw);
    for (u, &prior) in derep.uniques.iter().zip(priors.iter()) {
        raws.push(Raw::new(
            &u.sequence,
            Some(u.quals.as_slice()),
            u.abundance as u32,
            prior,
        )?);
    }

    let store = SeqStore::from_raws(&raws);
    let err_matrix = ErrMatrix::new(&err_padded, err_ncol);
    let mut b = B::new(raws, nopts.omega_a, nopts.omega_p, nopts.use_quals);

    let mut compare_params = CompareParams {
        match_score: nopts.match_score,
        mismatch: nopts.mismatch,
        gap_pen: nopts.gap_penalty,
        homo_gap_pen: nopts.homo_gap_penalty,
        use_kmers: nopts.use_kmers,
        kdist_cutoff: 1.0, // Initial cluster: no kmer screen
        band_size: nopts.band_size,
        vectorized_alignment: nopts.vectorized_alignment,
        sse: nopts.sse,
        gapless: nopts.gapless,
        greedy: nopts.greedy,
    };

    #[cfg(feature = "profiling")]
    crate::profile::with_profile(|p| {
        p.unique_lengths = derep.uniques.iter().map(|u| u.sequence.len()).collect();
    });

    let t_clust = Instant::now();
    b_compare_with_backend_and_stats(
        &mut b,
        0,
        &store,
        &err_matrix,
        compare_params,
        backend,
        Some(stats),
    )?;
    #[cfg(feature = "profiling")]
    let t_pupd = std::time::Instant::now();
    b_p_update(&mut b, nopts.greedy, nopts.detect_singletons);
    #[cfg(feature = "profiling")]
    {
        let dt = t_pupd.elapsed().as_nanos();
        crate::profile::with_profile(|p| p.b_p_update_ns += dt);
    }

    compare_params.kdist_cutoff = nopts.kdist_cutoff;
    let max_clust = if nopts.max_clust < 1 {
        b.nraw()
    } else {
        nopts.max_clust as usize
    };

    while b.nclust() < max_clust {
        #[cfg(feature = "profiling")]
        let t_bud = std::time::Instant::now();
        let bud_res = b_bud(
            &mut b,
            nopts.min_fold,
            nopts.min_hamming,
            nopts.min_abundance,
        )?;
        #[cfg(feature = "profiling")]
        {
            let dt = t_bud.elapsed().as_nanos();
            crate::profile::with_profile(|p| p.b_bud_ns += dt);
        }
        let new_i = match bud_res {
            Some(idx) => idx,
            None => break,
        };

        b_compare_with_backend_and_stats(
            &mut b,
            new_i,
            &store,
            &err_matrix,
            compare_params,
            backend,
            Some(stats),
        )?;

        let mut nshuffle = 0usize;
        loop {
            #[cfg(feature = "profiling")]
            let t_shuf = std::time::Instant::now();
            let shuffled = b_shuffle2(&mut b)?;
            #[cfg(feature = "profiling")]
            {
                let dt = t_shuf.elapsed().as_nanos();
                crate::profile::with_profile(|p| p.b_shuffle2_ns += dt);
            }
            nshuffle += 1;
            if !shuffled || nshuffle >= MAX_SHUFFLE {
                break;
            }
        }

        #[cfg(feature = "profiling")]
        let t_pupd2 = std::time::Instant::now();
        b_p_update(&mut b, nopts.greedy, nopts.detect_singletons);
        #[cfg(feature = "profiling")]
        {
            let dt = t_pupd2.elapsed().as_nanos();
            crate::profile::with_profile(|p| p.b_p_update_ns += dt);
        }
    }

    stats.clustering_sec = t_clust.elapsed().as_secs_f64();

    // Final subs and birth_subs (Rmain.cpp:224-235)
    let t_final_wall = Instant::now();
    #[cfg(feature = "profiling")]
    let t_final = std::time::Instant::now();
    #[cfg(feature = "profiling")]
    crate::profile::with_profile(|p| p.in_final_subs = true);

    let mut subs: Vec<Option<Sub>> = vec![None; nraw];
    let mut birth_subs: Vec<Option<Sub>> = vec![None; b.nclust()];

    let mut sub_pairs = Vec::with_capacity(nraw);
    let mut sub_raw_indices = Vec::with_capacity(nraw);
    let mut birth_pairs = Vec::with_capacity(b.nclust().saturating_sub(1));

    for i in 0..b.nclust() {
        let center_idx = b.bi[i]
            .center
            .ok_or_else(|| anyhow::anyhow!("cluster {} has no center", i))?;
        for &raw_idx in &b.bi[i].raw_indices {
            sub_pairs.push((center_idx, raw_idx));
            sub_raw_indices.push(raw_idx);
        }
        if i > 0 {
            let parent_i = b.bi[i].birth_comp.i;
            let parent_center_idx = b.bi[parent_i]
                .center
                .ok_or_else(|| anyhow::anyhow!("parent cluster {} has no center", parent_i))?;
            birth_pairs.push((parent_center_idx, center_idx));
        }
    }

    let sub_params = CompareParams {
        use_kmers: false,
        kdist_cutoff: 1.0,
        ..compare_params
    };
    for &(ref_idx, query_idx) in &sub_pairs {
        let path = select_align_path(
            store.seq(ref_idx),
            store.kmer(ref_idx),
            store.kmer8(ref_idx),
            store.kord(ref_idx),
            store.seq(query_idx),
            store.kmer(query_idx),
            store.kmer8(query_idx),
            store.kord(query_idx),
            &sub_params,
        );
        if matches!(
            path,
            AlignPath::Homo | AlignPath::EndsFree | AlignPath::Vectorized
        ) {
            stats.actual_dp_cells += count_dp_cells(
                store.seq_lens[ref_idx],
                store.seq_lens[query_idx],
                sub_params.band_size,
            );
        }
    }
    let sub_batch = backend.subs_batch(&store, &sub_pairs, &sub_params)?;
    for (raw_idx, sub) in sub_raw_indices.into_iter().zip(sub_batch.to_subs()) {
        subs[raw_idx] = sub;
    }

    if !birth_pairs.is_empty() {
        let birth_params = CompareParams {
            use_kmers: nopts.use_kmers,
            kdist_cutoff: 1.0,
            ..compare_params
        };
        for &(ref_idx, query_idx) in &birth_pairs {
            let path = select_align_path(
                store.seq(ref_idx),
                store.kmer(ref_idx),
                store.kmer8(ref_idx),
                store.kord(ref_idx),
                store.seq(query_idx),
                store.kmer(query_idx),
                store.kmer8(query_idx),
                store.kord(query_idx),
                &birth_params,
            );
            if matches!(
                path,
                AlignPath::Homo | AlignPath::EndsFree | AlignPath::Vectorized
            ) {
                stats.actual_dp_cells += count_dp_cells(
                    store.seq_lens[ref_idx],
                    store.seq_lens[query_idx],
                    birth_params.band_size,
                );
            }
        }
        let birth_batch = backend.subs_batch(&store, &birth_pairs, &birth_params)?;
        for (idx, sub) in birth_batch.to_subs().into_iter().enumerate() {
            birth_subs[idx + 1] = sub;
        }
    }

    // Assign final within-cluster p-values and OMEGA_C correction (Rmain.cpp:239-252)
    let mut pval = vec![0.0_f64; nraw];
    for i in 0..b.nclust() {
        let center_idx = b.bi[i].center;
        let bi_reads = b.bi[i].reads as f64;
        for &raw_idx in &b.bi[i].raw_indices {
            let raw_entry = &mut b.raws[raw_idx];
            if Some(raw_idx) == center_idx {
                raw_entry.p = 1.0;
            } else {
                raw_entry.p = calc_pa(
                    raw_entry.raw.reads as i32,
                    raw_entry.comp.lambda * bi_reads,
                    true,
                );
                if raw_entry.p < nopts.omega_c {
                    raw_entry.correct = false;
                }
            }
            pval[raw_idx] = raw_entry.p;
        }
    }

    let clustering = b_make_clustering_df(&b, &subs, &birth_subs, has_quals)?;
    let trans = b_make_transition_by_quality_matrix(&b, &subs, has_quals, err_ncol);
    let clusterquals = b_make_cluster_quality_matrix(&b, &subs, has_quals, maxlen);
    let birth_subs_df = b_make_birth_subs_df(&b, &birth_subs, has_quals)?;

    let mut map = vec![None; nraw];
    for (i, bi) in b.bi.iter().enumerate() {
        for &raw_idx in &bi.raw_indices {
            if b.raws[raw_idx].correct {
                map[raw_idx] = Some(i + 1);
            } else {
                map[raw_idx] = None;
            }
        }
    }

    let denoised = clustering
        .iter()
        .map(|row| (row.sequence.clone(), row.abundance))
        .collect();

    stats.nraw = nraw;
    stats.total_reads = b.reads;
    stats.nclust = b.nclust();
    stats.final_subs_sec = t_final_wall.elapsed().as_secs_f64();

    #[cfg(feature = "profiling")]
    {
        let dt_final = t_final.elapsed().as_nanos();
        let dt_total = t_total.elapsed().as_nanos();
        crate::profile::with_profile(|p| {
            p.in_final_subs = false;
            p.final_subs_output_ns += dt_final;
            p.total_ns = dt_total;
        });
    }

    Ok(DadaResult {
        denoised,
        clustering,
        birth_subs: birth_subs_df,
        trans,
        clusterquals,
        map,
        pval,
    })
}

/// Write all `DadaResult` TSVs (`denoised.tsv`, `clustering.tsv`, `birth_subs.tsv`,
/// `map.tsv`, `pval.tsv`, `trans.tsv`, `clusterquals.tsv`) to `out_dir`.
pub fn write_dada_tsv(res: &DadaResult, out_dir: &Path) -> Result<()> {
    fs::create_dir_all(out_dir)?;

    // 1. denoised.tsv
    {
        let mut w = BufWriter::new(File::create(out_dir.join("denoised.tsv"))?);
        writeln!(w, "index\tsequence\tabundance")?;
        for (i, (seq, abund)) in res.denoised.iter().enumerate() {
            writeln!(w, "{}\t{}\t{}", i + 1, seq, abund)?;
        }
    }

    // 2. clustering.tsv
    {
        let mut w = BufWriter::new(File::create(out_dir.join("clustering.tsv"))?);
        writeln!(
            w,
            "sequence\tabundance\tn0\tn1\tnunq\tpval\tbirth_from\tbirth_pval\tbirth_fold\tbirth_ham\tbirth_qave"
        )?;
        for row in &res.clustering {
            writeln!(
                w,
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                row.sequence,
                row.abundance,
                row.n0,
                row.n1,
                row.nunq,
                row.pval,
                fmt_opt_usize(row.birth_from),
                fmt_opt_f64(row.birth_pval),
                fmt_opt_f64(row.birth_fold),
                fmt_opt_u32(row.birth_ham),
                fmt_opt_f64(row.birth_qave),
            )?;
        }
    }

    // 3. birth_subs.tsv
    {
        let mut w = BufWriter::new(File::create(out_dir.join("birth_subs.tsv"))?);
        writeln!(w, "pos\tref\tsub\tqual\tclust")?;
        for row in &res.birth_subs {
            writeln!(
                w,
                "{}\t{}\t{}\t{}\t{}",
                row.pos,
                row.ref_nt,
                row.sub_nt,
                fmt_opt_f64(row.qual),
                row.clust
            )?;
        }
    }

    // 4. map.tsv
    {
        let mut w = BufWriter::new(File::create(out_dir.join("map.tsv"))?);
        writeln!(w, "unique_index\tcluster_index")?;
        for (i, m) in res.map.iter().enumerate() {
            writeln!(w, "{}\t{}", i + 1, fmt_opt_usize(*m))?;
        }
    }

    // 5. pval.tsv
    {
        let mut w = BufWriter::new(File::create(out_dir.join("pval.tsv"))?);
        writeln!(w, "unique_index\tpval")?;
        for (i, p) in res.pval.iter().enumerate() {
            writeln!(w, "{}\t{}", i + 1, p)?;
        }
    }

    // 6. trans.tsv
    {
        let mut w = BufWriter::new(File::create(out_dir.join("trans.tsv"))?);
        let ncol = res.trans.first().map_or(0, Vec::len);
        write!(w, "transition")?;
        for col in 0..ncol {
            write!(w, "\t{}", col)?;
        }
        writeln!(w)?;
        for (r, name) in TRANSITION_NAMES.iter().enumerate() {
            write!(w, "{}", name)?;
            for &val in &res.trans[r] {
                write!(w, "\t{}", val)?;
            }
            writeln!(w)?;
        }
    }

    // 7. clusterquals.tsv
    {
        let mut w = BufWriter::new(File::create(out_dir.join("clusterquals.tsv"))?);
        let maxlen = res.clusterquals.first().map_or(0, Vec::len);
        write!(w, "cluster")?;
        for pos in 1..=maxlen {
            write!(w, "\tpos{}", pos)?;
        }
        writeln!(w)?;
        for (r, row) in res.clusterquals.iter().enumerate() {
            write!(w, "{}", r + 1)?;
            for &val in row {
                write!(w, "\t{}", fmt_opt_f64(val))?;
            }
            writeln!(w)?;
        }
    }

    Ok(())
}

fn fmt_opt_usize(v: Option<usize>) -> String {
    match v {
        Some(x) => x.to_string(),
        None => "NA".to_string(),
    }
}

fn fmt_opt_u32(v: Option<u32>) -> String {
    match v {
        Some(x) => x.to_string(),
        None => "NA".to_string(),
    }
}

fn fmt_opt_f64(v: Option<f64>) -> String {
    match v {
        Some(x) if x.is_nan() => "NA".to_string(),
        Some(x) => x.to_string(),
        None => "NA".to_string(),
    }
}

fn split_top_level_commas(s: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut in_str = false;
    let mut escape = false;
    let mut bracket_depth = 0usize;
    let mut brace_depth = 0usize;
    let mut start = 0usize;
    for (idx, ch) in s.char_indices() {
        if escape {
            escape = false;
            continue;
        }
        if in_str {
            if ch == '\\' {
                escape = true;
            } else if ch == '"' {
                in_str = false;
            }
        } else {
            match ch {
                '"' => in_str = true,
                '[' => bracket_depth += 1,
                ']' => bracket_depth = bracket_depth.saturating_sub(1),
                '{' => brace_depth += 1,
                '}' => brace_depth = brace_depth.saturating_sub(1),
                ',' if bracket_depth == 0 && brace_depth == 0 => {
                    parts.push(&s[start..idx]);
                    start = idx + 1;
                }
                _ => {}
            }
        }
    }
    parts.push(&s[start..]);
    parts
}

/// Read prior sequences from a FASTA (`.fa` / `.fasta`) or plain-text file (one sequence per line).
pub fn read_priors_file(path: &Path) -> Result<Vec<String>> {
    let content = fs::read_to_string(path)
        .with_context(|| format!("failed to read priors file: {}", path.display()))?;
    let mut priors = Vec::new();
    let is_fasta = content.lines().any(|l| l.trim_start().starts_with('>'));
    if is_fasta {
        let mut cur = String::new();
        for line in content.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if trimmed.starts_with('>') {
                if !cur.is_empty() {
                    priors.push(std::mem::take(&mut cur));
                }
            } else {
                cur.push_str(trimmed);
            }
        }
        if !cur.is_empty() {
            priors.push(cur);
        }
    } else {
        for line in content.lines() {
            let trimmed = line.trim();
            if !trimmed.is_empty() {
                priors.push(trimmed.to_string());
            }
        }
    }
    Ok(priors)
}

/// Parse optional `"priors"` string or array of strings from an `opts.json` file.
pub fn parse_priors_from_json_file(path: &Path) -> Result<Vec<String>> {
    let content = fs::read_to_string(path)
        .with_context(|| format!("failed to read opts JSON: {}", path.display()))?;
    let trimmed = content.trim();
    let inner = trimmed
        .strip_prefix('{')
        .and_then(|x| x.strip_suffix('}'))
        .context("opts.json must be a JSON object")?;
    for entry in split_top_level_commas(inner) {
        let entry = entry.trim();
        if entry.is_empty() {
            continue;
        }
        let Some((k_raw, v_raw)) = entry.split_once(':') else {
            continue;
        };
        let key = unquote_json_str(k_raw.trim())?;
        if key == "priors" {
            let val = v_raw.trim();
            if val == "null" {
                return Ok(Vec::new());
            }
            if let Some(arr_inner) = val.strip_prefix('[').and_then(|x| x.strip_suffix(']')) {
                let mut out = Vec::new();
                for item in split_top_level_commas(arr_inner) {
                    let item = item.trim();
                    if !item.is_empty() {
                        out.push(unquote_json_str(item)?.to_string());
                    }
                }
                return Ok(out);
            }
            return Ok(vec![unquote_json_str(val)?.to_string()]);
        }
    }
    Ok(Vec::new())
}

/// Match prior sequences against dereplicated uniques (exact sequence match).
pub fn match_priors(derep: &DerepResult, prior_seqs: &[String]) -> Vec<bool> {
    if prior_seqs.is_empty() {
        return vec![false; derep.uniques.len()];
    }
    let set: HashSet<&[u8]> = prior_seqs.iter().map(|s| s.as_bytes()).collect();
    derep
        .uniques
        .iter()
        .map(|u| set.contains(u.sequence.as_slice()))
        .collect()
}

fn unquote_json_str(s: &str) -> Result<&str> {
    s.strip_prefix('"')
        .and_then(|x| x.strip_suffix('"'))
        .with_context(|| format!("expected JSON string, got: {}", s))
}

fn parse_json_bool(s: &str) -> Result<bool> {
    match s {
        "true" => Ok(true),
        "false" => Ok(false),
        _ => bail!("expected JSON bool, got: {}", s),
    }
}

fn parse_json_i32(s: &str) -> Result<i32> {
    s.parse::<i32>()
        .with_context(|| format!("expected JSON i32, got: {}", s))
}

fn parse_json_u32(s: &str) -> Result<u32> {
    s.parse::<u32>()
        .with_context(|| format!("expected JSON u32, got: {}", s))
}

fn parse_json_f64(s: &str) -> Result<f64> {
    if let Ok(inner) = unquote_json_str(s) {
        return match inner {
            "Inf" | "Infinity" => Ok(f64::INFINITY),
            "-Inf" | "-Infinity" => Ok(f64::NEG_INFINITY),
            _ => inner
                .parse::<f64>()
                .with_context(|| format!("expected JSON f64 string, got: {}", s)),
        };
    }
    s.parse::<f64>()
        .with_context(|| format!("expected JSON f64, got: {}", s))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opts_normalize_and_json_parse() {
        let json = r#"{
            "BAND_SIZE": 0,
            "GAP_PENALTY": 8,
            "HOMOPOLYMER_GAP_PENALTY": null,
            "PSEUDO_ABUNDANCE": "Inf",
            "VECTORIZED_ALIGNMENT": true
        }"#;
        let opts = DadaOpts::from_json_str(json).unwrap();
        assert_eq!(opts.band_size, 0);
        assert!(opts.pseudo_abundance.is_infinite());
        let norm = opts.normalize().unwrap();
        assert_eq!(norm.gap_penalty, -8);
        assert_eq!(norm.homo_gap_penalty, -8);
        assert!(!norm.vectorized_alignment); // forced false when BAND_SIZE == 0

        let opts2 = DadaOpts {
            homopolymer_gap_penalty: Some(-1),
            vectorized_alignment: true,
            ..Default::default()
        };
        let norm2 = opts2.normalize().unwrap();
        assert!(!norm2.vectorized_alignment); // forced false when homo != gap

        assert!(DadaOpts::default().vectorized_alignment);
    }

    #[test]
    fn no_quals_and_use_quals_false_fail_early() {
        use crate::derep::DerepUnique;

        let err = vec![0.001_f64; 16 * 41];
        let derep_with_quals = DerepResult {
            uniques: vec![DerepUnique {
                sequence: b"ACGTACGTACGT".to_vec(),
                abundance: 10,
                quals: vec![30.0; 12],
            }],
            map: vec![Some(1); 10],
        };
        let opts_no_quals = DadaOpts {
            use_quals: false,
            ..Default::default()
        };
        let res1 = run_dada_from_derep(&derep_with_quals, &err, 41, &opts_no_quals, &[false], 1);
        let msg1 = res1.unwrap_err().to_string();
        assert!(
            msg1.contains("USE_QUALS=FALSE") && msg1.contains("undefined"),
            "unexpected error: {}",
            msg1
        );

        let derep_no_quals = DerepResult {
            uniques: vec![DerepUnique {
                sequence: b"ACGTACGTACGT".to_vec(),
                abundance: 10,
                quals: Vec::new(),
            }],
            map: vec![Some(1); 10],
        };
        let res2 = run_dada_from_derep(
            &derep_no_quals,
            &err,
            41,
            &DadaOpts::default(),
            &[false],
            1,
        );
        let msg2 = res2.unwrap_err().to_string();
        assert!(
            msg2.contains("No-quality") && msg2.contains("undefined"),
            "unexpected error: {}",
            msg2
        );
    }

    #[test]
    fn write_dada_tsv_preserves_small_floats() {
        use std::path::PathBuf;

        let out_dir = PathBuf::from("/tmp/opencode/dada_write_tsv_float_test");
        let _ = fs::remove_dir_all(&out_dir);
        let small_p = 4.835_166_073_741_652e-125_f64;
        let birth_p = 4.395_512_910_399_64e-35_f64;
        let huge_fold = 2.2750473502967825e+34_f64;

        let res = DadaResult {
            denoised: vec![("ACGT".to_string(), 10)],
            clustering: vec![ClusteringRow {
                sequence: "ACGT".to_string(),
                abundance: 10,
                n0: 5,
                n1: 0,
                nunq: 1,
                pval: small_p,
                birth_from: Some(1),
                birth_type: 'A',
                birth_pval: Some(birth_p),
                birth_fold: Some(huge_fold),
                birth_ham: Some(2),
                birth_qave: Some(40.0),
            }],
            birth_subs: Vec::new(),
            map: vec![Some(1)],
            pval: vec![small_p],
            trans: vec![vec![0; 41]; 16],
            clusterquals: vec![vec![Some(40.0); 4]],
        };
        write_dada_tsv(&res, &out_dir).unwrap();

        let pval_txt = fs::read_to_string(out_dir.join("pval.tsv")).unwrap();
        let pval_line = pval_txt.lines().nth(1).unwrap();
        let parsed_pval: f64 = pval_line.split('\t').nth(1).unwrap().parse().unwrap();
        assert_eq!(parsed_pval.to_bits(), small_p.to_bits());

        let clust_txt = fs::read_to_string(out_dir.join("clustering.tsv")).unwrap();
        let clust_cols: Vec<&str> = clust_txt.lines().nth(1).unwrap().split('\t').collect();
        assert_eq!(clust_cols[5].parse::<f64>().unwrap().to_bits(), small_p.to_bits());
        assert_eq!(clust_cols[7].parse::<f64>().unwrap().to_bits(), birth_p.to_bits());
        assert_eq!(clust_cols[8].parse::<f64>().unwrap().to_bits(), huge_fold.to_bits());

        let _ = fs::remove_dir_all(&out_dir);
    }

    #[test]
    fn dada_stats_tracks_counts_and_dp_cells() {
        use crate::derep::{DerepResult, DerepUnique};
        use crate::gpu_emu::EmuBackend;

        let s1 = b"AAAACCCCGGGGTTTTACGTACGT".to_vec();
        // 1-bp deletion in the homopolymer run so lengths differ (24 vs 23),
        // bypassing the gapless shortcut and exercising the Homo aligner.
        let s2 = b"AAACCCCGGGGTTTTACGTACGT".to_vec();
        let q1 = vec![35.0; s1.len()];
        let q2 = vec![35.0; s2.len()];
        let derep = DerepResult {
            uniques: vec![
                DerepUnique {
                    sequence: s1,
                    abundance: 50,
                    quals: q1,
                },
                DerepUnique {
                    sequence: s2,
                    abundance: 5,
                    quals: q2,
                },
            ],
            map: [vec![Some(0); 50], vec![Some(1); 5]].concat(),
        };
        let mut err = vec![0.001_f64; 16 * 41];
        for b in 0..4 {
            for q in 0..41 {
                err[(b * 4 + b) * 41 + q] = 0.997;
            }
        }
        let opts = DadaOpts {
            homopolymer_gap_penalty: Some(-1),
            band_size: 4,
            ..DadaOpts::default()
        };
        let priors = vec![false; 2];

        let cpu = CpuBackend::new(1);
        let mut stats_cpu = DadaStats::default();
        let res_cpu = run_dada_from_derep_with_backend_and_stats(
            &derep,
            &err,
            41,
            &opts,
            &priors,
            &cpu,
            &mut stats_cpu,
        )
        .unwrap();

        let emu = EmuBackend::with_threads(2);
        let mut stats_emu = DadaStats::default();
        let res_emu = run_dada_from_derep_with_backend_and_stats(
            &derep,
            &err,
            41,
            &opts,
            &priors,
            &emu,
            &mut stats_emu,
        )
        .unwrap();

        assert_eq!(res_cpu.denoised, res_emu.denoised);
        assert_eq!(stats_cpu.nraw, 2);
        assert_eq!(stats_cpu.total_reads, 55);
        assert_eq!(stats_cpu.nclust, res_cpu.denoised.len());
        assert!(stats_cpu.rounds >= 1);
        assert_eq!(stats_cpu.pairs_per_path, stats_emu.pairs_per_path);
        assert!(stats_cpu.pairs_per_path.homo > 0);
        assert_eq!(stats_cpu.est_dp_cells_round1, stats_emu.est_dp_cells_round1);
        assert_eq!(stats_cpu.actual_dp_cells, stats_emu.actual_dp_cells);
        assert!(stats_cpu.est_dp_cells_round1 > 0);
        assert!(stats_cpu.actual_dp_cells > 0);
    }

    #[test]
    fn dada_stats_gapless_pair_contributes_zero_est_dp_cells_round1() {
        use crate::derep::{DerepResult, DerepUnique};

        let s1 = b"AAAACCCCGGGGTTTTACGTACGT".to_vec();
        let mut s2 = s1.clone();
        s2[4] = b'T';
        let q1 = vec![35.0; s1.len()];
        let q2 = vec![35.0; s2.len()];
        let derep = DerepResult {
            uniques: vec![
                DerepUnique {
                    sequence: s1,
                    abundance: 50,
                    quals: q1,
                },
                DerepUnique {
                    sequence: s2,
                    abundance: 5,
                    quals: q2,
                },
            ],
            map: [vec![Some(0); 50], vec![Some(1); 5]].concat(),
        };
        let mut err = vec![0.001_f64; 16 * 41];
        for b in 0..4 {
            for q in 0..41 {
                err[(b * 4 + b) * 41 + q] = 0.997;
            }
        }
        let opts = DadaOpts {
            homopolymer_gap_penalty: Some(-1),
            band_size: 4,
            ..DadaOpts::default()
        };
        let priors = vec![false; 2];

        let cpu = CpuBackend::new(1);
        let mut stats = DadaStats::default();
        run_dada_from_derep_with_backend_and_stats(
            &derep,
            &err,
            41,
            &opts,
            &priors,
            &cpu,
            &mut stats,
        )
        .unwrap();

        assert_eq!(stats.pairs_per_path.gapless, 2);
        assert_eq!(stats.pairs_per_path.homo, 0);
        assert_eq!(stats.pairs_per_path.endsfree, 0);
        assert_eq!(stats.est_dp_cells_round1, 0);
    }
}
