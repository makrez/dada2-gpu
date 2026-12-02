//! CUDA backend (`CudaBackend`) for DADA2 homopolymer alignment + fused lambda/hamming.
//!
//! When built without the `cuda` feature, this crate compiles as an empty stub so
//! `cargo test` and `cargo clippy` succeed without a CUDA toolkit.

#[cfg(feature = "cuda")]
mod cuda_impl {
    use std::ops::Range;
    use std::sync::{Arc, Mutex};

    use anyhow::{bail, Context, Result};
    use cudarc::driver::{
        CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
    };
    use cudarc::nvrtc::Ptx;
    use dada2_core::cluster::CompareParams;
    use dada2_core::gpu_emu::{
        dispatch_compare_batch, dispatch_subs_batch, BandGeom,
        SMEM_DIAG_LIMIT as EMU_SMEM_DIAG_LIMIT,
    };
    use dada2_core::lambda::ERR_NROW;
    use dada2_core::soa::{CompareBackend, ErrMatrix, PairResult, SeqStore, SubBatch};
    use dada2_core::subs::Sub;

    const PTX_SM70: &str = include_str!(concat!(env!("OUT_DIR"), "/homo_align_sm70.ptx"));
    const PTX_SM75: &str = include_str!(concat!(env!("OUT_DIR"), "/homo_align_sm75.ptx"));
    const PTX_SM80: &str = include_str!(concat!(env!("OUT_DIR"), "/homo_align_sm80.ptx"));
    const PTX_SM86: &str = include_str!(concat!(env!("OUT_DIR"), "/homo_align_sm86.ptx"));
    const PTX_SM89: &str = include_str!(concat!(env!("OUT_DIR"), "/homo_align_sm89.ptx"));
    const PTX_COMPUTE80: &str =
        include_str!(concat!(env!("OUT_DIR"), "/homo_align_compute80.ptx"));

    const BLOCK_THREADS: u32 = 256;
    /// 48 KB default shared memory limit per block -> 12,288 int32s -> 4096 per diag buffer.
    const SMEM_DIAG_LIMIT: i32 = EMU_SMEM_DIAG_LIMIT as i32;
    /// Default GPU scratch budget: 1 GiB.
    const DEFAULT_SCRATCH_BUDGET_MB: usize = 1024;
    const ENV_SCRATCH_MB: &str = "DADA2_GPU_SCRATCH_MB";

    pub(crate) fn select_ptx_for_cc(major: i32, minor: i32) -> Result<(&'static str, &'static str)> {
        let cc = major * 10 + minor;
        if cc < 70 {
            bail!(
                "unsupported CUDA compute capability sm_{}{}; minimum supported is sm_70",
                major,
                minor
            );
        }
        let selected = match cc {
            70..=74 => ("sm_70", PTX_SM70),
            75..=79 => ("sm_75", PTX_SM75),
            80..=85 => ("sm_80", PTX_SM80),
            86..=88 => ("sm_86", PTX_SM86),
            89 => ("sm_89", PTX_SM89),
            _ => ("compute_80", PTX_COMPUTE80),
        };
        Ok(selected)
    }

    pub(crate) fn resolve_scratch_budget_bytes(override_mb: Option<usize>) -> Result<usize> {
        let mb = match override_mb {
            Some(v) => v,
            None => match std::env::var(ENV_SCRATCH_MB) {
                Ok(raw) => raw.trim().parse::<usize>().with_context(|| {
                    format!("invalid {}={:?}; expected positive integer MiB", ENV_SCRATCH_MB, raw)
                })?,
                Err(std::env::VarError::NotPresent) => DEFAULT_SCRATCH_BUDGET_MB,
                Err(e) => bail!("failed to read {}: {}", ENV_SCRATCH_MB, e),
            },
        };
        if mb == 0 {
            bail!("GPU scratch budget must be > 0 MiB");
        }
        mb.checked_mul(1024 * 1024)
            .context("GPU scratch budget overflow")
    }

    pub(crate) fn plan_chunks(pair_bytes: &[usize], budget_bytes: usize) -> Vec<Range<usize>> {
        let mut chunks = Vec::new();
        let mut start = 0usize;
        let mut acc = 0usize;
        for (i, &b) in pair_bytes.iter().enumerate() {
            if i > start && acc.saturating_add(b) > budget_bytes {
                chunks.push(start..i);
                start = i;
                acc = b;
            } else {
                acc = acc.saturating_add(b);
            }
        }
        if start < pair_bytes.len() {
            chunks.push(start..pair_bytes.len());
        }
        chunks
    }

    struct UploadedStore {
        store_id: u64,
        nraw: usize,
        has_quals: bool,
        d_seqs: CudaSlice<u8>,
        d_seq_offsets: CudaSlice<u64>,
        d_seq_lens: CudaSlice<u32>,
        d_quals: CudaSlice<u8>,
    }

    struct UploadedErr {
        err_hash: u64,
        err_ncol: usize,
        err_len: usize,
        d_err: CudaSlice<f64>,
    }

    struct CudaState {
        _ctx: Arc<CudaContext>,
        stream: Arc<CudaStream>,
        _module: Arc<CudaModule>,
        fn_lambda: CudaFunction,
        fn_subs: CudaFunction,
        store: Option<UploadedStore>,
        err: Option<UploadedErr>,
    }

    /// CUDA implementation of [`CompareBackend`].
    ///
    /// Uploads `SeqStore` and `ErrMatrix` once per sample (keyed by unique store ID
    /// and error-matrix content hash), performs host-side k-mer screening and
    /// gapless/vectorized dispatch, and launches `homo_align.cu` on the GPU in
    /// VRAM-budgeted chunks for all pairs taking `AlignPath::Homo`.
    pub struct CudaBackend {
        state: Mutex<CudaState>,
        scratch_budget_bytes: usize,
        num_threads: usize,
        device_name: String,
    }

    impl CudaBackend {
        pub fn new(device_ordinal: usize) -> Result<Self> {
            Self::with_options(device_ordinal, None, 1)
        }

        pub fn with_scratch_budget_mb(device_ordinal: usize, scratch_mb: usize) -> Result<Self> {
            Self::with_options(device_ordinal, Some(scratch_mb), 1)
        }

        pub fn with_options(
            device_ordinal: usize,
            scratch_mb: Option<usize>,
            num_threads: usize,
        ) -> Result<Self> {
            let budget = resolve_scratch_budget_bytes(scratch_mb)?;
            Self::with_scratch_budget_bytes(device_ordinal, budget, num_threads)
        }

        pub fn device_name(&self) -> &str {
            &self.device_name
        }

        fn with_scratch_budget_bytes(
            device_ordinal: usize,
            scratch_budget_bytes: usize,
            num_threads: usize,
        ) -> Result<Self> {
            let ctx = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                CudaContext::new(device_ordinal)
            }))
            .map_err(|_| {
                anyhow::anyhow!(
                    "CUDA driver library (libcuda.so) not available on this machine"
                )
            })?
            .map_err(|e| {
                anyhow::anyhow!("CUDA init failed on device {}: {:?}", device_ordinal, e)
            })?;
            let device_name = ctx
                .name()
                .unwrap_or_else(|_| format!("CUDA device {}", device_ordinal));
            let stream = ctx.default_stream();

            let (major, minor) = ctx.compute_capability().map_err(|e| {
                anyhow::anyhow!(
                    "failed to query CUDA compute capability on device {}: {:?}",
                    device_ordinal,
                    e
                )
            })?;
            let (arch_name, ptx_src) = select_ptx_for_cc(major, minor)?;

            let module = ctx.load_module(Ptx::from_src(ptx_src)).map_err(|e| {
                anyhow::anyhow!(
                    "failed to load PTX module ({}) for sm_{}{}: {:?}",
                    arch_name,
                    major,
                    minor,
                    e
                )
            })?;
            let fn_lambda = module
                .load_function("homo_align_lambda_kernel")
                .map_err(|e| anyhow::anyhow!("failed to load homo_align_lambda_kernel: {:?}", e))?;
            let fn_subs = module
                .load_function("homo_align_subs_kernel")
                .map_err(|e| anyhow::anyhow!("failed to load homo_align_subs_kernel: {:?}", e))?;

            Ok(Self {
                state: Mutex::new(CudaState {
                    _ctx: ctx,
                    stream,
                    _module: module,
                    fn_lambda,
                    fn_subs,
                    store: None,
                    err: None,
                }),
                scratch_budget_bytes,
                num_threads: num_threads.max(1),
                device_name,
            })
        }

        fn ensure_store(state: &mut CudaState, store: &SeqStore) -> Result<()> {
            let already = state.store.as_ref().is_some_and(|s| {
                s.store_id == store.id()
                    && s.nraw == store.len()
                    && s.has_quals == store.has_quals
            });
            if already {
                return Ok(());
            }

            let stream = &state.stream;
            let seqs_slice = if store.seqs.is_empty() {
                &[0u8][..]
            } else {
                &store.seqs
            };
            let offsets_u64: Vec<u64> = store.seq_offsets.iter().map(|&x| x as u64).collect();
            let lens_u32: Vec<u32> = store.seq_lens.iter().map(|&x| x as u32).collect();
            let quals_slice = if store.quals.is_empty() {
                &[0u8][..]
            } else {
                &store.quals
            };

            let d_seqs = stream.clone_htod(seqs_slice)?;
            let d_seq_offsets = stream.clone_htod(if offsets_u64.is_empty() {
                &[0u64][..]
            } else {
                &offsets_u64
            })?;
            let d_seq_lens = stream.clone_htod(if lens_u32.is_empty() {
                &[0u32][..]
            } else {
                &lens_u32
            })?;
            let d_quals = stream.clone_htod(quals_slice)?;

            state.store = Some(UploadedStore {
                store_id: store.id(),
                nraw: store.len(),
                has_quals: store.has_quals,
                d_seqs,
                d_seq_offsets,
                d_seq_lens,
                d_quals,
            });
            Ok(())
        }

        fn ensure_err(state: &mut CudaState, err: &ErrMatrix<'_>) -> Result<()> {
            let hash = err.content_hash();
            let already = state.err.as_ref().is_some_and(|e| {
                e.err_hash == hash && e.err_ncol == err.ncol && e.err_len == err.data.len()
            });
            if already {
                return Ok(());
            }
            let d_err = state.stream.clone_htod(err.data)?;
            state.err = Some(UploadedErr {
                err_hash: hash,
                err_ncol: err.ncol,
                err_len: err.data.len(),
                d_err,
            });
            Ok(())
        }

        fn validate_bases(label: &str, seq: &[u8]) -> Result<()> {
            for &b in seq {
                if !(1..=4).contains(&b) {
                    bail!("unexpected non-ACGT nucleotide code in alignment: {}={}", label, b);
                }
            }
            Ok(())
        }
    }

    impl CompareBackend for CudaBackend {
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
                bail!("center index {} out of range (nraw={})", center, store.len());
            }
            if err.ncol == 0 {
                bail!("error matrix must have at least 1 column");
            }
            if err.data.len() != ERR_NROW * err.ncol {
                bail!(
                    "error matrix length {} does not match 16 x {}",
                    err.data.len(),
                    err.ncol
                );
            }

            dispatch_compare_batch(
                store,
                center,
                targets,
                params,
                err,
                use_quals,
                self.num_threads,
                |homo_slots| {
                    let seq1 = store.seq(center);
                    if use_quals && !store.has_quals {
                        bail!("use_quals=true requires Raw::qual to be present");
                    }
                    Self::validate_bases("s1", seq1)?;

                    let len1 = store.seq_lens[center];
                    let mut pair_bytes = Vec::with_capacity(homo_slots.len());
                    let mut geoms = Vec::with_capacity(homo_slots.len());
                    for &(_, target) in homo_slots {
                        let seq2 = store.seq(target);
                        Self::validate_bases("s2", seq2)?;
                        if use_quals {
                            let qvec = store
                                .qual(target)
                                .context("use_quals=true requires Raw::qual to be present")?;
                            for &q in qvec {
                                if (q as usize) >= err.ncol {
                                    bail!(
                                        "Rounded quality ({}) exceeded range of err lookup table (ncol={}).",
                                        q,
                                        err.ncol
                                    );
                                }
                            }
                        }
                        let len2 = seq2.len();
                        let geom = BandGeom::new(len1, len2, params.band_size);
                        let p_bytes = (len1 + 1) * geom.band_w;
                        let b0_bytes = len2;
                        let d_bytes = if geom.diag_stride <= EMU_SMEM_DIAG_LIMIT {
                            0
                        } else {
                            3 * geom.diag_stride * std::mem::size_of::<i32>()
                        };
                        pair_bytes.push(p_bytes + b0_bytes + d_bytes);
                        geoms.push(geom);
                    }

                    let chunks = plan_chunks(&pair_bytes, self.scratch_budget_bytes);

                    let mut max_chunk_pairs = 1usize;
                    let mut max_chunk_p = 1usize;
                    let mut max_chunk_b0 = 1usize;
                    let mut max_chunk_d_global = 1usize;
                    for range in &chunks {
                        let mut cp = 0usize;
                        let mut cb0 = 0usize;
                        let mut cd = 0usize;
                        for idx in range.clone() {
                            let (_, target) = homo_slots[idx];
                            let len2 = store.seq_lens[target];
                            let geom = &geoms[idx];
                            cp += (len1 + 1) * geom.band_w;
                            cb0 += len2;
                            if geom.diag_stride > EMU_SMEM_DIAG_LIMIT {
                                cd += 3 * geom.diag_stride;
                            }
                        }
                        max_chunk_pairs = max_chunk_pairs.max(range.len());
                        max_chunk_p = max_chunk_p.max(cp);
                        max_chunk_b0 = max_chunk_b0.max(cb0);
                        max_chunk_d_global = max_chunk_d_global.max(cd);
                    }

                    let mut state = self
                        .state
                        .lock()
                        .map_err(|_| anyhow::anyhow!("CudaBackend mutex poisoned"))?;
                    Self::ensure_store(&mut state, store)?;
                    Self::ensure_err(&mut state, err)?;

                    let stream = state.stream.clone();
                    let req_bytes = max_chunk_p
                        + max_chunk_b0
                        + max_chunk_d_global * std::mem::size_of::<i32>();
                    let mut d_p_scratch = stream.alloc_zeros::<u8>(max_chunk_p).with_context(|| {
                        format!(
                            "failed to allocate GPU p_scratch ({} B; total chunk scratch {:.2} MiB, budget {:.2} MiB)",
                            max_chunk_p,
                            req_bytes as f64 / (1024.0 * 1024.0),
                            self.scratch_budget_bytes as f64 / (1024.0 * 1024.0)
                        )
                    })?;
                    let mut d_b0_scratch = stream.alloc_zeros::<u8>(max_chunk_b0).with_context(|| {
                        format!("failed to allocate GPU b0_scratch ({} B)", max_chunk_b0)
                    })?;
                    let mut d_d_global = stream
                        .alloc_zeros::<i32>(max_chunk_d_global)
                        .with_context(|| {
                            format!(
                                "failed to allocate GPU d_global_scratch ({} i32s)",
                                max_chunk_d_global
                            )
                        })?;
                    let mut d_out_lambda = stream.alloc_zeros::<f64>(max_chunk_pairs)?;
                    let mut d_out_hamming = stream.alloc_zeros::<u32>(max_chunk_pairs)?;

                    let up_store = state.store.as_ref().context("store not uploaded")?;
                    let up_err = state.err.as_ref().context("err not uploaded")?;
                    let has_quals_i32: i32 = if up_store.has_quals { 1 } else { 0 };
                    let use_quals_i32: i32 = if use_quals { 1 } else { 0 };
                    let err_ncol_i32 = up_err.err_ncol as i32;

                    let mut homo_out = Vec::with_capacity(homo_slots.len());
                    for range in chunks {
                        let chunk_len = range.len();
                        let mut pair_centers = Vec::with_capacity(chunk_len);
                        let mut pair_targets = Vec::with_capacity(chunk_len);
                        let mut p_offsets = Vec::with_capacity(chunk_len);
                        let mut b0_offsets = Vec::with_capacity(chunk_len);
                        let mut d_global_offsets = Vec::with_capacity(chunk_len);

                        let mut total_p: usize = 0;
                        let mut total_b0: usize = 0;
                        let mut total_d_global: usize = 0;
                        let mut max_smem_diag: usize = 1;

                        for idx in range.clone() {
                            let (_, target) = homo_slots[idx];
                            let len2 = store.seq_lens[target];
                            let geom = &geoms[idx];
                            pair_centers.push(center as u32);
                            pair_targets.push(target as u32);
                            p_offsets.push(total_p as u64);
                            b0_offsets.push(total_b0 as u64);
                            d_global_offsets.push(total_d_global as u64);

                            total_p += (len1 + 1) * geom.band_w;
                            total_b0 += len2;
                            if geom.diag_stride <= EMU_SMEM_DIAG_LIMIT {
                                max_smem_diag = max_smem_diag.max(geom.diag_stride);
                            } else {
                                total_d_global += 3 * geom.diag_stride;
                            }
                        }

                        let d_centers = stream.clone_htod(&pair_centers)?;
                        let d_targets = stream.clone_htod(&pair_targets)?;
                        let d_p_offsets = stream.clone_htod(&p_offsets)?;
                        let d_b0_offsets = stream.clone_htod(&b0_offsets)?;
                        let d_d_global_offsets = stream.clone_htod(&d_global_offsets)?;

                        let n_pairs_u32 = chunk_len as u32;
                        let smem_bytes = (3 * max_smem_diag * std::mem::size_of::<i32>()) as u32;
                        let cfg = LaunchConfig {
                            grid_dim: (n_pairs_u32, 1, 1),
                            block_dim: (BLOCK_THREADS, 1, 1),
                            shared_mem_bytes: smem_bytes,
                        };

                        unsafe {
                            stream
                                .launch_builder(&state.fn_lambda)
                                .arg(&up_store.d_seqs)
                                .arg(&up_store.d_seq_offsets)
                                .arg(&up_store.d_seq_lens)
                                .arg(&up_store.d_quals)
                                .arg(&has_quals_i32)
                                .arg(&use_quals_i32)
                                .arg(&up_err.d_err)
                                .arg(&err_ncol_i32)
                                .arg(&d_centers)
                                .arg(&d_targets)
                                .arg(&n_pairs_u32)
                                .arg(&params.match_score)
                                .arg(&params.mismatch)
                                .arg(&params.gap_pen)
                                .arg(&params.homo_gap_pen)
                                .arg(&params.band_size)
                                .arg(&mut d_p_scratch)
                                .arg(&d_p_offsets)
                                .arg(&mut d_b0_scratch)
                                .arg(&d_b0_offsets)
                                .arg(&mut d_d_global)
                                .arg(&d_d_global_offsets)
                                .arg(&SMEM_DIAG_LIMIT)
                                .arg(&mut d_out_lambda)
                                .arg(&mut d_out_hamming)
                                .launch(cfg)
                        }
                        .map_err(|e| {
                            anyhow::anyhow!("CUDA launch homo_align_lambda_kernel failed: {:?}", e)
                        })?;

                        let host_lambda: Vec<f64> =
                            stream.clone_dtoh(&d_out_lambda.slice(0..chunk_len))?;
                        let host_hamming: Vec<u32> =
                            stream.clone_dtoh(&d_out_hamming.slice(0..chunk_len))?;

                        for k in 0..chunk_len {
                            homo_out.push((host_lambda[k], host_hamming[k]));
                        }
                    }

                    Ok(homo_out)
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
                let mut pair_bytes = Vec::with_capacity(homo_slots.len());
                let mut geoms = Vec::with_capacity(homo_slots.len());
                let out_bytes_per_bp = if store.has_quals { 8usize } else { 6usize };

                for &(_, ref_idx, query_idx) in homo_slots {
                    let s1 = store.seq(ref_idx);
                    let s2 = store.seq(query_idx);
                    Self::validate_bases("s1", s1)?;
                    Self::validate_bases("s2", s2)?;
                    let len1 = s1.len();
                    let len2 = s2.len();
                    let geom = BandGeom::new(len1, len2, params.band_size);
                    let p_bytes = (len1 + 1) * geom.band_w;
                    let d_bytes = if geom.diag_stride <= EMU_SMEM_DIAG_LIMIT {
                        0
                    } else {
                        3 * geom.diag_stride * std::mem::size_of::<i32>()
                    };
                    let map_bytes = len1 * out_bytes_per_bp;
                    pair_bytes.push(p_bytes + d_bytes + map_bytes);
                    geoms.push(geom);
                }

                let chunks = plan_chunks(&pair_bytes, self.scratch_budget_bytes);

                let mut max_chunk_pairs = 1usize;
                let mut max_chunk_p = 1usize;
                let mut max_chunk_d_global = 1usize;
                let mut max_chunk_map = 1usize;
                for range in &chunks {
                    let mut cp = 0usize;
                    let mut cd = 0usize;
                    let mut cm = 0usize;
                    for idx in range.clone() {
                        let (_, ref_idx, _) = homo_slots[idx];
                        let len1 = store.seq_lens[ref_idx];
                        let geom = &geoms[idx];
                        cp += (len1 + 1) * geom.band_w;
                        cm += len1;
                        if geom.diag_stride > EMU_SMEM_DIAG_LIMIT {
                            cd += 3 * geom.diag_stride;
                        }
                    }
                    max_chunk_pairs = max_chunk_pairs.max(range.len());
                    max_chunk_p = max_chunk_p.max(cp);
                    max_chunk_d_global = max_chunk_d_global.max(cd);
                    max_chunk_map = max_chunk_map.max(cm);
                }

                let mut state = self
                    .state
                    .lock()
                    .map_err(|_| anyhow::anyhow!("CudaBackend mutex poisoned"))?;
                Self::ensure_store(&mut state, store)?;

                let stream = state.stream.clone();
                let mut d_p_scratch = stream.alloc_zeros::<u8>(max_chunk_p).with_context(|| {
                    format!(
                        "failed to allocate GPU p_scratch ({} B; budget {:.2} MiB)",
                        max_chunk_p,
                        self.scratch_budget_bytes as f64 / (1024.0 * 1024.0)
                    )
                })?;
                let mut d_d_global = stream.alloc_zeros::<i32>(max_chunk_d_global)?;
                let mut d_out_map = stream.alloc_zeros::<u16>(max_chunk_map)?;
                let mut d_out_pos = stream.alloc_zeros::<u16>(max_chunk_map)?;
                let mut d_out_nt0 = stream.alloc_zeros::<u8>(max_chunk_map)?;
                let mut d_out_nt1 = stream.alloc_zeros::<u8>(max_chunk_map)?;
                let mut d_out_q0 =
                    stream.alloc_zeros::<u8>(if store.has_quals { max_chunk_map } else { 1 })?;
                let mut d_out_q1 =
                    stream.alloc_zeros::<u8>(if store.has_quals { max_chunk_map } else { 1 })?;
                let mut d_out_nsubs = stream.alloc_zeros::<u32>(max_chunk_pairs)?;

                let up_store = state.store.as_ref().context("store not uploaded")?;
                let has_quals_i32: i32 = if up_store.has_quals { 1 } else { 0 };

                let mut homo_subs = Vec::with_capacity(homo_slots.len());
                for range in chunks {
                    let chunk_len = range.len();
                    let mut pair_refs = Vec::with_capacity(chunk_len);
                    let mut pair_queries = Vec::with_capacity(chunk_len);
                    let mut p_offsets = Vec::with_capacity(chunk_len);
                    let mut d_global_offsets = Vec::with_capacity(chunk_len);
                    let mut map_offsets = Vec::with_capacity(chunk_len);

                    let mut total_p: usize = 0;
                    let mut total_d_global: usize = 0;
                    let mut total_map: usize = 0;
                    let mut max_smem_diag: usize = 1;

                    for idx in range.clone() {
                        let (_, ref_idx, query_idx) = homo_slots[idx];
                        let len1 = store.seq_lens[ref_idx];
                        let geom = &geoms[idx];
                        pair_refs.push(ref_idx as u32);
                        pair_queries.push(query_idx as u32);
                        p_offsets.push(total_p as u64);
                        d_global_offsets.push(total_d_global as u64);
                        map_offsets.push(total_map as u64);

                        total_p += (len1 + 1) * geom.band_w;
                        total_map += len1;
                        if geom.diag_stride <= EMU_SMEM_DIAG_LIMIT {
                            max_smem_diag = max_smem_diag.max(geom.diag_stride);
                        } else {
                            total_d_global += 3 * geom.diag_stride;
                        }
                    }

                    let d_refs = stream.clone_htod(&pair_refs)?;
                    let d_queries = stream.clone_htod(&pair_queries)?;
                    let d_p_offsets = stream.clone_htod(&p_offsets)?;
                    let d_d_global_offsets = stream.clone_htod(&d_global_offsets)?;
                    let d_map_offsets = stream.clone_htod(&map_offsets)?;

                    let n_pairs_u32 = chunk_len as u32;
                    let smem_bytes = (3 * max_smem_diag * std::mem::size_of::<i32>()) as u32;
                    let cfg = LaunchConfig {
                        grid_dim: (n_pairs_u32, 1, 1),
                        block_dim: (BLOCK_THREADS, 1, 1),
                        shared_mem_bytes: smem_bytes,
                    };

                    unsafe {
                        stream
                            .launch_builder(&state.fn_subs)
                            .arg(&up_store.d_seqs)
                            .arg(&up_store.d_seq_offsets)
                            .arg(&up_store.d_seq_lens)
                            .arg(&up_store.d_quals)
                            .arg(&has_quals_i32)
                            .arg(&d_refs)
                            .arg(&d_queries)
                            .arg(&n_pairs_u32)
                            .arg(&params.match_score)
                            .arg(&params.mismatch)
                            .arg(&params.gap_pen)
                            .arg(&params.homo_gap_pen)
                            .arg(&params.band_size)
                            .arg(&mut d_p_scratch)
                            .arg(&d_p_offsets)
                            .arg(&mut d_d_global)
                            .arg(&d_d_global_offsets)
                            .arg(&SMEM_DIAG_LIMIT)
                            .arg(&d_map_offsets)
                            .arg(&mut d_out_map)
                            .arg(&mut d_out_pos)
                            .arg(&mut d_out_nt0)
                            .arg(&mut d_out_nt1)
                            .arg(&mut d_out_q0)
                            .arg(&mut d_out_q1)
                            .arg(&mut d_out_nsubs)
                            .launch(cfg)
                    }
                    .map_err(|e| {
                        anyhow::anyhow!("CUDA launch homo_align_subs_kernel failed: {:?}", e)
                    })?;

                    let map_copy_len = total_map.max(1);
                    let host_map: Vec<u16> =
                        stream.clone_dtoh(&d_out_map.slice(0..map_copy_len))?;
                    let host_pos: Vec<u16> =
                        stream.clone_dtoh(&d_out_pos.slice(0..map_copy_len))?;
                    let host_nt0: Vec<u8> =
                        stream.clone_dtoh(&d_out_nt0.slice(0..map_copy_len))?;
                    let host_nt1: Vec<u8> =
                        stream.clone_dtoh(&d_out_nt1.slice(0..map_copy_len))?;
                    let host_q0: Vec<u8> = if store.has_quals {
                        stream.clone_dtoh(&d_out_q0.slice(0..map_copy_len))?
                    } else {
                        Vec::new()
                    };
                    let host_q1: Vec<u8> = if store.has_quals {
                        stream.clone_dtoh(&d_out_q1.slice(0..map_copy_len))?
                    } else {
                        Vec::new()
                    };
                    let host_nsubs: Vec<u32> =
                        stream.clone_dtoh(&d_out_nsubs.slice(0..chunk_len))?;

                    for (k, &(_, ref_idx, _)) in homo_slots[range].iter().enumerate() {
                        let len0 = store.seq_lens[ref_idx];
                        let off = map_offsets[k] as usize;
                        let nsubs = host_nsubs[k] as usize;
                        homo_subs.push(Sub {
                            nsubs,
                            len0,
                            map: host_map[off..off + len0].to_vec(),
                            pos: host_pos[off..off + nsubs].to_vec(),
                            nt0: host_nt0[off..off + nsubs].to_vec(),
                            nt1: host_nt1[off..off + nsubs].to_vec(),
                            q0: if store.has_quals {
                                Some(host_q0[off..off + nsubs].to_vec())
                            } else {
                                None
                            },
                            q1: if store.has_quals {
                                Some(host_q1[off..off + nsubs].to_vec())
                            } else {
                                None
                            },
                        });
                    }
                }

                Ok(homo_subs)
            })
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use dada2_core::containers::Raw;
        use dada2_core::soa::CpuBackend;

        fn make_test_err(diag: f64) -> Vec<f64> {
            let mut err = vec![0.001_f64; 16 * 41];
            for b in 0..4 {
                for q in 0..41 {
                    err[(b * 4 + b) * 41 + q] = diag;
                }
            }
            err
        }

        fn make_synthetic_homo_seq(len: usize, variant: usize) -> Vec<u8> {
            let motifs: [&[u8]; 4] = [b"AAAACGT", b"CCCCGTA", b"GGGGATC", b"TTTTACG"];
            let mut s = Vec::with_capacity(len + 16);
            let mut idx = 0usize;
            while s.len() < len {
                s.extend_from_slice(motifs[(idx + variant) % 4]);
                if variant == 1 && idx % 40 == 7 {
                    let last = s.len() - 1;
                    s[last] = if s[last] == b'A' { b'G' } else { b'A' };
                }
                if variant == 1 && idx % 65 == 13 {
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
        fn ptx_selection_and_unsupported_arch() {
            assert!(select_ptx_for_cc(6, 1).is_err());
            assert_eq!(select_ptx_for_cc(7, 0).unwrap().0, "sm_70");
            assert_eq!(select_ptx_for_cc(7, 5).unwrap().0, "sm_75");
            assert_eq!(select_ptx_for_cc(8, 0).unwrap().0, "sm_80");
            assert_eq!(select_ptx_for_cc(8, 6).unwrap().0, "sm_86");
            assert_eq!(select_ptx_for_cc(8, 7).unwrap().0, "sm_86");
            assert_eq!(select_ptx_for_cc(8, 9).unwrap().0, "sm_89");
            assert_eq!(select_ptx_for_cc(9, 0).unwrap().0, "compute_80");
            assert_eq!(select_ptx_for_cc(10, 0).unwrap().0, "compute_80");
        }

        #[test]
        fn chunk_planner_respects_budget_and_runs_oversized_pair_alone() {
            let chunks = plan_chunks(&[400, 400, 400, 1500, 200, 300], 1000);
            assert_eq!(chunks, vec![0..2, 2..3, 3..4, 4..6]);
        }

        #[test]
        fn gpu_diag_stride_gt_4000_and_mixed_batch_vs_cpu() {
            let gpu = match CudaBackend::new(0) {
                Ok(b) => b,
                Err(_) => return, // Skip gracefully when no GPU is present
            };
            let cpu = CpuBackend::new(1);
            let err_data = make_test_err(0.997);
            let err = ErrMatrix::new(&err_data, 41);

            // 1. band_size = -1 with ~4100 bp synthetic sequences (diag_stride > 4000)
            let s0 = make_synthetic_homo_seq(4100, 0);
            let s1 = make_synthetic_homo_seq(4120, 1);
            let r0 = Raw::new(&s0, Some(&vec![32.0; s0.len()]), 200, false).unwrap();
            let r1 = Raw::new(&s1, Some(&vec![28.0; s1.len()]), 40, false).unwrap();
            let store = SeqStore::from_raws(&[r0, r1]);
            let params_unbanded = CompareParams {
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
            let rc = cpu
                .compare_batch(&store, 0, &[0, 1], &params_unbanded, &err, true)
                .unwrap();
            let rg = gpu
                .compare_batch(&store, 0, &[0, 1], &params_unbanded, &err, true)
                .unwrap();
            for (pc, pg) in rc.iter().zip(rg.iter()) {
                assert_eq!(pc.lambda.to_bits(), pg.lambda.to_bits());
                assert_eq!(pc.hamming, pg.hamming);
                assert_eq!(pc.path, pg.path);
            }
            assert_eq!(
                cpu.subs_batch(&store, &[(0, 1), (1, 0)], &params_unbanded)
                    .unwrap(),
                gpu.subs_batch(&store, &[(0, 1), (1, 0)], &params_unbanded)
                    .unwrap()
            );

            // 2. Mixed batch (small diag_stride <= 4000 + large diag_stride > 4000)
            let m0 = make_synthetic_homo_seq(120, 0);
            let m1 = make_synthetic_homo_seq(120, 1);
            let m2 = make_synthetic_homo_seq(8200, 0);
            let m3 = make_synthetic_homo_seq(135, 2);
            let m_store = SeqStore::from_raws(&[
                Raw::new(&m0, Some(&vec![32.0; m0.len()]), 500, false).unwrap(),
                Raw::new(&m1, Some(&vec![30.0; m1.len()]), 100, false).unwrap(),
                Raw::new(&m2, Some(&vec![25.0; m2.len()]), 50, false).unwrap(),
                Raw::new(&m3, Some(&vec![28.0; m3.len()]), 25, false).unwrap(),
            ]);
            let params_banded = CompareParams {
                band_size: 16,
                ..params_unbanded
            };
            let rc_m = cpu
                .compare_batch(&m_store, 0, &[1, 2, 3], &params_banded, &err, true)
                .unwrap();
            let rg_m = gpu
                .compare_batch(&m_store, 0, &[1, 2, 3], &params_banded, &err, true)
                .unwrap();
            for (pc, pg) in rc_m.iter().zip(rg_m.iter()) {
                assert_eq!(pc.lambda.to_bits(), pg.lambda.to_bits());
                assert_eq!(pc.hamming, pg.hamming);
                assert_eq!(pc.path, pg.path);
            }
            assert_eq!(
                cpu.subs_batch(&m_store, &[(0, 1), (0, 2), (0, 3)], &params_banded)
                    .unwrap(),
                gpu.subs_batch(&m_store, &[(0, 1), (0, 2), (0, 3)], &params_banded)
                    .unwrap()
            );
        }

        #[test]
        fn gpu_aba_store_and_err_cache_and_chunked_budget() {
            // Use tiny 1 MiB budget to exercise chunking path if GPU is available
            let gpu = match CudaBackend::with_scratch_budget_mb(0, 1) {
                Ok(b) => b,
                Err(_) => return, // Skip gracefully when no GPU is present
            };
            let cpu = CpuBackend::new(1);
            let err_a_data = make_test_err(0.997);
            let err_a = ErrMatrix::new(&err_a_data, 41);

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

            // Store A
            let sa0 = make_synthetic_homo_seq(200, 0);
            let sa1 = make_synthetic_homo_seq(200, 1);
            let store_a = SeqStore::from_raws(&[
                Raw::new(&sa0, Some(&vec![35.0; sa0.len()]), 100, false).unwrap(),
                Raw::new(&sa1, Some(&vec![30.0; sa1.len()]), 20, false).unwrap(),
            ]);
            let ra_cpu = cpu
                .compare_batch(&store_a, 0, &[0, 1], &params, &err_a, true)
                .unwrap();
            let ra_gpu = gpu
                .compare_batch(&store_a, 0, &[0, 1], &params, &err_a, true)
                .unwrap();
            assert_eq!(ra_cpu[1].lambda.to_bits(), ra_gpu[1].lambda.to_bits());
            drop(store_a);

            // Store B with exact same sizes (possible heap pointer reuse) but different sequences/quals
            let sb0 = make_synthetic_homo_seq(200, 2);
            let sb1 = make_synthetic_homo_seq(200, 0);
            let store_b = SeqStore::from_raws(&[
                Raw::new(&sb0, Some(&vec![20.0; sb0.len()]), 100, false).unwrap(),
                Raw::new(&sb1, Some(&vec![22.0; sb1.len()]), 20, false).unwrap(),
            ]);
            let err_b_data = make_test_err(0.95);
            let err_b = ErrMatrix::new(&err_b_data, 41);

            let rb_cpu = cpu
                .compare_batch(&store_b, 0, &[0, 1], &params, &err_b, true)
                .unwrap();
            let rb_gpu = gpu
                .compare_batch(&store_b, 0, &[0, 1], &params, &err_b, true)
                .unwrap();
            for (pc, pg) in rb_cpu.iter().zip(rb_gpu.iter()) {
                assert_eq!(pc.lambda.to_bits(), pg.lambda.to_bits());
                assert_eq!(pc.hamming, pg.hamming);
            }
        }
    }
}

#[cfg(feature = "cuda")]
pub use cuda_impl::CudaBackend;
