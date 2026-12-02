use anyhow::{Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use dada2_core::dada::{
    match_priors, read_err_tsv, read_priors_file, run_dada_from_derep_with_backend_and_stats,
    write_dada_tsv, DadaOpts, DadaStats,
};
use dada2_core::derep::{derep_fastq, write_derep_tsv};
use dada2_core::gpu_emu::EmuBackend;
use dada2_core::soa::CpuBackend;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, ValueEnum)]
enum BackendChoice {
    #[default]
    Cpu,
    Emu,
    #[cfg(feature = "cuda")]
    Cuda,
}

#[derive(Parser)]
#[command(name = "dada2-gpu", version, about = "DADA2 denoising in Rust (CPU/GPU)")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Dereplicate a FASTQ file (plain or .gz) and write TSV outputs
    Derep {
        /// Input FASTQ file (plain or .fastq.gz)
        fastq: PathBuf,
        /// Output directory for derep_uniques.tsv, derep_quals.tsv, derep_map.tsv
        #[arg(long)]
        out: PathBuf,
    },
    /// Denoise a FASTQ file using DADA2 algorithm and write TSV outputs
    Dada {
        /// Input FASTQ file (plain or .fastq.gz)
        #[arg(long)]
        fastq: PathBuf,
        /// Input 16xN error matrix TSV (err_in.tsv)
        #[arg(long)]
        err: PathBuf,
        /// Input DADA options JSON (opts.json)
        #[arg(long)]
        opts: PathBuf,
        /// Output directory for denoised.tsv, clustering.tsv, birth_subs.tsv, map.tsv, pval.tsv, trans.tsv, clusterquals.tsv
        #[arg(long)]
        out: PathBuf,
        /// Optional prior sequences file (FASTA or one sequence per line)
        #[arg(long)]
        priors: Option<PathBuf>,
        /// Number of threads for CPU backend (default: 1)
        #[arg(long, default_value_t = 1)]
        threads: usize,
        /// Execution backend
        #[arg(long, value_enum, default_value_t = BackendChoice::Cpu)]
        backend: BackendChoice,
        /// GPU scratch memory budget in MiB (default: 1024, or DADA2_GPU_SCRATCH_MB)
        #[cfg(feature = "cuda")]
        #[arg(long)]
        gpu_scratch_mb: Option<usize>,
        /// Write run statistics (counts, DP cells, wall times, GPU device) as JSON
        #[arg(long)]
        stats_json: Option<PathBuf>,
        /// Print profiling summary to stderr
        #[cfg(feature = "profiling")]
        #[arg(long)]
        profile: bool,
    },
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[allow(clippy::too_many_arguments)]
fn format_stats_json(
    backend: BackendChoice,
    threads: usize,
    stats: &DadaStats,
    derep_sec: f64,
    output_sec: f64,
    total_sec: f64,
    gpu_device: Option<&str>,
) -> String {
    let backend_str = match backend {
        BackendChoice::Cpu => "cpu",
        BackendChoice::Emu => "emu",
        #[cfg(feature = "cuda")]
        BackendChoice::Cuda => "cuda",
    };
    let gpu_device_json = match gpu_device {
        Some(name) => json_escape(name),
        None => "null".to_string(),
    };
    format!(
        "{{\n\
  \"backend\": \"{backend_str}\",\n\
  \"threads\": {threads},\n\
  \"nraw\": {nraw},\n\
  \"total_reads\": {total_reads},\n\
  \"nclust\": {nclust},\n\
  \"rounds\": {rounds},\n\
  \"pairs_per_path\": {{\n\
    \"kmer_filtered\": {kmer},\n\
    \"gapless\": {gapless},\n\
    \"vectorized\": {vec},\n\
    \"homo\": {homo},\n\
    \"endsfree\": {endsfree}\n\
  }},\n\
  \"est_dp_cells_round1\": {est_cells},\n\
  \"actual_dp_cells\": {actual_cells},\n\
  \"wall_times_sec\": {{\n\
    \"derep\": {derep_sec:.6},\n\
    \"clustering\": {clust_sec:.6},\n\
    \"final_subs\": {final_sec:.6},\n\
    \"output\": {output_sec:.6},\n\
    \"total\": {total_sec:.6}\n\
  }},\n\
  \"gpu_device\": {gpu_device_json}\n\
}}\n",
        nraw = stats.nraw,
        total_reads = stats.total_reads,
        nclust = stats.nclust,
        rounds = stats.rounds,
        kmer = stats.pairs_per_path.kmer_filtered,
        gapless = stats.pairs_per_path.gapless,
        vec = stats.pairs_per_path.vectorized,
        homo = stats.pairs_per_path.homo,
        endsfree = stats.pairs_per_path.endsfree,
        est_cells = stats.est_dp_cells_round1,
        actual_cells = stats.actual_dp_cells,
        clust_sec = stats.clustering_sec,
        final_sec = stats.final_subs_sec,
    )
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Derep { fastq, out } => {
            let res = derep_fastq(&fastq)?;
            write_derep_tsv(&res, &out)?;
        }
        Commands::Dada {
            fastq,
            err,
            opts,
            out,
            priors,
            threads,
            backend,
            #[cfg(feature = "cuda")]
            gpu_scratch_mb,
            stats_json,
            #[cfg(feature = "profiling")]
            profile,
        } => {
            let t_total = Instant::now();
            let t_derep = Instant::now();
            let derep = derep_fastq(&fastq)?;
            let derep_sec = t_derep.elapsed().as_secs_f64();

            let (err_mat, ncol) = read_err_tsv(&err)?;
            let dada_opts = DadaOpts::from_json_file(&opts)?;
            let prior_flags = match priors {
                Some(p) => {
                    let prior_seqs = read_priors_file(&p)?;
                    match_priors(&derep, &prior_seqs)
                }
                None => vec![false; derep.uniques.len()],
            };
            #[cfg(feature = "profiling")]
            if profile {
                dada2_core::profile::reset_profile();
            }
            let mut stats = DadaStats::default();
            #[cfg(feature = "cuda")]
            let mut gpu_device: Option<String> = None;
            #[cfg(not(feature = "cuda"))]
            let gpu_device: Option<String> = None;
            let res = match backend {
                BackendChoice::Cpu => {
                    let b = CpuBackend::new(threads);
                    run_dada_from_derep_with_backend_and_stats(
                        &derep,
                        &err_mat,
                        ncol,
                        &dada_opts,
                        &prior_flags,
                        &b,
                        &mut stats,
                    )?
                }
                BackendChoice::Emu => {
                    let b = EmuBackend::with_threads(threads);
                    run_dada_from_derep_with_backend_and_stats(
                        &derep,
                        &err_mat,
                        ncol,
                        &dada_opts,
                        &prior_flags,
                        &b,
                        &mut stats,
                    )?
                }
                #[cfg(feature = "cuda")]
                BackendChoice::Cuda => {
                    let b = dada2_cuda::CudaBackend::with_options(0, gpu_scratch_mb, threads)?;
                    gpu_device = Some(b.device_name().to_string());
                    run_dada_from_derep_with_backend_and_stats(
                        &derep,
                        &err_mat,
                        ncol,
                        &dada_opts,
                        &prior_flags,
                        &b,
                        &mut stats,
                    )?
                }
            };
            #[cfg(feature = "profiling")]
            if profile {
                let pstats = dada2_core::profile::take_profile();
                dada2_core::profile::print_profile_stderr(&pstats);
            }
            let t_out = Instant::now();
            write_dada_tsv(&res, &out)?;
            let output_sec = t_out.elapsed().as_secs_f64();
            let total_sec = t_total.elapsed().as_secs_f64();

            if let Some(stats_path) = stats_json {
                if let Some(parent) = stats_path.parent() {
                    if !parent.as_os_str().is_empty() {
                        fs::create_dir_all(parent).with_context(|| {
                            format!("failed to create stats parent dir: {}", parent.display())
                        })?;
                    }
                }
                let json = format_stats_json(
                    backend,
                    threads,
                    &stats,
                    derep_sec,
                    output_sec,
                    total_sec,
                    gpu_device.as_deref(),
                );
                fs::write(&stats_path, json).with_context(|| {
                    format!("failed to write stats JSON: {}", stats_path.display())
                })?;
            }
        }
    }
    Ok(())
}
