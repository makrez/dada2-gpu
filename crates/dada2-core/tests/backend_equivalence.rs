use std::path::Path;

use dada2_core::cluster::CompareParams;
use dada2_core::containers::Raw;
use dada2_core::dada::{
    match_priors, parse_priors_from_json_file, read_err_tsv, run_dada_from_derep_with_backend,
    DadaOpts,
};
use dada2_core::derep::derep_fastq;
use dada2_core::gpu_emu::EmuBackend;
use dada2_core::lambda::pad_err_matrix;
use dada2_core::soa::{CompareBackend, CpuBackend, CpuPathMode, ErrMatrix, SeqStore};

const SAMPLES: &[&str] = &[
    "ctr_EB",
    "ctr_MM",
    "ctr_msa_3001",
    "ctr_zymo_com",
    "ctr_zymo_log",
    "18S_mock_sample",
    "18S_sample1",
    "18S_sample2",
    "ctrl_1010",
    "ctrl2_1010",
];

#[test]
fn cpu_backend_fused_vs_legacy_bitwise_identical_on_all_baseline_samples() {
    let baseline_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("tests/baseline");

    let fused = CpuBackend::with_mode(1, CpuPathMode::Fused);
    let legacy = CpuBackend::with_mode(1, CpuPathMode::Legacy);

    for &sample in SAMPLES {
        let s_dir = baseline_root.join(sample);
        let derep = derep_fastq(&s_dir.join("filtered.fastq.gz")).unwrap();
        let (err_mat, ncol) = read_err_tsv(&s_dir.join("err_in.tsv")).unwrap();
        let opts = DadaOpts::from_json_file(&s_dir.join("opts.json")).unwrap();
        let nopts = opts.normalize().unwrap();
        let priors = vec![false; derep.uniques.len()];

        // 1. Direct compare_batch equivalence on all (center=0, target) pairs
        let qmax = derep
            .uniques
            .iter()
            .flat_map(|u| u.quals.iter().copied())
            .fold(0.0_f64, f64::max)
            .ceil() as usize;
        let (err_padded, err_ncol) = pad_err_matrix(&err_mat, ncol, qmax).unwrap();
        let err = ErrMatrix::new(&err_padded, err_ncol);

        let raws: Vec<Raw> = derep
            .uniques
            .iter()
            .zip(priors.iter())
            .map(|(u, &prior)| {
                Raw::new(&u.sequence, Some(u.quals.as_slice()), u.abundance as u32, prior).unwrap()
            })
            .collect();
        let store = SeqStore::from_raws(&raws);
        let targets: Vec<usize> = (0..store.len()).collect();
        let params = CompareParams {
            match_score: nopts.match_score,
            mismatch: nopts.mismatch,
            gap_pen: nopts.gap_penalty,
            homo_gap_pen: nopts.homo_gap_penalty,
            use_kmers: nopts.use_kmers,
            kdist_cutoff: nopts.kdist_cutoff,
            band_size: nopts.band_size,
            vectorized_alignment: nopts.vectorized_alignment,
            sse: nopts.sse,
            gapless: nopts.gapless,
            greedy: nopts.greedy,
        };

        let res_fused = fused
            .compare_batch(&store, 0, &targets, &params, &err, true)
            .unwrap();
        let res_legacy = legacy
            .compare_batch(&store, 0, &targets, &params, &err, true)
            .unwrap();
        assert_eq!(res_fused.len(), res_legacy.len(), "sample {}", sample);
        for (idx, (pf, pl)) in res_fused.iter().zip(res_legacy.iter()).enumerate() {
            assert_eq!(
                pf.lambda.to_bits(),
                pl.lambda.to_bits(),
                "lambda bits mismatch in {} pair {}",
                sample,
                idx
            );
            assert_eq!(
                pf.hamming, pl.hamming,
                "hamming mismatch in {} pair {}",
                sample, idx
            );
            assert_eq!(pf.path, pl.path, "path mismatch in {} pair {}", sample, idx);
        }

        // 2. End-to-end dada() equivalence (Fused vs Legacy)
        let out_fused =
            run_dada_from_derep_with_backend(&derep, &err_mat, ncol, &opts, &priors, &fused)
                .unwrap();
        let out_legacy =
            run_dada_from_derep_with_backend(&derep, &err_mat, ncol, &opts, &priors, &legacy)
                .unwrap();

        assert_eq!(out_fused.denoised, out_legacy.denoised, "{}", sample);
        assert_eq!(out_fused.map, out_legacy.map, "{}", sample);
        assert_eq!(out_fused.trans, out_legacy.trans, "{}", sample);
        assert_eq!(
            out_fused.pval.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            out_legacy
                .pval
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "{}",
            sample
        );
        assert_eq!(
            out_fused.clustering.len(),
            out_legacy.clustering.len(),
            "{}",
            sample
        );
        assert_eq!(
            out_fused.birth_subs.len(),
            out_legacy.birth_subs.len(),
            "{}",
            sample
        );
    }
}

#[test]
fn emu_backend_vs_cpu_backend_bitwise_identical_on_baseline_and_opts() {
    let tests_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("tests");
    let baseline_root = tests_root.join("baseline");
    let opts_root = tests_root.join("baseline_opts");

    let cpu = CpuBackend::with_mode(1, CpuPathMode::Fused);
    let emu = EmuBackend::new();

    // 1. All baseline samples: compare_batch (center 0 + several centers) + end-to-end dada()
    for &sample in SAMPLES {
        let s_dir = baseline_root.join(sample);
        let derep = derep_fastq(&s_dir.join("filtered.fastq.gz")).unwrap();
        let (err_mat, ncol) = read_err_tsv(&s_dir.join("err_in.tsv")).unwrap();
        let opts = DadaOpts::from_json_file(&s_dir.join("opts.json")).unwrap();
        let nopts = opts.normalize().unwrap();
        let priors = vec![false; derep.uniques.len()];

        let qmax = derep
            .uniques
            .iter()
            .flat_map(|u| u.quals.iter().copied())
            .fold(0.0_f64, f64::max)
            .ceil() as usize;
        let (err_padded, err_ncol) = pad_err_matrix(&err_mat, ncol, qmax).unwrap();
        let err = ErrMatrix::new(&err_padded, err_ncol);

        let raws: Vec<Raw> = derep
            .uniques
            .iter()
            .zip(priors.iter())
            .map(|(u, &prior)| {
                Raw::new(&u.sequence, Some(u.quals.as_slice()), u.abundance as u32, prior).unwrap()
            })
            .collect();
        let store = SeqStore::from_raws(&raws);
        let targets: Vec<usize> = (0..store.len()).collect();
        let params = CompareParams {
            match_score: nopts.match_score,
            mismatch: nopts.mismatch,
            gap_pen: nopts.gap_penalty,
            homo_gap_pen: nopts.homo_gap_penalty,
            use_kmers: nopts.use_kmers,
            kdist_cutoff: nopts.kdist_cutoff,
            band_size: nopts.band_size,
            vectorized_alignment: nopts.vectorized_alignment,
            sse: nopts.sse,
            gapless: nopts.gapless,
            greedy: nopts.greedy,
        };

        let n = store.len();
        let mut centers = vec![0usize];
        for c in [1, n / 4, n / 2, n.saturating_sub(1)] {
            if c < n && !centers.contains(&c) {
                centers.push(c);
            }
        }
        for center in centers {
            let res_cpu = cpu
                .compare_batch(&store, center, &targets, &params, &err, true)
                .unwrap();
            let res_emu = emu
                .compare_batch(&store, center, &targets, &params, &err, true)
                .unwrap();
            assert_eq!(res_cpu.len(), res_emu.len(), "sample {} center {}", sample, center);
            for (idx, (pc, pe)) in res_cpu.iter().zip(res_emu.iter()).enumerate() {
                assert_eq!(
                    pc.lambda.to_bits(),
                    pe.lambda.to_bits(),
                    "lambda bits mismatch in {} center {} pair {}",
                    sample,
                    center,
                    idx
                );
                assert_eq!(
                    pc.hamming, pe.hamming,
                    "hamming mismatch in {} center {} pair {}",
                    sample, center, idx
                );
                assert_eq!(
                    pc.path, pe.path,
                    "path mismatch in {} center {} pair {}",
                    sample, center, idx
                );
            }
        }

        let out_cpu =
            run_dada_from_derep_with_backend(&derep, &err_mat, ncol, &opts, &priors, &cpu).unwrap();
        let out_emu =
            run_dada_from_derep_with_backend(&derep, &err_mat, ncol, &opts, &priors, &emu).unwrap();

        assert_eq!(out_cpu.denoised, out_emu.denoised, "{}", sample);
        assert_eq!(out_cpu.map, out_emu.map, "{}", sample);
        assert_eq!(out_cpu.trans, out_emu.trans, "{}", sample);
        assert_eq!(
            out_cpu.pval.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            out_emu.pval.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "{}",
            sample
        );
        assert_eq!(out_cpu.clustering.len(), out_emu.clustering.len(), "{}", sample);
        assert_eq!(out_cpu.birth_subs, out_emu.birth_subs, "{}", sample);
    }

    // 2. baseline_opts cases where homopolymer aligner applies
    let mut opt_dirs: Vec<_> = std::fs::read_dir(&opts_root)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.is_dir() && p.join("opts.json").exists())
        .collect();
    opt_dirs.sort();
    assert!(!opt_dirs.is_empty(), "expected baseline_opts cases");

    let mut homo_cases_checked = 0usize;
    for case_dir in opt_dirs {
        let case_name = case_dir.file_name().unwrap().to_string_lossy().to_string();
        let opts_path = case_dir.join("opts.json");
        let opts = DadaOpts::from_json_file(&opts_path).unwrap();
        let nopts = opts.normalize().unwrap();
        if nopts.vectorized_alignment
            || nopts.homo_gap_penalty == nopts.gap_penalty
            || nopts.homo_gap_penalty > 0
            || nopts.band_size == 0
        {
            continue;
        }
        homo_cases_checked += 1;
        let derep = derep_fastq(&case_dir.join("filtered.fastq.gz")).unwrap();
        let (err_mat, ncol) = read_err_tsv(&case_dir.join("err_in.tsv")).unwrap();
        let prior_seqs = parse_priors_from_json_file(&opts_path).unwrap();
        let priors = if prior_seqs.is_empty() {
            vec![false; derep.uniques.len()]
        } else {
            match_priors(&derep, &prior_seqs)
        };

        let out_cpu =
            run_dada_from_derep_with_backend(&derep, &err_mat, ncol, &opts, &priors, &cpu).unwrap();
        let out_emu =
            run_dada_from_derep_with_backend(&derep, &err_mat, ncol, &opts, &priors, &emu).unwrap();

        assert_eq!(out_cpu.denoised, out_emu.denoised, "opts {}", case_name);
        assert_eq!(out_cpu.map, out_emu.map, "opts {}", case_name);
        assert_eq!(out_cpu.trans, out_emu.trans, "opts {}", case_name);
        assert_eq!(
            out_cpu.pval.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            out_emu.pval.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "opts {}",
            case_name
        );
        assert_eq!(out_cpu.clustering.len(), out_emu.clustering.len(), "opts {}", case_name);
        assert_eq!(out_cpu.birth_subs, out_emu.birth_subs, "opts {}", case_name);
    }
    assert!(homo_cases_checked > 0, "expected at least one homo baseline_opts case");
}
