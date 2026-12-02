# Running `dada2-gpu` Validation on an HPC SLURM GPU Node

This validation suite runs on **tiny test data already included in the repository** (`tests/baseline/` and `tests/baseline_opts/` — no large datasets or external downloads required).

**No CUDA toolkit, conda, or module is needed:** prebuilt PTX kernels (`crates/dada2-cuda/ptx/`, including `sm_89` for NVIDIA L40S) are embedded automatically when `nvcc` is absent or `< 11.8`, and `cudarc` loads `libcuda.so` dynamically from the host GPU driver at runtime (requires driver CUDA >= 12.6).

## 1. Sync the Repository to the HPC Cluster

Either `git clone`/`git pull` on the cluster, or `rsync` from your local checkout (excluding `target/`, `logs/`, and `results_gpu/`):

```bash
rsync -av --exclude='target/' --exclude='logs/' --exclude='results_gpu/' \
  /home/mk/Repositories/dada2-gpu/ <user>@<hpc-login>:<remote-path>/dada2-gpu/
```

## 2. Verify Rust (`cargo`) is Available

On the cluster login node:

```bash
cargo --version
```

(If `cargo` is not on your default `PATH`, `scripts/gpu/slurm_gpu_validation.sbatch` also checks `$HOME/.cargo/env`.)

## 3. Run the Validation

The SLURM headers in `scripts/gpu/slurm_gpu_validation.sbatch` are pre-configured for `pgputest` / NVIDIA L40S (`--partition=pgputest`, `--gres=gpu:nvidia_l40s:1`, `--cpus-per-task=20`, `--mem=40G`, `--time=04:00:00`). Uncomment `# #SBATCH --account=<ACCOUNT>` if your cluster requires a billing account.

### Option (a): Batch submission (`sbatch`)

```bash
cd <remote-path>/dada2-gpu
mkdir -p logs && sbatch scripts/gpu/slurm_gpu_validation.sbatch
```

### Option (b): Interactive session (`srun --pty`)

```bash
srun -p pgputest --gres=gpu:nvidia_l40s:1 --cpus-per-task=20 --mem=40G --time=4:00:00 --pty bash
cd <remote-path>/dada2-gpu && bash scripts/gpu/slurm_gpu_validation.sbatch
```

## 4. What to Send Back

Once the job finishes, send back:
1. `logs/dada2gpu-val_<jobid>.out` (for `sbatch` runs)
2. `results_gpu/<jobid>/` (contains `env_and_gpu.txt`, `tree_checksum.sha256`, `validation.log`, and `timing_and_summary.txt`)
