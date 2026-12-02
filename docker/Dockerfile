# syntax=docker/dockerfile:1
#
# Multi-stage image for the dada2-gpu Rust CLI + the R wrapper (denoise_gpu.R).
#
# Both stages deliberately use the exact R/dada2 base image the pipeline runs on,
# so that:
#   * R/dada2 behaviour and the written .dada.rds match the CPU arm, and
#   * the builder's glibc/sysroot matches the runtime's (the binary only needs
#     glibc + libgcc_s, both present in the final stage).
#
# No CUDA toolkit is installed or required: the CUDA backend dlopens libcuda.so.1
# from the host driver at runtime and the PTX is embedded in the binary (copied
# from crates/dada2-cuda/ptx/ via DADA2_CUDA_USE_PREBUILT_PTX=1).

# ---------------------------------------------------------------------------
# Stage 1: builder
# ---------------------------------------------------------------------------
FROM quay.io/biocontainers/bioconductor-dada2:1.38.0--r45ha27e39d_0 AS builder

# This base image ships R + a conda toolchain (x86_64-conda-linux-gnu-gcc/ld)
# under /usr/local, but the conda/mamba package manager itself has been
# stripped, so `conda install rust` is not available. We therefore bootstrap
# micromamba to install the conda-forge Rust toolchain, keeping the same base
# image and the conda-forge source requested by the design.
ARG MICROMAMBA_URL=https://micro.mamba.pm/api/micromamba/linux-64/latest

# libmamba requires a CA bundle at a standard path; the image only has
# /usr/local/ssl/cacert.pem (used by curl).
RUN mkdir -p /etc/ssl/certs \
 && cp /usr/local/ssl/cacert.pem /etc/ssl/certs/ca-certificates.crt \
 && curl -Ls "$MICROMAMBA_URL" | tar -xjf - -C /usr/local/bin --strip-components=1 bin/micromamba \
 && MAMBA_ROOT_PREFIX=/opt/conda /usr/local/bin/micromamba create -y -p /opt/conda -c conda-forge rust \
 && ln -sf /usr/local/bin/x86_64-conda-linux-gnu-gcc /opt/conda/bin/cc

ENV PATH=/opt/conda/bin:/usr/local/bin:$PATH

WORKDIR /build

# Copy only what the build needs. crates/ includes crates/dada2-cuda/ptx/.
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates

# Build with the cuda feature and the committed prebuilt PTX (no nvcc). If a
# CUDA toolkit were required here, this would fail; it must not.
RUN DADA2_CUDA_USE_PREBUILT_PTX=1 cargo build --locked --release -p dada2-cli --features cuda \
 && cargo build --locked --release -p dada2-validate

# ---------------------------------------------------------------------------
# Stage 2: runtime
# ---------------------------------------------------------------------------
FROM quay.io/biocontainers/bioconductor-dada2:1.38.0--r45ha27e39d_0 AS runtime

ARG VERSION=0.1.0
ARG GIT_REV=unknown
ARG BUILD_DATE=unknown

LABEL org.opencontainers.image.title="dada2-gpu" \
      org.opencontainers.image.description="DADA2 denoising via a CUDA-capable Rust backend, with the R/dada2 1.38.0 wrapper denoise_gpu.R" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.revision="${GIT_REV}" \
      org.opencontainers.image.created="${BUILD_DATE}" \
      org.opencontainers.image.base.name="quay.io/biocontainers/bioconductor-dada2:1.38.0--r45ha27e39d_0" \
      org.opencontainers.image.licenses="LGPL-3.0-only" \
      org.biocontainers.dada2.version="1.38.0"

# Rust CLI binaries.
COPY --from=builder /build/target/release/dada2-gpu /usr/local/bin/dada2-gpu
COPY --from=builder /build/target/release/dada2-validate /usr/local/bin/dada2-validate

# Install the dada2gpu R package so `library(dada2gpu)` works inside the
# container. The pipeline entry point denoise_gpu.R prefers the installed
# package and only falls back to source()ing the in-repo implementation when
# run from a checkout.
COPY r-package /opt/dada2-gpu/r-package
RUN R CMD INSTALL /opt/dada2-gpu/r-package

# Expose denoise_gpu.R on PATH via a symlink. In the image it drives the
# installed dada2gpu package, so no sibling R files are required;
# .local_script_dir() calls normalizePath(), which resolves the symlink back to
# /opt/dada2-gpu.
COPY scripts/r/denoise_gpu.R /opt/dada2-gpu/
RUN chmod +x /opt/dada2-gpu/denoise_gpu.R \
 && ln -s /opt/dada2-gpu/denoise_gpu.R /usr/local/bin/denoise_gpu.R

# By default denoise_gpu.R looks for <repo_root>/target/release/dada2-gpu
# relative to its own path, which does not exist in the image.
ENV DADA2_GPU_BIN=/usr/local/bin/dada2-gpu

# Default to the GPU backend; override with DADA2_GPU_BACKEND=cpu when no GPU
# is exposed (the wrapper also falls back to cpu with a warning).
ENV DADA2_GPU_BACKEND=cuda

WORKDIR /data
