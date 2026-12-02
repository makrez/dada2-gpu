\name{dada_gpu}
\alias{dada_gpu}
\title{Denoise FASTQ files with the dada2-gpu backend}
\description{
  \code{dada_gpu()} is an in-memory analogue of \code{\link[dada2]{dada}} that
  drives the external \command{dada2-gpu} Rust command-line tool and returns the
  same S4 \code{"dada"} object(s) that \code{\link[dada2]{dada}} would have
  produced.  Unlike the command-line shim (\file{scripts/r/denoise_gpu.R}) it
  writes no \file{.dada.rds}; the only side effects are temporary files that are
  removed before it returns.
}
\usage{
dada_gpu(fastq, err, multithread = FALSE, backend = NULL,
         verbose = FALSE, ...)
}
\arguments{
  \item{fastq}{A single FASTQ path (plain or \file{.gz}), or a character vector
    of paths. A single path returns one \code{"dada"} object; a vector returns a
    named list of \code{"dada"} objects. Naming follows
    \code{\link[dada2]{dada}} exactly: names come from \code{names(fastq)} when
    supplied, otherwise from \code{basename(fastq)}. When the input is unnamed
    and two or more basenames collide, the list is still returned with those
    duplicate names (as dada2 does) but a warning is emitted, because the shared
    name makes downstream sample names (for example in
    \code{\link[dada2]{makeSequenceTable}}) meaningless; the recommended fix is
    to name the vector explicitly, e.g. \code{names(fastq) <- sample.names}.
    Note one known divergence from \code{\link[dada2]{dada}}: dada2 accepts a
    single DIRECTORY path and expands it via \code{parseFastqDirectory()},
    whereas \code{dada_gpu()} rejects directory paths with a clear error and
    requires explicit file paths.}
  \item{err}{The error model: a \code{learnErrors()}-style list or a plain
    16 x N error matrix (as returned by \code{\link[dada2]{getErrors}}).}
  \item{multithread}{\code{FALSE} (1 thread), \code{TRUE} (all detected cores),
    or a positive integer thread count. Maps to the CLI's \code{--threads}.}
  \item{backend}{\code{NULL} to take the \env{DADA2_GPU_BACKEND} environment
    variable (default \code{"cuda"}), or one of \code{"cpu"}, \code{"cuda"},
    \code{"emu"}. When \code{"cuda"} is requested but unavailable, the run
    aborts unless \env{DADA2_GPU_ALLOW_CPU_FALLBACK} is set.}
  \item{verbose}{Logical; emit per-file progress messages.}
  \item{\dots}{DADA option overrides by name, e.g. \code{OMEGA_C = 1e-40},
    \code{BAND_SIZE = 16}, \code{HOMOPOLYMER_GAP_PENALTY = 1}, exactly as
    \code{\link[dada2]{dada}} accepts them. Names are validated against
    \code{names(dada2::getDadaOpt())}; unknown names are an error.}
}
\value{
  An S4 \code{"dada"} object when \code{fastq} is a single path, or a named list
  of \code{"dada"} objects when \code{fastq} has length greater than one.
}
\details{
  \code{dada_gpu()} runs the externally installed \command{dada2-gpu} binary for
  each input FASTQ and reassembles the returned TSV outputs into the same S4
  \code{"dada"} object \code{\link[dada2]{dada}} produces.  It is a
  GPU-accelerated reimplementation of the DADA2 denoising step and is not
  affiliated with the dada2 package.  Error learning and all other pipeline
  stages remain in R.
}
\section{Environment variables}{
  \describe{
    \item{\env{DADA2_GPU_BIN}}{Path to the \command{dada2-gpu} executable. If
      unset, a repo-checkout \file{target/release/dada2-gpu} is tried, then
      \command{dada2-gpu} on \env{PATH}. If no binary is found the call stops
      with an error naming this variable and the \command{cargo build --release}
      command to build it.}
    \item{\env{DADA2_GPU_BACKEND}}{Default backend when \code{backend = NULL}:
      \code{"cuda"} (default), \code{"cpu"} or \code{"emu"}.}
    \item{\env{DADA2_GPU_ALLOW_CPU_FALLBACK}}{When set to \code{"1"} or
      \code{"true"} (case-insensitive), permit silently falling back to the
      \code{"cpu"} backend when \code{"cuda"} is unavailable. Unset (or any
      other value) makes an unavailable GPU a hard error instead of an
      unmeasured CPU run.}
  }
}
\examples{
\dontrun{
err <- readRDS("error_model.rds")
# one sample -> one dada object
d <- dada_gpu("sample.fastq.gz", err = err, multithread = 2, backend = "cpu")
# several samples -> named list, names from the file basenames
dl <- dada_gpu(c("a.fastq.gz", "b.fastq.gz"), err = err,
               OMEGA_C = 1e-40, BAND_SIZE = 16)
}
}
\seealso{
  \code{\link[dada2]{dada}}
}
\keyword{manip}
