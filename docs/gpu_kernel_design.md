# GPU Kernel Design: Banded Homopolymer Needleman-Wunsch + Fused Lambda/Hamming

This document specifies the CUDA kernel architecture for exact GPU execution of DADA2's `nwalign_endsfree_homo` + fused `al2subs` / `compute_lambda` (`compare_batch`), as well as `subs_batch`.

The design is mirrored line-for-line by the Rust CPU kernel emulator in `crates/dada2-core/src/gpu_emu.rs` and implemented in CUDA in `crates/dada2-cuda/kernels/homo_align.cu`.

---

## 1. Execution Model & Dispatch

- **Granularity**: One CUDA thread block per `(center, target)` pair.
  - Profiling showed `nwalign_endsfree_homo` accounts for 81–87% of runtime on 16S/18S, with a median of 88–109 evaluated pairs per round on 18S. Assigning one block per pair exposes ~1000-way intra-pair anti-diagonal parallelism across threads in the block while keeping all pairs in a round concurrent across SMs.
- **Host vs. Device Dispatch**:
  - `SeqStore` (`seqs`, `seq_offsets`, `seq_lens`, `quals`, `has_quals`) and the padded `16 x ncol` `err_mat` are uploaded to the GPU once per sample.
  - Per round, the host performs greedy filtering, k-mer screening (`kmer_dist`), and gapless shortcut detection (`kord_dist == kmer_dist`), and launches the CUDA kernel for the batch of `(center, target)` pairs that require `AlignPath::Homo`.
  - Outputs (`lambda: f64`, `hamming: u32`) are written to flat device buffers and downloaded once per round.

---

## 2. Band Geometry & Memory Layout

Given `s1` (reference/center) of length `len1` and `s2` (target/query) of length `len2`, and `band: i32`:

- **Band widening (exact C rule, `nwalign_endsfree.cpp:276-286`)**:
  - If `band >= 0`:
    - `apply_band = true`
    - If `len2 > len1`: `lband = band`, `rband = band + (len2 - len1)`
    - Else if `len1 > len2`: `lband = band + (len1 - len2)`, `rband = band`
    - Else: `lband = band`, `rband = band`
  - If `band < 0` (unbanded):
    - `apply_band = false`, `lband = len1`, `rband = len2`.
- **Band width**:
  - `band_w = lband + rband + 1`.
  - Every cell `(i, j)` in the band satisfies `-lband <= j - i <= rband`, with column offset `col_off = j - i + lband` in `0 .. band_w`.
- **Traceback pointer matrix `p` (global memory scratch, 1 byte/cell)**:
  - Size: `(len1 + 1) * band_w` bytes.
  - Indexing: `p[i * band_w + (j - i + lband)]` for `0 <= i <= len1`, `0 <= j <= len2`, `-lband <= j - i <= rband`.
  - Values: `1` = diagonal `(i-1, j-1)`, `2` = left `(i, j-1)`, `3` = up `(i-1, j)`.
  - Initialization (parallel across block threads):
    - Left column `(i, 0)` for `0 <= i <= min(len1, lband)`: `p[i * band_w + (lband - i)] = 3`.
    - Top row `(0, j)` for `0 <= j <= min(len2, rband)`: `p[0 * band_w + (j + lband)] = 2`.

---

## 3. Wavefront (Anti-Diagonal) DP Fill

### Anti-diagonal indexing
For anti-diagonal `k = i + j` from `k = 2` to `k = len1 + len2`:
A cell `(i, j)` with `j = k - i` is inside the DP body and band iff:
- `1 <= i <= len1`
- `1 <= k - i <= len2`  (`k - len2 <= i <= k - 1`)
- `i - lband <= k - i <= i + rband`  (`ceil((k - rband) / 2) <= i <= floor((k + lband) / 2)`)

Thus `i` runs over `[i_start(k), i_end(k)]`:
```
i_start(k) = max(1, max(k - len2, (k - rband + 1) >> 1))
i_end(k)   = min(len1, min(k - 1, (k + lband) >> 1))
```
(using arithmetic right shift `>> 1` / Euclidean floor division by 2).

The maximum number of active cells on any anti-diagonal is bounded by:
```
diag_stride = (lband + rband) / 2 + 1
```
Within anti-diagonal `k`, cell `(i, k - i)` is stored at local index `i - i_start(k)` in `0 .. diag_stride`.

### Rotating DP score buffers (`int32`)
Three buffers `d_prev2`, `d_prev1`, `d_curr` of `diag_stride` `int32` elements each hold anti-diagonals `k - 2`, `k - 1`, and `k`:
- If `3 * diag_stride * 4 <= 48 KB` (true for all banded 16S/18S pairs, see Section 7), these reside in **shared memory** (`__shared__`).
- Otherwise (e.g., unbanded `band < 0` on very long sequences), they fall back to global memory scratch.

After computing anti-diagonal `k`, the block synchronizes (`__syncthreads()`) and rotates pointers `(d_prev2, d_prev1, d_curr) <- (d_prev1, d_curr, d_prev2)`.

### Boundary & `-9999` handling (exact C equivalence)
For `i` in `i_start(k) ..= i_end(k)` and `j = k - i`:
- **Left predecessor `(i, j - 1)`**:
  - If `apply_band && j == i - lband`: `d_left = -9999` (matches C `fill_band_boundaries` at `d[i, i - lband - 1]`).
  - Else if `j == 1`: `d_left = 0` (ends-free top/left border `d[i, 0] = 0`).
  - Else: `d_left = d_prev1[i - i_start(k - 1)]`.
- **Up predecessor `(i - 1, j)`**:
  - If `apply_band && j == i + rband`: `d_up = -9999` (matches C `fill_band_boundaries` at `d[i - 1, (i - 1) + rband + 1]`).
  - Else if `i == 1`: `d_up = 0` (ends-free top border `d[0, j] = 0`).
  - Else: `d_up = d_prev1[(i - 1) - i_start(k - 1)]`.
- **Diagonal predecessor `(i - 1, j - 1)`**:
  - If `i == 1 || j == 1`: `d_diag = 0`.
  - Else: `d_diag = d_prev2[(i - 1) - i_start(k - 2)]`.

### Why wavefront order gives identical DP values to C row-major order
1. **Dataflow DAG**: Every cell `(i, j)` depends solely on `(i-1, j)`, `(i, j-1)`, and `(i-1, j-1)`, whose anti-diagonal indices are `k-1`, `k-1`, and `k-2` (`< k`). No cell on anti-diagonal `k` depends on any other cell on anti-diagonal `k`.
2. **Deterministic arithmetic**: All DP scores use exact `int32` addition and comparison (no floating-point non-associativity).
3. **Identical tie-breaking**: Each cell `(i, j)` evaluates:
   ```
   if up >= diag && up >= left { score = up; dir = 3; }
   else if left >= diag        { score = left; dir = 2; }
   else                        { score = diag; dir = 1; }
   ```
   Because both `d` values and tie-breaking precedence (`up > left > diag`) are identical per cell, the entire `p` matrix is bitwise-identical to C's row-major fill.

---

## 4. Homopolymer Gap Penalty Rule (Exact C Equivalence)

In `nwalign_endsfree_homo` (`upstream/dada2-1.40.0/src/nwalign_endsfree.cpp:227-255, 304-323`):
- A position `pos` in sequence `s` of length `len` has `is_homo(s, len, pos) == 1` iff `s[pos]` belongs to a maximal run of identical bases of length `>= 3`:
  ```
  is_homo(s, len, pos) =
      (pos >= 2 && s[pos] == s[pos - 1] && s[pos] == s[pos - 2]) ||
      (pos >= 1 && pos + 1 < len && s[pos] == s[pos - 1] && s[pos] == s[pos + 1]) ||
      (pos + 2 < len && s[pos] == s[pos + 1] && s[pos] == s[pos + 2])
  ```
- **Left move** (gap in `s1`, consuming `s2[j - 1]`):
  - If `i == len1`: `left = d_left` (ends-free trailing gap in `s2`).
  - Else if `is_homo(s2, len2, j - 1)`: `left = d_left + homo_gap_p`.
  - Else: `left = d_left + gap_p`.
- **Up move** (gap in `s2`, consuming `s1[i - 1]`):
  - If `j == len2`: `up = d_up` (ends-free trailing gap in `s1`).
  - Else if `is_homo(s1, len1, i - 1)`: `up = d_up + homo_gap_p`.
  - Else: `up = d_up + gap_p`.
- **Diagonal move**:
  - `diag = d_diag + (s1[i - 1] == s2[j - 1] ? match_score : mismatch)` (for ACGT `1..=4`).

---

## 5. Serial Traceback & Fused `al2subs` / `lambda` Walk

After the wavefront loop completes (`__syncthreads()`), a single thread (`threadIdx.x == 0`) performs traceback from `(i, j) = (len1, len2)` to `(0, 0)` using `p[i * band_w + (j - i + lband)]`:

### `compare_batch` (fused `lambda` + `hamming`)
1. **Backward traceback** into a `len2`-byte scratch buffer `aligned_b0`:
   - `dir == 1` (diag): `i -= 1; j -= 1; aligned_b0[j] = s1[i];`
   - `dir == 2` (left): `j -= 1; aligned_b0[j] = 0;` (gap in `s1`)
   - `dir == 3` (up): `i -= 1;` (gap in `s2`; skipped by `compute_lambda`)
2. **Forward `lambda` & `hamming` walk** (`pos1 = 0 .. len2 - 1`):
   - `lambda = 1.0` (`double` / FP64), `hamming = 0` (`uint32`).
   - For `pos1 = 0 .. len2 - 1`:
     - `a1 = s2[pos1]` (1..=4)
     - `a0 = aligned_b0[pos1]` (`0` if gap, `1..=4` if aligned base)
     - `q = use_quals ? qual2[pos1] : 0`
     - If `a0 != 0 && a0 != a1 && a0 != 5`: `hamming += 1; b0 = a0;`
     - Else: `b0 = a1;`
     - `lambda *= err_mat[((b0 - 1) * 4 + (a1 - 1)) * ncol + q];`

Because IEEE-754 FP64 multiplication is non-associative, the forward `pos1 = 0 .. len2 - 1` order is required for bitwise-identical `lambda` with `CpuBackend` and R `dada2`.

### `subs_batch` (full `Sub` extraction)
1. **Backward traceback**:
   - `dir == 1`: `i -= 1; j -= 1; map[i] = j;` and if `s1[i] != s2[j] && s1[i] != 5 && s2[j] != 5`, append `(i, s1[i], s2[j])` to substitution arrays.
   - `dir == 2`: `j -= 1;`
   - `dir == 3`: `i -= 1; map[i] = 9999;` (`GAP_GLYPH`).
2. Reverse the `nsubs` substitution entries in-place so `pos` is in ascending order `0..len1`.

---

## 6. Memory & Occupancy Estimates (18S: $L \approx 5000$, $|\Delta L| \le 2000$)

For `len1 = 5000`, `len2 = 5000` (or `len1 = 5000, len2 = 3000`), `band = 16`:
- `lband + rband <= 16 + 2016 = 2032`
- `band_w = 2033`
- `diag_stride = 2032 / 2 + 1 = 1017`

| Resource | Per-pair size | Notes |
|---|---|---|
| Shared memory (`3 * diag_stride * 4 B`) | **12.2 KB** | Fits easily in SMEM on `sm_80` (164 KB) and `sm_86`/`sm_89` (100 KB) |
| Global scratch `p` (`(len1 + 1) * band_w * 1 B`) | **10.17 MB** | 1 byte/cell, banded |
| Global scratch `aligned_b0` (`len2 * 1 B`) | **5.0 KB** | For forward-order FP64 lambda |
| **Total global scratch / pair** | **~10.18 MB** | ~1.02 GB for 100 concurrent pairs in a round |

### Occupancy (256 threads/block = 8 warps/block)
- **Ampere `sm_80` (A100)**: 164 KB SMEM/SM, 2048 threads/SM (64 warps). Limited by thread count: `2048 / 256 = 8` blocks/SM (`8 * 12.2 KB = 97.6 KB <= 164 KB`) -> **100% theoretical occupancy**.
- **Ampere `sm_86` / Ada `sm_89` (RTX 3090/4090/L4)**: 100 KB SMEM/SM, 1536 threads/SM (48 warps). Limited by thread count: `1536 / 256 = 6` blocks/SM (`6 * 12.2 KB = 73.2 KB <= 100 KB`) -> **100% theoretical occupancy**.
- For shorter 16S reads ($L \approx 1500$, `band = 16`, $|\Delta L| \le 100$): `diag_stride <= 67`, SMEM = **0.8 KB/block**, global scratch `p` = **~200 KB/pair** (~22 MB for 110 pairs/round).
