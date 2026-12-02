#include <stdint.h>

extern "C" {

__device__ __forceinline__ int div2_floor(int x) {
    return (x >= 0) ? (x / 2) : ((x - 1) / 2);
}

__device__ __forceinline__ bool is_homo(const uint8_t* s, int len, int pos) {
    uint8_t b = s[pos];
    return (pos >= 2 && b == s[pos - 1] && b == s[pos - 2]) ||
           (pos >= 1 && pos + 1 < len && b == s[pos - 1] && b == s[pos + 1]) ||
           (pos + 2 < len && b == s[pos + 1] && b == s[pos + 2]);
}

__device__ __forceinline__ void band_geom(
    int len1, int len2, int band,
    bool* apply_band, int* lband, int* rband, int* band_w, int* diag_stride
) {
    if (band >= 0) {
        *apply_band = true;
        if (len2 > len1) {
            *lband = band;
            *rband = band + (len2 - len1);
        } else if (len1 > len2) {
            *lband = band + (len1 - len2);
            *rband = band;
        } else {
            *lband = band;
            *rband = band;
        }
    } else {
        *apply_band = false;
        *lband = len1;
        *rband = len2;
    }
    *band_w = *lband + *rband + 1;
    *diag_stride = (*lband + *rband) / 2 + 1;
}

__device__ __forceinline__ void wavefront_fill_homo(
    const uint8_t* s1, int len1,
    const uint8_t* s2, int len2,
    int match_score, int mismatch, int gap_p, int homo_gap_p,
    bool apply_band, int lband, int rband, int band_w, int diag_stride,
    int32_t* d0, int32_t* d1, int32_t* d2,
    uint8_t* p
) {
    // Initialize left column (i, 0) for i in 0..=min(len1, lband) -> p = 3
    int max_i0 = (len1 < lband) ? len1 : lband;
    for (int i = (int)threadIdx.x; i <= max_i0; i += (int)blockDim.x) {
        int col_off = 0 - i + lband;
        p[(size_t)i * (size_t)band_w + (size_t)col_off] = 3;
    }

    // Initialize top row (0, j) for j in 0..=min(len2, rband) -> p = 2
    int max_j0 = (len2 < rband) ? len2 : rband;
    for (int j = (int)threadIdx.x; j <= max_j0; j += (int)blockDim.x) {
        int col_off = j + lband;
        p[(size_t)col_off] = 2;
    }
    __syncthreads();

    int prev2_start = 0;
    int prev1_start = 0;

    for (int k = 2; k <= len1 + len2; ++k) {
        int i_start = 1;
        if (k - len2 > i_start) i_start = k - len2;
        int ceil_term = div2_floor(k - rband + 1);
        if (ceil_term > i_start) i_start = ceil_term;

        int i_end = len1;
        if (k - 1 < i_end) i_end = k - 1;
        int floor_term = div2_floor(k + lband);
        if (floor_term < i_end) i_end = floor_term;

        for (int i = i_start + (int)threadIdx.x; i <= i_end; i += (int)blockDim.x) {
            int j = k - i;

            // Left predecessor: (i, j - 1) on anti-diagonal k - 1
            int32_t d_left;
            if (apply_band && j == i - lband) {
                d_left = -9999;
            } else if (j == 1) {
                d_left = 0;
            } else {
                d_left = d1[i - prev1_start];
            }

            int32_t left;
            if (i == len1) {
                left = d_left;
            } else if (is_homo(s2, len2, j - 1)) {
                left = d_left + homo_gap_p;
            } else {
                left = d_left + gap_p;
            }

            // Up predecessor: (i - 1, j) on anti-diagonal k - 1
            int32_t d_up;
            if (apply_band && j == i + rband) {
                d_up = -9999;
            } else if (i == 1) {
                d_up = 0;
            } else {
                d_up = d1[(i - 1) - prev1_start];
            }

            int32_t up;
            if (j == len2) {
                up = d_up;
            } else if (is_homo(s1, len1, i - 1)) {
                up = d_up + homo_gap_p;
            } else {
                up = d_up + gap_p;
            }

            // Diag predecessor: (i - 1, j - 1) on anti-diagonal k - 2
            int32_t d_diag;
            if (i == 1 || j == 1) {
                d_diag = 0;
            } else {
                d_diag = d0[(i - 1) - prev2_start];
            }

            int32_t sub_score = (s1[i - 1] == s2[j - 1]) ? match_score : mismatch;
            int32_t diag = d_diag + sub_score;

            // Tie-breaking: up > left > diag
            int32_t best;
            uint8_t dir;
            if (up >= diag && up >= left) {
                best = up;
                dir = 3;
            } else if (left >= diag) {
                best = left;
                dir = 2;
            } else {
                best = diag;
                dir = 1;
            }

            d2[i - i_start] = best;
            int col_off = j - i + lband;
            p[(size_t)i * (size_t)band_w + (size_t)col_off] = dir;
        }

        __syncthreads();

        int32_t* tmp = d0;
        d0 = d1;
        d1 = d2;
        d2 = tmp;
        prev2_start = prev1_start;
        prev1_start = i_start;
    }
}

__global__ void homo_align_lambda_kernel(
    const uint8_t* __restrict__ seqs,
    const uint64_t* __restrict__ seq_offsets,
    const uint32_t* __restrict__ seq_lens,
    const uint8_t* __restrict__ quals,
    int has_quals,
    int use_quals,
    const double* __restrict__ err_mat,
    int err_ncol,
    const uint32_t* __restrict__ pair_centers,
    const uint32_t* __restrict__ pair_targets,
    uint32_t n_pairs,
    int match_score,
    int mismatch,
    int gap_p,
    int homo_gap_p,
    int band,
    uint8_t* __restrict__ p_scratch,
    const uint64_t* __restrict__ p_offsets,
    uint8_t* __restrict__ b0_scratch,
    const uint64_t* __restrict__ b0_offsets,
    int32_t* __restrict__ d_global_scratch,
    const uint64_t* __restrict__ d_global_offsets,
    int smem_diag_limit,
    double* __restrict__ out_lambda,
    uint32_t* __restrict__ out_hamming
) {
    uint32_t pair_idx = blockIdx.x;
    if (pair_idx >= n_pairs) return;

    uint32_t c_idx = pair_centers[pair_idx];
    uint32_t t_idx = pair_targets[pair_idx];

    const uint8_t* s1 = seqs + seq_offsets[c_idx];
    int len1 = (int)seq_lens[c_idx];
    const uint8_t* s2 = seqs + seq_offsets[t_idx];
    int len2 = (int)seq_lens[t_idx];
    const uint8_t* q2 = (has_quals && use_quals) ? (quals + seq_offsets[t_idx]) : nullptr;

    bool apply_band;
    int lband, rband, band_w, diag_stride;
    band_geom(len1, len2, band, &apply_band, &lband, &rband, &band_w, &diag_stride);

    extern __shared__ int32_t smem[];
    int32_t* d_base = (diag_stride <= smem_diag_limit)
        ? smem
        : (d_global_scratch + d_global_offsets[pair_idx]);

    int32_t* d0 = d_base;
    int32_t* d1 = d_base + diag_stride;
    int32_t* d2 = d_base + 2 * diag_stride;

    uint8_t* p = p_scratch + p_offsets[pair_idx];

    wavefront_fill_homo(
        s1, len1, s2, len2,
        match_score, mismatch, gap_p, homo_gap_p,
        apply_band, lband, rband, band_w, diag_stride,
        d0, d1, d2, p
    );

    if (threadIdx.x == 0) {
        uint8_t* aligned_b0 = b0_scratch + b0_offsets[pair_idx];
        int i = len1;
        int j = len2;
        while (i > 0 || j > 0) {
            int col_off = j - i + lband;
            uint8_t dir = p[(size_t)i * (size_t)band_w + (size_t)col_off];
            if (dir == 1) {
                i -= 1;
                j -= 1;
                aligned_b0[j] = s1[i];
            } else if (dir == 2) {
                j -= 1;
                aligned_b0[j] = 0;
            } else {
                i -= 1;
            }
        }

        double lambda = 1.0;
        uint32_t hamming = 0;
        for (int pos1 = 0; pos1 < len2; ++pos1) {
            uint8_t a1 = s2[pos1];
            int q = q2 ? (int)q2[pos1] : 0;
            uint8_t a0 = aligned_b0[pos1];
            uint8_t b0;
            if (a0 >= 1 && a0 <= 4 && a0 != a1) {
                hamming += 1;
                b0 = a0;
            } else {
                b0 = a1;
            }
            int nti0 = (int)(b0 - 1);
            int nti1 = (int)(a1 - 1);
            lambda *= err_mat[(size_t)(nti0 * 4 + nti1) * (size_t)err_ncol + (size_t)q];
        }

        out_lambda[pair_idx] = lambda;
        out_hamming[pair_idx] = hamming;
    }
}

__global__ void homo_align_subs_kernel(
    const uint8_t* __restrict__ seqs,
    const uint64_t* __restrict__ seq_offsets,
    const uint32_t* __restrict__ seq_lens,
    const uint8_t* __restrict__ quals,
    int has_quals,
    const uint32_t* __restrict__ pair_refs,
    const uint32_t* __restrict__ pair_queries,
    uint32_t n_pairs,
    int match_score,
    int mismatch,
    int gap_p,
    int homo_gap_p,
    int band,
    uint8_t* __restrict__ p_scratch,
    const uint64_t* __restrict__ p_offsets,
    int32_t* __restrict__ d_global_scratch,
    const uint64_t* __restrict__ d_global_offsets,
    int smem_diag_limit,
    const uint64_t* __restrict__ map_offsets,
    uint16_t* __restrict__ out_map,
    uint16_t* __restrict__ out_pos,
    uint8_t* __restrict__ out_nt0,
    uint8_t* __restrict__ out_nt1,
    uint8_t* __restrict__ out_q0,
    uint8_t* __restrict__ out_q1,
    uint32_t* __restrict__ out_nsubs
) {
    uint32_t pair_idx = blockIdx.x;
    if (pair_idx >= n_pairs) return;

    uint32_t r_idx = pair_refs[pair_idx];
    uint32_t q_idx = pair_queries[pair_idx];

    const uint8_t* s1 = seqs + seq_offsets[r_idx];
    int len1 = (int)seq_lens[r_idx];
    const uint8_t* s2 = seqs + seq_offsets[q_idx];
    int len2 = (int)seq_lens[q_idx];
    const uint8_t* rq0 = has_quals ? (quals + seq_offsets[r_idx]) : nullptr;
    const uint8_t* rq1 = has_quals ? (quals + seq_offsets[q_idx]) : nullptr;

    bool apply_band;
    int lband, rband, band_w, diag_stride;
    band_geom(len1, len2, band, &apply_band, &lband, &rband, &band_w, &diag_stride);

    extern __shared__ int32_t smem[];
    int32_t* d_base = (diag_stride <= smem_diag_limit)
        ? smem
        : (d_global_scratch + d_global_offsets[pair_idx]);

    int32_t* d0 = d_base;
    int32_t* d1 = d_base + diag_stride;
    int32_t* d2 = d_base + 2 * diag_stride;

    uint8_t* p = p_scratch + p_offsets[pair_idx];

    wavefront_fill_homo(
        s1, len1, s2, len2,
        match_score, mismatch, gap_p, homo_gap_p,
        apply_band, lband, rband, band_w, diag_stride,
        d0, d1, d2, p
    );

    if (threadIdx.x == 0) {
        uint64_t off = map_offsets[pair_idx];
        uint16_t* map_p = out_map + off;
        uint16_t* pos_p = out_pos + off;
        uint8_t* nt0_p = out_nt0 + off;
        uint8_t* nt1_p = out_nt1 + off;

        int i = len1;
        int j = len2;
        uint32_t nsubs = 0;

        while (i > 0 || j > 0) {
            int col_off = j - i + lband;
            uint8_t dir = p[(size_t)i * (size_t)band_w + (size_t)col_off];
            if (dir == 1) {
                i -= 1;
                j -= 1;
                map_p[i] = (uint16_t)j;
                uint8_t b0 = s1[i];
                uint8_t b1 = s2[j];
                if (b0 != b1 && b0 != 5 && b1 != 5) {
                    pos_p[nsubs] = (uint16_t)i;
                    nt0_p[nsubs] = b0;
                    nt1_p[nsubs] = b1;
                    nsubs += 1;
                }
            } else if (dir == 2) {
                j -= 1;
            } else {
                i -= 1;
                map_p[i] = 9999; // GAP_GLYPH
            }
        }

        // Reverse substitution arrays into ascending pos order
        for (uint32_t a = 0, b = nsubs; a + 1 < b; ++a) {
            --b;
            uint16_t tp = pos_p[a]; pos_p[a] = pos_p[b]; pos_p[b] = tp;
            uint8_t t0 = nt0_p[a]; nt0_p[a] = nt0_p[b]; nt0_p[b] = t0;
            uint8_t t1 = nt1_p[a]; nt1_p[a] = nt1_p[b]; nt1_p[b] = t1;
        }

        if (has_quals) {
            uint8_t* q0_p = out_q0 + off;
            uint8_t* q1_p = out_q1 + off;
            for (uint32_t s = 0; s < nsubs; ++s) {
                uint16_t p0 = pos_p[s];
                uint16_t p1 = map_p[p0];
                q0_p[s] = rq0[p0];
                q1_p[s] = rq1[p1];
            }
        }

        out_nsubs[pair_idx] = nsubs;
    }
}

} // extern "C"
