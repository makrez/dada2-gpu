use crate::fastq::{read_fastq, FastqRecord};
use anyhow::{bail, Context, Result};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

/// Default chunk size in R's `dada2::derepFastq(fls, n = 1e6)`.
pub const DEFAULT_CHUNK_SIZE: usize = 1_000_000;

/// A single dereplicated unique sequence entry.
#[derive(Debug, Clone, PartialEq)]
pub struct DerepUnique {
    pub sequence: Vec<u8>,
    pub abundance: usize,
    /// Mean quality score per position (0..sequence.len()), stored as IEEE 754 `f64`.
    pub quals: Vec<f64>,
}

/// Result of `derepFastq`, matching R's `derep-class`.
#[derive(Debug, Clone, PartialEq)]
pub struct DerepResult {
    /// Unique sequences sorted by decreasing abundance (ties broken by R's `derepFastq` order).
    pub uniques: Vec<DerepUnique>,
    /// 1-based index into `uniques` for each input read (`None` for zero-length reads).
    pub map: Vec<Option<usize>>,
}

struct ChunkTable {
    sequences: Vec<Vec<u8>>,
    abundances: Vec<usize>,
    cum_quals: Vec<Vec<f64>>,
    /// 0-based index into `sequences` for each read in the chunk (`None` for zero-length).
    map: Vec<Option<usize>>,
}

/// Replicates R's `qtables2(x, qeff = FALSE, handle.zerolen = TRUE)`.
fn qtables2(records: &[FastqRecord]) -> Result<ChunkTable> {
    let nread = records.len();
    let non_zero_indices: Vec<usize> = records
        .iter()
        .enumerate()
        .filter_map(|(i, r)| if r.seq.is_empty() { None } else { Some(i) })
        .collect();

    if non_zero_indices.is_empty() {
        bail!("Only zero-length sequences detected during dereplication.");
    }

    // Sort non-zero reads lexicographically by sequence (matching ShortRead::srsort).
    let mut sorted_read_idx = non_zero_indices;
    sorted_read_idx.sort_by(|&a, &b| records[a].seq.cmp(&records[b].seq));

    let mut sequences: Vec<Vec<u8>> = Vec::new();
    let mut abundances: Vec<usize> = Vec::new();
    let mut cum_quals: Vec<Vec<f64>> = Vec::new();
    let mut map: Vec<Option<usize>> = vec![None; nread];

    let mut current_seq: Option<&[u8]> = None;
    let mut current_unq_idx: usize = 0;

    for &r_idx in &sorted_read_idx {
        let rec = &records[r_idx];
        let is_same = current_seq == Some(rec.seq.as_slice());
        if !is_same {
            current_unq_idx = sequences.len();
            sequences.push(rec.seq.clone());
            abundances.push(1);
            cum_quals.push(rec.qual.iter().map(|&q| q as f64).collect());
            current_seq = Some(&records[r_idx].seq);
        } else {
            abundances[current_unq_idx] += 1;
            let cq = &mut cum_quals[current_unq_idx];
            for (pos, &q) in rec.qual.iter().enumerate() {
                cq[pos] += q as f64;
            }
        }
        map[r_idx] = Some(current_unq_idx);
    }

    Ok(ChunkTable {
        sequences,
        abundances,
        cum_quals,
        map,
    })
}

/// Dereplicate FASTQ records using the default chunk size (`1_000_000`),
/// reproducing `dada2::derepFastq` ordering, quality averaging, and read map.
pub fn derep_records(records: &[FastqRecord]) -> Result<DerepResult> {
    derep_records_with_chunk_size(records, DEFAULT_CHUNK_SIZE)
}

/// Dereplicate FASTQ records with an explicit chunk size `n`.
pub fn derep_records_with_chunk_size(
    records: &[FastqRecord],
    chunk_size: usize,
) -> Result<DerepResult> {
    if records.is_empty() {
        bail!("Empty FASTQ input: no sequences to dereplicate.");
    }
    if chunk_size == 0 {
        bail!("Chunk size must be > 0.");
    }

    let mut chunks = records.chunks(chunk_size);
    let first = qtables2(chunks.next().unwrap())?;

    let mut seqs = first.sequences;
    let mut counts = first.abundances;
    let mut cum_quals = first.cum_quals;
    let mut raw_map = first.map;

    let mut seq_to_idx: HashMap<Vec<u8>, usize> = HashMap::with_capacity(seqs.len());
    for (idx, s) in seqs.iter().enumerate() {
        seq_to_idx.insert(s.clone(), idx);
    }

    for chunk in chunks {
        let out = qtables2(chunk)?;
        let mut chunk_to_global = Vec::with_capacity(out.sequences.len());
        for (i, s) in out.sequences.into_iter().enumerate() {
            if let Some(&g_idx) = seq_to_idx.get(&s) {
                counts[g_idx] += out.abundances[i];
                let cq = &mut cum_quals[g_idx];
                for (pos, &val) in out.cum_quals[i].iter().enumerate() {
                    cq[pos] += val;
                }
                chunk_to_global.push(g_idx);
            } else {
                let g_idx = seqs.len();
                seq_to_idx.insert(s.clone(), g_idx);
                seqs.push(s);
                counts.push(out.abundances[i]);
                cum_quals.push(out.cum_quals[i].clone());
                chunk_to_global.push(g_idx);
            }
        }
        for m in out.map {
            raw_map.push(m.map(|c_idx| chunk_to_global[c_idx]));
        }
    }

    // Average qualities: derepQuals <- derepQuals / derepCounts
    let mut uniques: Vec<DerepUnique> = seqs
        .into_iter()
        .zip(counts.iter().copied())
        .zip(cum_quals)
        .map(|((sequence, abundance), mut cq)| {
            let denom = abundance as f64;
            for q in &mut cq {
                *q /= denom;
            }
            DerepUnique {
                sequence,
                abundance,
                quals: cq,
            }
        })
        .collect();

    // Sort by decreasing abundance; Rust's sort_by is stable, matching R's `order(..., decreasing=TRUE)`.
    let mut ord: Vec<usize> = (0..uniques.len()).collect();
    ord.sort_by(|&a, &b| uniques[b].abundance.cmp(&uniques[a].abundance));

    let mut old_to_new_1based = vec![0usize; uniques.len()];
    for (new_idx, &old_idx) in ord.iter().enumerate() {
        old_to_new_1based[old_idx] = new_idx + 1;
    }

    let mut sorted_uniques = Vec::with_capacity(uniques.len());
    let mut temp: Vec<Option<DerepUnique>> = uniques.drain(..).map(Some).collect();
    for old_idx in ord {
        sorted_uniques.push(temp[old_idx].take().unwrap());
    }

    let map = raw_map
        .into_iter()
        .map(|m| m.map(|old_idx| old_to_new_1based[old_idx]))
        .collect();

    Ok(DerepResult {
        uniques: sorted_uniques,
        map,
    })
}

/// Read a plain or gzip-compressed FASTQ file and dereplicate it.
pub fn derep_fastq(path: &Path) -> Result<DerepResult> {
    let records = read_fastq(path)?;
    derep_records(&records)
}

/// Write `derep_uniques.tsv`, `derep_quals.tsv`, and `derep_map.tsv` to `out_dir`.
pub fn write_derep_tsv(derep: &DerepResult, out_dir: &Path) -> Result<()> {
    fs::create_dir_all(out_dir)
        .with_context(|| format!("Failed to create output directory: {}", out_dir.display()))?;

    // 1. derep_uniques.tsv
    {
        let f = File::create(out_dir.join("derep_uniques.tsv"))?;
        let mut w = BufWriter::new(f);
        writeln!(w, "index\tsequence\tabundance")?;
        for (i, u) in derep.uniques.iter().enumerate() {
            let seq_str = std::str::from_utf8(&u.sequence)
                .context("Non-UTF8 sequence bytes in derep_uniques")?;
            writeln!(w, "{}\t{}\t{}", i + 1, seq_str, u.abundance)?;
        }
    }

    // 2. derep_quals.tsv
    {
        let f = File::create(out_dir.join("derep_quals.tsv"))?;
        let mut w = BufWriter::new(f);
        writeln!(w, "index\tquals")?;
        for (i, u) in derep.uniques.iter().enumerate() {
            write!(w, "{}\t", i + 1)?;
            for (j, &q) in u.quals.iter().enumerate() {
                if j > 0 {
                    write!(w, ",")?;
                }
                write!(w, "{}", q)?;
            }
            writeln!(w)?;
        }
    }

    // 3. derep_map.tsv
    {
        let f = File::create(out_dir.join("derep_map.tsv"))?;
        let mut w = BufWriter::new(f);
        writeln!(w, "read_index\tunique_index")?;
        for (i, m) in derep.map.iter().enumerate() {
            match m {
                Some(idx) => writeln!(w, "{}\t{}", i + 1, idx)?,
                None => writeln!(w, "{}\tNA", i + 1)?,
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rec(seq: &[u8], qual: &[u8]) -> FastqRecord {
        FastqRecord {
            id: "r".to_string(),
            seq: seq.to_vec(),
            qual: qual.to_vec(),
        }
    }

    #[test]
    fn test_empty_records_err() {
        assert!(derep_records(&[]).is_err());
    }

    #[test]
    fn test_all_zero_length_err() {
        let recs = vec![rec(b"", b""), rec(b"", b"")];
        assert!(derep_records(&recs).is_err());
    }

    #[test]
    fn test_partial_zero_length_reads() {
        let recs = vec![
            rec(b"", b""),
            rec(b"ACGT", &[30, 30, 30, 30]),
            rec(b"", b""),
            rec(b"ACGT", &[40, 40, 40, 40]),
        ];
        let res = derep_records(&recs).unwrap();
        assert_eq!(res.uniques.len(), 1);
        assert_eq!(res.uniques[0].abundance, 2);
        assert_eq!(res.uniques[0].quals, vec![35.0, 35.0, 35.0, 35.0]);
        assert_eq!(res.map, vec![None, Some(1), None, Some(1)]);
    }

    #[test]
    fn test_tie_breaking_lexicographical() {
        // Both TTT and AAA have abundance 1; lexicographical order puts AAA before TTT.
        let recs = vec![
            rec(b"TTT", &[20, 20, 20]),
            rec(b"AAA", &[30, 30, 30]),
            rec(b"CCC", &[10, 10, 10]),
            rec(b"CCC", &[20, 20, 20]),
        ];
        let res = derep_records(&recs).unwrap();
        assert_eq!(res.uniques.len(), 3);
        assert_eq!(res.uniques[0].sequence, b"CCC");
        assert_eq!(res.uniques[0].abundance, 2);
        assert_eq!(res.uniques[0].quals, vec![15.0, 15.0, 15.0]);
        assert_eq!(res.uniques[1].sequence, b"AAA");
        assert_eq!(res.uniques[2].sequence, b"TTT");
        assert_eq!(res.map, vec![Some(3), Some(2), Some(1), Some(1)]);
    }

    #[test]
    fn test_variable_lengths_and_quals() {
        let recs = vec![
            rec(b"ACGT", &[10, 20, 30, 40]),
            rec(b"ACGTAA", &[30, 30, 30, 30, 30, 30]),
            rec(b"ACGT", &[11, 20, 30, 40]),
        ];
        let res = derep_records(&recs).unwrap();
        assert_eq!(res.uniques.len(), 2);
        assert_eq!(res.uniques[0].sequence, b"ACGT");
        assert_eq!(res.uniques[0].quals, vec![10.5, 20.0, 30.0, 40.0]);
        assert_eq!(res.uniques[1].sequence, b"ACGTAA");
        assert_eq!(res.map, vec![Some(1), Some(2), Some(1)]);
    }
}
