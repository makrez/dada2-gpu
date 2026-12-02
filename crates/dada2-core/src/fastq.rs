use anyhow::{bail, Context, Result};
use flate2::read::MultiGzDecoder;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

/// A single FASTQ record with ASCII sequence and Phred+33 quality scores.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FastqRecord {
    pub id: String,
    pub seq: Vec<u8>,
    /// Numeric Phred quality scores (raw ASCII byte - 33).
    pub qual: Vec<u8>,
}

/// Open a plain or gzip-compressed file by inspecting the gzip magic bytes (0x1f, 0x8b).
fn open_maybe_gzip(path: &Path) -> Result<Box<dyn BufRead>> {
    let mut file =
        File::open(path).with_context(|| format!("Failed to open FASTQ file: {}", path.display()))?;
    let mut magic = [0u8; 2];
    let n = file.read(&mut magic)?;
    // Rewind to start
    drop(file);
    let file = File::open(path)?;
    if n == 2 && magic == [0x1f, 0x8b] {
        let decoder = MultiGzDecoder::new(file);
        Ok(Box::new(BufReader::new(decoder)))
    } else {
        Ok(Box::new(BufReader::new(file)))
    }
}

/// Read all records from a plain or gzip-compressed FASTQ file (Phred+33).
pub fn read_fastq(path: &Path) -> Result<Vec<FastqRecord>> {
    let mut reader = open_maybe_gzip(path)?;
    read_fastq_from_buf(&mut reader)
}

/// Read all records from any `BufRead` implementing FASTQ (Phred+33).
pub fn read_fastq_from_buf<R: BufRead>(reader: &mut R) -> Result<Vec<FastqRecord>> {
    let mut records = Vec::new();
    let mut line_num: usize = 0;

    let mut header = String::new();
    let mut seq_line = String::new();
    let mut plus_line = String::new();
    let mut qual_line = String::new();

    loop {
        header.clear();
        let n = reader.read_line(&mut header)?;
        if n == 0 {
            break;
        }
        line_num += 1;
        let header_trimmed = header.trim_end_matches(['\r', '\n']);
        if header_trimmed.is_empty() {
            // Skip trailing blank lines at EOF if any
            continue;
        }
        if !header_trimmed.starts_with('@') {
            bail!(
                "Malformed FASTQ at line {}: expected '@' header, got {:?}",
                line_num,
                header_trimmed
            );
        }

        seq_line.clear();
        if reader.read_line(&mut seq_line)? == 0 {
            bail!("Truncated FASTQ record at line {}: missing sequence", line_num + 1);
        }
        line_num += 1;
        let seq_trimmed = seq_line.trim_end_matches(['\r', '\n']);

        plus_line.clear();
        if reader.read_line(&mut plus_line)? == 0 {
            bail!("Truncated FASTQ record at line {}: missing '+' line", line_num + 1);
        }
        line_num += 1;
        let plus_trimmed = plus_line.trim_end_matches(['\r', '\n']);
        if !plus_trimmed.starts_with('+') {
            bail!(
                "Malformed FASTQ at line {}: expected '+' line, got {:?}",
                line_num,
                plus_trimmed
            );
        }

        qual_line.clear();
        if reader.read_line(&mut qual_line)? == 0 {
            bail!("Truncated FASTQ record at line {}: missing quality line", line_num + 1);
        }
        line_num += 1;
        let qual_trimmed = qual_line.trim_end_matches(['\r', '\n']);

        let seq_bytes = seq_trimmed.as_bytes();
        let qual_bytes = qual_trimmed.as_bytes();
        if seq_bytes.len() != qual_bytes.len() {
            bail!(
                "Sequence/quality length mismatch at line {}: seq={} vs qual={}",
                line_num,
                seq_bytes.len(),
                qual_bytes.len()
            );
        }

        let mut qual = Vec::with_capacity(qual_bytes.len());
        for &b in qual_bytes {
            if b < 33 {
                bail!(
                    "Invalid Phred+33 quality byte {} (< 33) at line {}",
                    b,
                    line_num
                );
            }
            qual.push(b - 33);
        }

        records.push(FastqRecord {
            id: header_trimmed[1..].to_string(),
            seq: seq_bytes.to_vec(),
            qual,
        });
    }

    Ok(records)
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::write::GzEncoder;
    use flate2::Compression;
    use std::io::{Cursor, Write};

    #[test]
    fn test_empty_fastq() {
        let mut cur = Cursor::new(b"");
        let recs = read_fastq_from_buf(&mut cur).unwrap();
        assert!(recs.is_empty());
    }

    #[test]
    fn test_plain_and_crlf_fastq() {
        let data = b"@r1\r\nACGT\r\n+\r\n!#I~\r\n@r2\nTTAA\n+\nIIII\n";
        let mut cur = Cursor::new(data);
        let recs = read_fastq_from_buf(&mut cur).unwrap();
        assert_eq!(recs.len(), 2);
        assert_eq!(recs[0].id, "r1");
        assert_eq!(recs[0].seq, b"ACGT");
        assert_eq!(recs[0].qual, vec![0, 2, 40, 93]);
        assert_eq!(recs[1].id, "r2");
        assert_eq!(recs[1].seq, b"TTAA");
        assert_eq!(recs[1].qual, vec![40, 40, 40, 40]);
    }

    #[test]
    fn test_gzip_fastq() {
        let dir = std::env::temp_dir();
        let path = dir.join("dada2_core_test_read.fastq.gz");
        {
            let f = File::create(&path).unwrap();
            let mut gz = GzEncoder::new(f, Compression::default());
            gz.write_all(b"@seq1\nACGT\n+\nIIII\n").unwrap();
            gz.finish().unwrap();
        }
        let recs = read_fastq(&path).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!(recs.len(), 1);
        assert_eq!(recs[0].seq, b"ACGT");
        assert_eq!(recs[0].qual, vec![40, 40, 40, 40]);
    }

    #[test]
    fn test_length_mismatch_errors() {
        let data = b"@r1\nACGT\n+\nIII\n";
        let mut cur = Cursor::new(data);
        assert!(read_fastq_from_buf(&mut cur).is_err());
    }

    #[test]
    fn test_truncated_errors() {
        let data = b"@r1\nACGT\n+\n";
        let mut cur = Cursor::new(data);
        assert!(read_fastq_from_buf(&mut cur).is_err());
    }

    #[test]
    fn test_invalid_phred_errors() {
        let data = b"@r1\nA\n+\n\x1f\n";
        let mut cur = Cursor::new(data);
        assert!(read_fastq_from_buf(&mut cur).is_err());
    }
}
