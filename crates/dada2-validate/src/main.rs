use std::path::PathBuf;

use anyhow::Result;
use clap::Parser;
use dada2_validate::validate_or_bail;

#[derive(Parser)]
#[command(
    name = "dada2-validate",
    version,
    about = "Compare DADA2 output directory against a baseline reference directory"
)]
struct Cli {
    /// Directory containing generated TSV outputs
    #[arg(long)]
    got: PathBuf,
    /// Directory containing baseline reference TSV outputs
    #[arg(long)]
    expected: PathBuf,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let rep = validate_or_bail(&cli.got, &cli.expected)?;
    println!(
        "PASS (floats={}, bitwise={}, subnormal_zero={}, max_rel_diff={:.3e})",
        rep.float_stats.total,
        rep.float_stats.bitwise_identical,
        rep.float_stats.subnormal_zero_equiv,
        rep.float_stats.max_rel_diff
    );
    Ok(())
}
