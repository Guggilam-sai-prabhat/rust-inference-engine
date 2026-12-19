use engine_format::checkpoint::{verify, Options};
use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1).map(PathBuf::from);
    let usage = "verify_rif_conversion <CHECKPOINT_DIR> <ARTIFACT.rif> [SNAPSHOT_DIR]";
    let model = args.next().ok_or(usage)?;
    let artifact = args.next().ok_or(usage)?;
    let options = Options {
        snapshot_dir: args.next(),
        ..Options::default()
    };
    if args.next().is_some() {
        return Err(usage.into());
    }
    let report = verify(&model, &artifact, &options)?;
    println!(
        concat!(
            "Exact verification passed: {} source tensors, {} shard(s), {} source payload bytes, ",
            "{} logical RIF tensors, {} RIF bytes, {:.3} seconds",
        ),
        report.source_tensors,
        report.shard_count,
        report.source_payload_bytes,
        report.rif_tensors,
        report.rif_bytes,
        report.elapsed.as_secs_f64(),
    );
    Ok(())
}
