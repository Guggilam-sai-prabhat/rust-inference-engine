#![forbid(unsafe_code)]

use engine_weights::{LoadLimits, MappedSafetensors};
use std::ffi::OsString;
use std::io::{self, Write};
use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "Usage: inspect-safetensors <FILE> [--snapshot-dir DIR] [--max-file-bytes N]";

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let file: OsString = args.next().ok_or(USAGE)?;
    if file == "--help" || file == "-h" {
        println!("{USAGE}");
        return Ok(());
    }
    let mut snapshot_dir = None;
    let mut limits = LoadLimits::default();
    while let Some(flag) = args.next() {
        match flag.to_str() {
            Some("--snapshot-dir") => {
                snapshot_dir = Some(PathBuf::from(args.next().ok_or(USAGE)?));
            }
            Some("--max-file-bytes") => {
                let value = args.next().ok_or(USAGE)?;
                limits.max_file_bytes = value.to_str().ok_or(USAGE)?.parse()?;
            }
            _ => return Err(USAGE.into()),
        }
    }
    let weights =
        MappedSafetensors::open_with_limits(PathBuf::from(file), limits, snapshot_dir.as_deref())?;
    let stdout = io::stdout();
    let mut out = stdout.lock();
    let index = weights.index();
    writeln!(
        out,
        "tensors: {} | data bytes: {} | data start: {}",
        index.tensors().len(),
        index.data_len(),
        index.data_start()
    )?;
    writeln!(out, "NAME\tDTYPE\tSHAPE\tDATA_OFFSETS\tBYTES")?;
    for (name, info) in index.tensors() {
        let range = info.data_offsets();
        // Debug-escape untrusted names (including control characters).
        writeln!(
            out,
            "{name:?}\t{}\t{:?}\t{}..{}\t{}",
            info.dtype(),
            info.shape(),
            range.start,
            range.end,
            info.byte_len()
        )?;
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        // Debug formatting also escapes path/header errors containing control chars.
        Err(error) => {
            eprintln!("inspection failed: {:?}", error.to_string());
            ExitCode::FAILURE
        }
    }
}
