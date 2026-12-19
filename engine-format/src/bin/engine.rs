use engine_format::{checkpoint, RifReader, TOKENIZER};
use std::io::{self, Write};
use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "\
Usage: engine inspect --model <RIF> [--snapshot-dir <DIR>] [--max-file-bytes <N>]
       engine validate --model <RIF> [--against <DIR|GGUF>] [--snapshot-dir <DIR>]
                       [--max-file-bytes <N>]
       engine convert --model <DIR|GGUF> --output <FILE> [--snapshot-dir <DIR>]
                      [--max-file-bytes <N>] [--source <ID>] [--source-revision <REV>]";

struct Arguments {
    command: std::ffi::OsString,
    model: PathBuf,
    other: Option<PathBuf>,
    options: checkpoint::Options,
}

fn parse() -> Result<Option<Arguments>, String> {
    let mut args = std::env::args_os().skip(1).peekable();
    let command = args
        .next()
        .ok_or("expected inspect, validate, or convert")?;
    if command == "--help" || command == "-h" {
        return Ok(None);
    }
    let convert = command == "convert";
    if command != "inspect" && command != "validate" && !convert {
        return Err(format!("unknown command {command:?}"));
    }
    let mut model = None;
    let mut other = None;
    let mut options = checkpoint::Options::default();
    let mut file_limit_set = false;
    while let Some(flag) = args.next() {
        if flag == "--help" || flag == "-h" {
            return Ok(None);
        }
        let name = match flag.to_str() {
            Some(name @ ("--model" | "--snapshot-dir" | "--max-file-bytes")) => name,
            Some(name @ ("--output" | "--source" | "--source-revision")) if convert => name,
            Some("--against") if command == "validate" => "--against",
            _ => return Err(format!("unexpected option {flag:?} for {command:?}")),
        };
        let value = args
            .next_if(|value| !value.to_string_lossy().starts_with("--") && value != "-h")
            .filter(|value| !value.is_empty())
            .ok_or_else(|| format!("{name} requires a value"))?;
        let utf8 = || {
            value
                .to_str()
                .ok_or_else(|| format!("{name} requires UTF-8"))
        };
        match name {
            "--model" if model.is_none() => model = Some(PathBuf::from(value)),
            "--output" | "--against" if other.is_none() => other = Some(PathBuf::from(value)),
            "--source" if options.source.is_none() => {
                options.source = Some(utf8()?.into());
            }
            "--source-revision" if options.source_revision.is_none() => {
                options.source_revision = Some(utf8()?.into());
            }
            "--snapshot-dir" if options.snapshot_dir.is_none() => {
                options.snapshot_dir = Some(PathBuf::from(value));
            }
            "--max-file-bytes" if !file_limit_set => {
                options.limits.max_file_bytes = utf8()?
                    .parse::<u64>()
                    .ok()
                    .filter(|&limit| limit > 0)
                    .ok_or("--max-file-bytes requires a positive byte count (u64)")?;
                file_limit_set = true;
            }
            _ => return Err(format!("duplicate option {name}")),
        }
    }
    let model = model.ok_or("missing required option --model")?;
    if convert && other.is_none() {
        return Err("missing required option --output".into());
    }
    Ok(Some(Arguments {
        command,
        model,
        other,
        options,
    }))
}

fn run(args: Arguments) -> Result<(), Box<dyn std::error::Error>> {
    let Arguments {
        command,
        model,
        other,
        options,
    } = args;
    let mut out = io::stdout().lock();
    if command == "validate" {
        if let Some(source) = &other {
            let report = checkpoint::verify(source, &model, &options)?;
            writeln!(
                out,
                "Valid RIF 1.1, {} tensors, {} bytes, exact checkpoint comparison passed",
                report.rif_tensors, report.rif_bytes
            )?;
            return Ok(());
        }
    }
    if command == "convert" {
        let report = checkpoint::convert(&model, &other.expect("parsed --output"), &options)?;
        writeln!(
            out,
            "Converted {} source tensors in {} shard(s) to {} RIF tensors, exact payload comparison passed",
            report.source_tensors, report.shard_count, report.rif_tensors,
        )?;
        let weight_format = if report.gguf_io.is_some() {
            "GGUF file"
        } else {
            "safetensors files"
        };
        writeln!(
            out,
            "Source {} bytes ({} in {weight_format}, {} payload), RIF {} bytes, {:.3} seconds",
            report.source_bytes,
            report.source_weight_file_bytes,
            report.source_payload_bytes,
            report.rif_bytes,
            report.elapsed.as_secs_f64(),
        )?;
        if let Some(io) = report.gguf_io {
            writeln!(
                out,
                "GGUF snapshot {} bytes read and written; snapshot planning {} bytes/{} seeks, write {} bytes/{} seeks, verification {} bytes/{} seeks; staged RIF {} bytes written and read",
                report.source_bytes, io.planning.bytes, io.planning.seeks, io.writing.bytes,
                io.writing.seeks, io.verifying.bytes, io.verifying.seeks, report.rif_bytes,
            )?;
            if let Some(phases) = io.publication {
                let millis = |time: std::time::Duration| time.as_secs_f64() * 1000.0;
                writeln!(
                    out,
                    "GGUF timings ms: capture={:.3} plan={:.3} write={:.3} sync={:.3} verify={:.3} publish={:.3} write_rows={:.3} verify_rows={:.3} plan_seeks={:.3} write_seeks={:.3} verify_seeks={:.3}",
                    millis(io.capture_time), millis(io.planning_time), millis(phases.writing),
                    millis(phases.syncing), millis(phases.verifying), millis(phases.publishing),
                    millis(io.writing.row_time), millis(io.verifying.row_time),
                    millis(io.planning.seek_time), millis(io.writing.seek_time),
                    millis(io.verifying.seek_time),
                )?;
            }
        }
        return Ok(());
    }
    let model =
        RifReader::open_with_limits(&model, options.limits, options.snapshot_dir.as_deref())
            .map_err(|error| format!("{model:?}: {error}"))?;
    let index = model.index();
    if command == "validate" {
        writeln!(
            out,
            "Valid RIF 1.1, {} tensors, {} bytes",
            index.tensors().len(),
            index.file_len()
        )?;
        return Ok(());
    }
    let metadata = index.metadata();
    writeln!(out, "RIF 1.1, {} bytes", index.file_len())?;
    writeln!(
        out,
        "Architecture {:?}, configuration version {}",
        metadata.architecture, metadata.configuration_version
    )?;
    match index
        .sections()
        .iter()
        .find(|section| section.id == TOKENIZER)
    {
        Some(section) => writeln!(
            out,
            "Tokenizer section present ({} bytes). Execution compatibility unchecked.",
            section.len
        )?,
        None => writeln!(out, "Tokenizer section absent.")?,
    }
    writeln!(
        out,
        "Configuration {:?}",
        serde_json::to_string(&metadata.configuration)?
    )?;
    writeln!(
        out,
        "Provenance {:?}",
        serde_json::to_string(&metadata.provenance)?
    )?;
    writeln!(out, "SECTION\tREQUIRED\tOFFSET\tBYTES")?;
    for section in index.sections() {
        writeln!(
            out,
            "{:#x}\t{}\t{}\t{}",
            section.id, section.required, section.offset, section.len
        )?;
    }
    writeln!(
        out,
        "ID\tNAME\tDTYPE\tSHAPE\tENCODING\tLAYOUT\tPAYLOAD\tSHARED_WITH\tENCODING_NAME"
    )?;
    for tensor in index.tensors() {
        writeln!(
            out,
            "{}\t{:?}\t{}\t{:?}\t{}\t{}\t{:?}\t{:?}\t{}",
            tensor.id,
            tensor.name,
            tensor.dtype,
            tensor.shape,
            tensor.encoding,
            tensor.layout,
            tensor.payload,
            tensor.shared_with,
            tensor.storage_encoding()?.name()
        )?;
    }
    Ok(())
}

fn main() -> ExitCode {
    let args = match parse() {
        Ok(Some(args)) => args,
        Ok(None) => {
            println!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        Err(error) => {
            eprintln!("engine: {error}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    match run(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("engine: {:?}", error.to_string());
            ExitCode::FAILURE
        }
    }
}
