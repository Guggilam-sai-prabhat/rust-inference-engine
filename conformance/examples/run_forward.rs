//! Execute a single uncached CPU reference forward pass on a RIF 1.1 model and
//! report load/prepare/execute timing and top logits.
use engine_backend_cpu::{CpuReferenceBackend, CpuReferenceConfig};
use engine_format::{Limits, RifReader};
use engine_models::DecoderModel;
use std::env;
use std::fs::File;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.len() < 2 {
        eprintln!(
            "usage: run_forward <model.rif> <tok0,tok1,...> [--snapshot-dir DIR] [--dump-logits PATH] [--max-weight-bytes N]"
        );
        std::process::exit(2);
    }
    let model_path = PathBuf::from(&args[0]);
    let token_ids: Vec<u32> = args[1]
        .split(',')
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<u32>())
        .collect::<Result<Vec<_>, _>>()?;

    let mut snapshot_dir: Option<PathBuf> = None;
    let mut dump_logits: Option<PathBuf> = None;
    let mut max_weight_bytes: u64 = 8 << 30;
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--snapshot-dir" => {
                i += 1;
                snapshot_dir = Some(PathBuf::from(
                    args.get(i).ok_or("--snapshot-dir requires a value")?,
                ));
            }
            "--dump-logits" => {
                i += 1;
                dump_logits = Some(PathBuf::from(
                    args.get(i).ok_or("--dump-logits requires a value")?,
                ));
            }
            "--max-weight-bytes" => {
                i += 1;
                max_weight_bytes = args
                    .get(i)
                    .ok_or("--max-weight-bytes requires a value")?
                    .parse()?;
            }
            other => return Err(format!("unexpected argument {other:?}").into()),
        }
        i += 1;
    }

    let t_open = Instant::now();
    let reader =
        RifReader::open_with_limits(&model_path, Limits::default(), snapshot_dir.as_deref())?;
    let open_s = t_open.elapsed().as_secs_f64();

    let t_prep = Instant::now();
    let backend = CpuReferenceBackend::with_config(CpuReferenceConfig {
        max_weight_bytes,
        max_context_len: 16_384,
        ..CpuReferenceConfig::default()
    });
    let model = DecoderModel::load_from_reader(reader, backend)?;
    let prep_s = t_prep.elapsed().as_secs_f64();

    let t_exec = Instant::now();
    let logits = model.forward_logits(&token_ids)?;
    let exec_s = t_exec.elapsed().as_secs_f64();

    let vocab = model.config().vocab_size;
    let seq_len = token_ids.len();
    let last_logits = &logits[(seq_len - 1) * vocab..seq_len * vocab];
    let mut ranked: Vec<(usize, f32)> = last_logits.iter().copied().enumerate().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));

    println!("profile={:?}", model.profile());
    println!(
        "layers={} hidden={} intermediate={} q_heads={} kv_heads={} head_dim={} vocab={} tied={}",
        model.config().layer_count,
        model.config().hidden_size,
        model.config().intermediate_size,
        model.config().query_heads,
        model.config().kv_heads,
        model.config().head_dim,
        vocab,
        model.config().tied_embeddings
    );
    println!(
        "unique_owners={} unique_weight_bytes={}",
        model.unique_owner_count(),
        model.unique_weight_bytes()
    );
    println!(
        "rif_open_s={open_s:.4} model_prepare_s={prep_s:.4} forward_s={exec_s:.4} seq_len={seq_len}"
    );
    print!("last_pos_top5=");
    for (rank, (tok, val)) in ranked.iter().take(5).enumerate() {
        if rank > 0 {
            print!(", ");
        }
        print!("{tok}:{val:.6}");
    }
    println!();

    if let Some(path) = dump_logits {
        let mut file = File::create(path)?;
        for &v in &logits {
            file.write_all(&v.to_le_bytes())?;
        }
    }
    Ok(())
}
