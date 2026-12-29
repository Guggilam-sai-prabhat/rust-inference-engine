//! Execute a single-model CPU forward pass on a RIF 1.1 model and report
//! load/prepare/execute timing, kernel selection, top logits, optional trace
//! dumps, optional cached/prefill parity, optional greedy steps, and optional
//! single-model KV cache invariant verification.
#![forbid(unsafe_code)]

use engine_backend::{Backend, KvCache, KvCacheConfig, SequenceId};
use engine_backend_cpu::{
    CpuAttentionAlgorithm, CpuBackend, CpuBackendConfig, CpuExecutionMode, CpuKvCacheLayout,
    CpuReferenceConfig, DEFAULT_ATTENTION_TILE_SIZE,
};
use engine_format::{Limits, RifReader};
use engine_models::{
    DecoderModel, HybridCachePolicy, LayerRoutingTrace, VocabStreamingMode, WeightResidencyConfig,
    WeightResidencyPolicy,
};
use serde_json::json;
use std::env;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::time::Instant;

fn argmax(logits: &[f32]) -> u32 {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = idx;
        }
    }
    best_idx as u32
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.len() < 2 {
        eprintln!(
            "usage: run_forward <model.rif> <tok0,tok1,...> [--snapshot-dir DIR] [--dump-logits PATH] [--dump-routing PATH] [--moe-per-token] [--weight-residency resident|mapped|streaming|hybrid] [--weight-memory-budget N | --max-weight-bytes N] [--weight-prefetch-depth N] [--hybrid-cache-policy pinned|lru|expert-aware] [--vocab-streaming auto|full|tiled] [--range-embedding on|off] [--trace-dir DIR] [--optimized-threads N] [--threads-prefill N] [--threads-decode N] [--kv-layout head-major|token-major] [--attn-algo auto|scalar|simd|tiled] [--attn-tile N] [--grouped-proj on|off] [--dump-cached-logits PATH] [--dump-prefill-logits PATH] [--skip-uncached] [--greedy-steps N] [--verify-kv-invariants] [--dump-report PATH]"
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
    let mut dump_routing: Option<PathBuf> = None;
    let mut moe_per_token = false;
    let mut trace_dir: Option<PathBuf> = None;
    let mut dump_cached: Option<PathBuf> = None;
    let mut dump_prefill: Option<PathBuf> = None;
    let mut dump_report: Option<PathBuf> = None;
    let mut optimized_threads: Option<usize> = None;
    let mut prefill_threads: Option<usize> = None;
    let mut decode_threads: Option<usize> = None;
    let mut kv_layout = CpuKvCacheLayout::HeadMajor;
    let mut attn_algo = CpuAttentionAlgorithm::Auto;
    let mut attn_tile = DEFAULT_ATTENTION_TILE_SIZE;
    let mut grouped_proj = true;
    let mut skip_uncached = false;
    let mut greedy_steps = 0usize;
    let mut verify_kv_invariants = false;
    let mut max_weight_bytes: u64 = 8 << 30;
    let mut weight_budget_explicit = false;
    let mut residency_policy = WeightResidencyPolicy::Resident;
    let mut prefetch_depth: Option<usize> = None;
    let mut hybrid_cache_policy = HybridCachePolicy::StablePinned;
    let mut vocab_streaming_mode: Option<VocabStreamingMode> = None;
    let mut range_embedding: Option<bool> = None;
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
            "--dump-routing" => {
                i += 1;
                dump_routing = Some(PathBuf::from(
                    args.get(i).ok_or("--dump-routing requires a value")?,
                ));
            }
            "--moe-per-token" => {
                moe_per_token = true;
            }
            "--dump-cached-logits" => {
                i += 1;
                dump_cached = Some(
                    args.get(i)
                        .ok_or("--dump-cached-logits requires a value")?
                        .into(),
                );
            }
            "--dump-prefill-logits" => {
                i += 1;
                dump_prefill = Some(
                    args.get(i)
                        .ok_or("--dump-prefill-logits requires a value")?
                        .into(),
                );
            }
            "--dump-report" => {
                i += 1;
                dump_report = Some(args.get(i).ok_or("--dump-report requires a value")?.into());
            }
            "--trace-dir" => {
                i += 1;
                trace_dir = Some(args.get(i).ok_or("--trace-dir requires a value")?.into());
            }
            "--optimized-threads" => {
                i += 1;
                let threads = args
                    .get(i)
                    .ok_or("--optimized-threads requires a value")?
                    .parse()?;
                if threads == 0 {
                    return Err("--optimized-threads must be positive".into());
                }
                optimized_threads = Some(threads);
            }
            "--threads-prefill" => {
                i += 1;
                prefill_threads = Some(
                    args.get(i)
                        .ok_or("--threads-prefill requires a value")?
                        .parse()?,
                );
            }
            "--threads-decode" => {
                i += 1;
                decode_threads = Some(
                    args.get(i)
                        .ok_or("--threads-decode requires a value")?
                        .parse()?,
                );
            }
            "--kv-layout" => {
                i += 1;
                let val = args.get(i).ok_or("--kv-layout requires a value")?;
                kv_layout = CpuKvCacheLayout::parse_str(val)
                    .ok_or_else(|| format!("unknown --kv-layout {val:?}"))?;
            }
            "--attn-algo" => {
                i += 1;
                let val = args.get(i).ok_or("--attn-algo requires a value")?;
                attn_algo = CpuAttentionAlgorithm::parse_str(val)
                    .ok_or_else(|| format!("unknown --attn-algo {val:?}"))?;
            }
            "--attn-tile" => {
                i += 1;
                attn_tile = args.get(i).ok_or("--attn-tile requires a value")?.parse()?;
            }
            "--grouped-proj" => {
                i += 1;
                let val = args.get(i).ok_or("--grouped-proj requires a value")?;
                grouped_proj = match val.as_str() {
                    "on" | "true" | "1" => true,
                    "off" | "false" | "0" => false,
                    other => return Err(format!("unknown --grouped-proj {other:?}").into()),
                };
            }
            "--skip-uncached" => {
                skip_uncached = true;
            }
            "--greedy-steps" => {
                i += 1;
                greedy_steps = args
                    .get(i)
                    .ok_or("--greedy-steps requires a value")?
                    .parse()?;
            }
            "--verify-kv-invariants" => {
                verify_kv_invariants = true;
            }
            "--max-weight-bytes" | "--weight-memory-budget" => {
                i += 1;
                max_weight_bytes = args
                    .get(i)
                    .ok_or("--weight-memory-budget requires a value")?
                    .parse()?;
                weight_budget_explicit = true;
            }
            "--weight-residency" => {
                i += 1;
                let val = args.get(i).ok_or("--weight-residency requires a value")?;
                residency_policy = WeightResidencyPolicy::parse_str(val)
                    .ok_or_else(|| format!("unknown --weight-residency {val:?}"))?;
            }
            "--weight-prefetch-depth" => {
                i += 1;
                prefetch_depth = Some(
                    args.get(i)
                        .ok_or("--weight-prefetch-depth requires a value")?
                        .parse()?,
                );
            }
            "--hybrid-cache-policy" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or("--hybrid-cache-policy requires a value")?;
                hybrid_cache_policy = HybridCachePolicy::parse_str(val)
                    .ok_or_else(|| format!("unknown --hybrid-cache-policy {val:?}"))?;
            }
            "--vocab-streaming" => {
                i += 1;
                let val = args.get(i).ok_or("--vocab-streaming requires a value")?;
                vocab_streaming_mode = Some(match val.as_str() {
                    "auto" => VocabStreamingMode::Auto,
                    "full" => VocabStreamingMode::FullTensorOnly,
                    "tiled" => VocabStreamingMode::ForceTiled,
                    other => return Err(format!("unknown --vocab-streaming {other:?}").into()),
                });
            }
            "--range-embedding" => {
                i += 1;
                let val = args.get(i).ok_or("--range-embedding requires a value")?;
                range_embedding = Some(match val.as_str() {
                    "on" | "true" | "1" => true,
                    "off" | "false" | "0" => false,
                    other => return Err(format!("unknown --range-embedding {other:?}").into()),
                });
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
    let base = CpuReferenceConfig {
        max_weight_bytes,
        max_context_len: 16_384,
        ..CpuReferenceConfig::default()
    };
    let config = if let Some(threads) = optimized_threads {
        let mut cfg = CpuBackendConfig {
            max_weight_bytes: base.max_weight_bytes,
            max_context_len: base.max_context_len,
            ..CpuBackendConfig::default()
        }
        .with_threads(threads)
        .with_mode(CpuExecutionMode::Optimized)
        .with_kv_cache_layout(kv_layout)
        .with_attention_algorithm(attn_algo)
        .with_attention_tile_size(attn_tile)
        .with_grouped_projections(grouped_proj);
        if let Some(pt) = prefill_threads {
            cfg = cfg.with_prefill_threads(pt);
        }
        if let Some(dt) = decode_threads {
            cfg = cfg.with_decode_threads(dt);
        }
        cfg
    } else {
        base.into()
    };
    let mut residency_cfg = match residency_policy {
        WeightResidencyPolicy::Resident => WeightResidencyConfig::resident(),
        WeightResidencyPolicy::Mapped => WeightResidencyConfig::mapped(),
        WeightResidencyPolicy::Streaming => WeightResidencyConfig::streaming(max_weight_bytes),
        WeightResidencyPolicy::Hybrid => WeightResidencyConfig::hybrid(max_weight_bytes)
            .with_hybrid_cache_policy(hybrid_cache_policy),
    };
    if weight_budget_explicit {
        residency_cfg = residency_cfg.with_budget(max_weight_bytes);
    }
    if let Some(d) = prefetch_depth {
        residency_cfg = residency_cfg.with_prefetch_depth(d);
    }
    if let Some(vs) = vocab_streaming_mode {
        residency_cfg = residency_cfg.with_vocab_streaming_mode(vs);
    }
    if let Some(re) = range_embedding {
        residency_cfg = residency_cfg.with_range_embedding_lookup(re);
    }
    let model = DecoderModel::load_from_reader_with_residency(
        reader,
        &residency_cfg,
        CpuBackend::with_config(config),
    )?;
    let prep_s = t_prep.elapsed().as_secs_f64();

    let vocab = model.config().vocab_size;
    let seq_len = token_ids.len();

    let mut exec_s = 0.0f64;
    let mut last_logits_vec: Vec<f32> = Vec::new();
    let mut captured_routing: Vec<LayerRoutingTrace> = Vec::new();
    if !skip_uncached {
        let t_exec = Instant::now();
        let logits = if moe_per_token {
            model.forward_moe_per_token_last_logits(&token_ids)?
        } else if trace_dir.is_some() || dump_routing.is_some() {
            if let Some(ref directory) = trace_dir {
                std::fs::create_dir_all(directory)?;
            }
            let layers = model.config().layer_count;
            let mut status_tensor: Result<(), Box<dyn std::error::Error>> = Ok(());
            let mut status_expert: Result<(), Box<dyn std::error::Error>> = Ok(());
            let values = model.forward_observed_logits_with_routing(
                &token_ids,
                |layer, name, tensor| {
                    let Some(ref directory) = trace_dir else {
                        return;
                    };
                    if status_tensor.is_err()
                        || layer.is_some_and(|i| ![0, layers / 2, layers - 1].contains(&i))
                    {
                        return;
                    }
                    let filename = layer.map_or_else(
                        || format!("{name}.f32"),
                        |i| format!("layer_{i}.{name}.f32"),
                    );
                    status_tensor = (|| {
                        let vals = model.backend().tensor_to_f32_vec(tensor)?;
                        Ok(write_f32(directory.join(filename), &vals)?)
                    })();
                },
                |trace| {
                    if dump_routing.is_some() {
                        captured_routing.push(trace);
                    }
                },
                |layer, expert_id, name, tensor| {
                    let Some(ref directory) = trace_dir else {
                        return;
                    };
                    if status_expert.is_err() || ![0, layers / 2, layers - 1].contains(&layer) {
                        return;
                    }
                    let filename = format!("layer_{layer}.expert_{expert_id}.{name}.f32");
                    status_expert = (|| {
                        let vals = model.backend().tensor_to_f32_vec(tensor)?;
                        Ok(write_f32(directory.join(filename), &vals)?)
                    })();
                },
            )?;
            status_tensor?;
            status_expert?;
            values
        } else {
            model.forward_logits(&token_ids)?
        };
        exec_s = t_exec.elapsed().as_secs_f64();
        last_logits_vec = if moe_per_token {
            logits.clone()
        } else {
            logits[(seq_len - 1) * vocab..seq_len * vocab].to_vec()
        };
        if let Some(path) = dump_logits {
            write_f32(path, &logits)?;
        }
        if let Some(path) = dump_routing {
            let routing_json: Vec<_> = captured_routing
                .iter()
                .map(|t| {
                    json!({
                        "layer_index": t.layer_index,
                        "num_tokens": t.num_tokens,
                        "expert_count": t.expert_count,
                        "experts_per_token": t.experts_per_token,
                        "router_logits": t.router_logits,
                        "routing_probs": t.routing_probs,
                        "selected_experts": t.selected_experts,
                        "selected_weights": t.selected_weights,
                        "weight_sums": t.weight_sums,
                        "expert_token_counts": t.expert_token_counts,
                    })
                })
                .collect();
            std::fs::write(path, serde_json::to_string_pretty(&routing_json)? + "\n")?;
        }
    }

    if let Some(path) = dump_cached {
        let mut cache = model.create_kv_cache(Some(seq_len), Default::default())?;
        let mut cached = model.prefill(&token_ids[..1], &mut cache)?;
        for &token in &token_ids[1..] {
            cached.extend(model.decode_token(token, &mut cache)?);
        }
        if last_logits_vec.is_empty() {
            last_logits_vec = cached[(seq_len - 1) * vocab..seq_len * vocab].to_vec();
        }
        write_f32(path, &cached)?;
    }

    let mut greedy_ids: Vec<u32> = Vec::new();
    if dump_prefill.is_some() || greedy_steps > 0 {
        let total_cap = seq_len + greedy_steps + 4;
        let mut cache = model.create_kv_cache(
            Some(total_cap),
            KvCacheConfig::default().with_initial_capacity(total_cap),
        )?;
        let t_pre = Instant::now();
        let mut logits = model.prefill(&token_ids, &mut cache)?;
        if exec_s == 0.0 {
            exec_s = t_pre.elapsed().as_secs_f64();
        }
        if last_logits_vec.is_empty() {
            last_logits_vec = logits.clone();
        }
        if let Some(path) = dump_prefill {
            write_f32(path, &logits)?;
        }
        for step in 0..greedy_steps {
            let next = argmax(&logits);
            greedy_ids.push(next);
            if step + 1 < greedy_steps {
                logits = model.decode_token(next, &mut cache)?;
            }
        }
    }

    let mut kv_invariants = None;
    if verify_kv_invariants {
        let p_short = &token_ids[..seq_len.min(6)];
        let p_alt: Vec<u32> = p_short
            .iter()
            .enumerate()
            .map(|(idx, &t)| {
                if idx == 0 {
                    t
                } else {
                    (t + 13) % (vocab as u32)
                }
            })
            .collect();
        let next_tok = token_ids.get(p_short.len()).copied().unwrap_or(10);

        // 1. Reset & reuse bit-exact check.
        let mut c1 = model.create_kv_cache(Some(32), KvCacheConfig::default())?;
        let pre_a = model.prefill(p_short, &mut c1)?;
        let dec_a = model.decode_token(next_tok, &mut c1)?;
        let logical_bytes_per_tok = c1.spec().bytes_per_token()?;
        let stats_before_reset = c1.memory_stats();
        c1.reset();
        let reset_seq_len = c1.seq_len();
        let pre_b = model.prefill(p_short, &mut c1)?;
        let dec_b = model.decode_token(next_tok, &mut c1)?;
        let reset_reuse_bit_exact = pre_a
            .iter()
            .zip(&pre_b)
            .all(|(x, y)| x.to_bits() == y.to_bits())
            && dec_a
                .iter()
                .zip(&dec_b)
                .all(|(x, y)| x.to_bits() == y.to_bits());

        // 2. Sequence isolation between two independent SequenceId caches.
        let default_budget = KvCacheConfig::default().max_memory_bytes;
        let mut sa = model.create_kv_cache(
            Some(32),
            KvCacheConfig::for_sequence(SequenceId(101), default_budget),
        )?;
        let mut sb = model.create_kv_cache(
            Some(32),
            KvCacheConfig::for_sequence(SequenceId(202), default_budget),
        )?;
        let _ = model.prefill(p_short, &mut sa)?;
        let _ = model.prefill(&p_alt, &mut sb)?;
        let iso_dec = model.decode_token(next_tok, &mut sa)?;
        let sequence_isolation_bit_exact = iso_dec
            .iter()
            .zip(&dec_a)
            .all(|(x, y)| x.to_bits() == y.to_bits());

        // 3. Context capacity enforcement.
        let mut c_ctx = model.create_kv_cache(Some(2), KvCacheConfig::default())?;
        let ctx_err = model
            .prefill(p_short, &mut c_ctx)
            .err()
            .map(|e| e.to_string());
        let ctx_rejected_and_clean = ctx_err.is_some() && c_ctx.seq_len() == 0;

        // 4. Memory budget enforcement (allow only 2 tokens).
        let budget_2tok = logical_bytes_per_tok * 2;
        let budget_res = model.create_kv_cache(
            Some(32),
            KvCacheConfig::with_budget(budget_2tok).with_initial_capacity(2),
        );
        let (budget_rejected_and_clean, budget_err) = match budget_res {
            Err(e) => (true, Some(e.to_string())),
            Ok(mut c_b) => {
                let err = model
                    .prefill(p_short, &mut c_b)
                    .err()
                    .map(|e| e.to_string());
                (err.is_some() && c_b.seq_len() == 0, err)
            }
        };

        // 5. Atomic rollback after injected out-of-bounds token failure.
        let mut c_rb = model.create_kv_cache(Some(32), KvCacheConfig::default())?;
        let _ = model.prefill(p_short, &mut c_rb)?;
        let len_before = c_rb.seq_len();
        let rb_err = model
            .decode_token(vocab as u32 + 999, &mut c_rb)
            .err()
            .map(|e| e.to_string());
        let len_after = c_rb.seq_len();
        let dec_after_rb = model.decode_token(next_tok, &mut c_rb)?;
        let rollback_bit_exact = rb_err.is_some()
            && len_before == len_after
            && dec_after_rb
                .iter()
                .zip(&dec_a)
                .all(|(x, y)| x.to_bits() == y.to_bits());

        kv_invariants = Some(json!({
            "logical_bytes_per_token": logical_bytes_per_tok,
            "utilized_bytes_at_seq_len": stats_before_reset.utilized_bytes,
            "allocated_bytes": stats_before_reset.allocated_bytes,
            "reset_seq_len": reset_seq_len,
            "reset_reuse_bit_exact": reset_reuse_bit_exact,
            "sequence_isolation_bit_exact": sequence_isolation_bit_exact,
            "context_limit_rejected_and_clean": ctx_rejected_and_clean,
            "context_limit_error": ctx_err,
            "memory_budget_rejected_and_clean": budget_rejected_and_clean,
            "memory_budget_error": budget_err,
            "rollback_error": rb_err,
            "rollback_len_preserved": len_before == len_after,
            "rollback_bit_exact": rollback_bit_exact,
        }));
    }

    let mut ranked: Vec<(usize, f32)> = last_logits_vec.iter().copied().enumerate().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));

    let krep = model.backend().kernel_report();
    println!(
        "profile={:?} cpu_mode={:?} tier={} kv_layout={} attn_algo={} attn_tile={} grouped_proj={}",
        model.profile(),
        model.backend().execution_mode(),
        krep.active_tier,
        krep.kv_cache_layout,
        krep.attention_algorithm,
        krep.attention_tile_size,
        krep.grouped_projections_enabled,
    );
    let shared_output_handle = match (
        model.try_resident_token_embedding(),
        model.try_resident_output_weight(),
    ) {
        (Some(emb), Some(out)) => emb.ptr_eq(out),
        _ => model.has_shared_output_owner(),
    };
    let rstats = model.residency_stats();
    println!("shared_output_handle={shared_output_handle}");
    println!(
        "residency={} budget={} peak_resident_bytes={} mapped_virtual_bytes={} bytes_read={} prefetch_hits={}",
        rstats.selected_policy,
        rstats.configured_budget_bytes,
        rstats.peak_explicitly_resident_bytes,
        rstats.mapped_virtual_bytes,
        rstats.user_space_bytes_read,
        rstats.prefetch_hits,
    );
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
        "unique_owners={} unique_weight_bytes={} transformed_weight_bytes={}",
        model.unique_owner_count(),
        model.unique_weight_bytes(),
        krep.transformed_weight_bytes,
    );
    println!(
        "rif_open_s={open_s:.4} model_prepare_s={prep_s:.4} forward_s={exec_s:.4} seq_len={seq_len}"
    );
    if !ranked.is_empty() {
        print!("last_pos_top5=");
        for (rank, (tok, val)) in ranked.iter().take(5).enumerate() {
            if rank > 0 {
                print!(", ");
            }
            print!("{tok}:{val:.6}");
        }
        println!();
    }
    if !greedy_ids.is_empty() {
        println!("greedy_ids={greedy_ids:?}");
    }

    if let Some(path) = dump_report {
        let mut residency_map = serde_json::Map::new();
        residency_map.insert(
            "requested_policy".into(),
            json!(rstats.requested_policy.as_str()),
        );
        residency_map.insert(
            "selected_policy".into(),
            json!(rstats.selected_policy.as_str()),
        );
        residency_map.insert(
            "hybrid_cache_policy".into(),
            json!(rstats.hybrid_cache_policy.as_str()),
        );
        residency_map.insert("source_kind".into(), json!(rstats.source_kind.as_str()));
        residency_map.insert(
            "layer_granularity".into(),
            json!(rstats.layer_granularity.as_str()),
        );
        residency_map.insert(
            "range_embedding_enabled".into(),
            json!(rstats.range_embedding_enabled),
        );
        residency_map.insert(
            "tiled_vocab_active".into(),
            json!(rstats.tiled_vocab_active),
        );
        residency_map.insert("vocab_tile_rows".into(), json!(rstats.vocab_tile_rows));
        residency_map.insert(
            "effective_prefetch_depth".into(),
            json!(rstats.effective_prefetch_depth),
        );
        residency_map.insert(
            "total_model_weight_bytes".into(),
            json!(rstats.total_model_weight_bytes),
        );
        residency_map.insert(
            "minimum_feasible_budget_bytes".into(),
            json!(rstats.minimum_feasible_budget_bytes),
        );
        residency_map.insert(
            "configured_budget_bytes".into(),
            json!(rstats.configured_budget_bytes),
        );
        residency_map.insert(
            "permanently_resident_bytes".into(),
            json!(rstats.permanently_resident_bytes),
        );
        residency_map.insert(
            "pinned_owner_count".into(),
            json!(rstats.pinned_owner_count),
        );
        residency_map.insert(
            "pinned_layer_count".into(),
            json!(rstats.pinned_layer_count),
        );
        residency_map.insert(
            "peak_explicitly_resident_bytes".into(),
            json!(rstats.peak_explicitly_resident_bytes),
        );
        residency_map.insert(
            "peak_active_lease_bytes".into(),
            json!(rstats.peak_active_lease_bytes),
        );
        residency_map.insert(
            "peak_in_flight_bytes".into(),
            json!(rstats.peak_in_flight_bytes),
        );
        residency_map.insert(
            "peak_io_buffer_bytes".into(),
            json!(rstats.peak_io_buffer_bytes),
        );
        residency_map.insert(
            "mapped_virtual_bytes".into(),
            json!(rstats.mapped_virtual_bytes),
        );
        residency_map.insert("acquisitions".into(), json!(rstats.acquisitions));
        residency_map.insert("cache_hits".into(), json!(rstats.cache_hits));
        residency_map.insert("cache_hit_bytes".into(), json!(rstats.cache_hit_bytes));
        residency_map.insert("cache_misses".into(), json!(rstats.cache_misses));
        residency_map.insert("cache_miss_bytes".into(), json!(rstats.cache_miss_bytes));
        residency_map.insert("evictions".into(), json!(rstats.evictions));
        residency_map.insert("evicted_bytes".into(), json!(rstats.evicted_bytes));
        residency_map.insert(
            "requested_weight_bytes".into(),
            json!(rstats.requested_weight_bytes),
        );
        residency_map.insert(
            "user_space_bytes_read".into(),
            json!(rstats.user_space_bytes_read),
        );
        residency_map.insert("io_read_ops".into(), json!(rstats.io_read_ops));
        residency_map.insert(
            "coalesced_read_runs".into(),
            json!(rstats.coalesced_read_runs),
        );
        residency_map.insert(
            "prefetch_requests_scheduled".into(),
            json!(rstats.prefetch_requests_scheduled),
        );
        residency_map.insert(
            "prefetch_requests_completed".into(),
            json!(rstats.prefetch_requests_completed),
        );
        residency_map.insert("prefetch_hits".into(), json!(rstats.prefetch_hits));
        residency_map.insert("prefetch_misses".into(), json!(rstats.prefetch_misses));
        residency_map.insert(
            "prefetch_hit_rate_pct".into(),
            json!(rstats.prefetch_hit_rate_pct()),
        );
        residency_map.insert(
            "prefetch_wasted_bytes".into(),
            json!(rstats.prefetch_wasted_bytes),
        );
        residency_map.insert(
            "foreground_load_ms".into(),
            json!(rstats.foreground_load_ns as f64 / 1e6),
        );
        residency_map.insert(
            "prefetch_wait_ms".into(),
            json!(rstats.prefetch_wait_ns as f64 / 1e6),
        );
        residency_map.insert(
            "background_io_ms".into(),
            json!(rstats.background_io_ns as f64 / 1e6),
        );
        residency_map.insert(
            "overlapped_io_ms".into(),
            json!(rstats.overlapped_io_ns as f64 / 1e6),
        );
        residency_map.insert(
            "snapshot_creation_s".into(),
            json!(rstats.open_timings.snapshot_creation.as_secs_f64()),
        );
        residency_map.insert(
            "validation_s".into(),
            json!(rstats.open_timings.validation.as_secs_f64()),
        );
        residency_map.insert(
            "model_prepare_s".into(),
            json!(rstats.model_prepare_ns as f64 / 1e9),
        );
        residency_map.insert(
            "shared_model_weight_bytes".into(),
            json!(rstats.shared_model_weight_bytes),
        );
        residency_map.insert(
            "router_weight_bytes".into(),
            json!(rstats.router_weight_bytes),
        );
        residency_map.insert(
            "total_expert_weight_bytes".into(),
            json!(rstats.total_expert_weight_bytes),
        );
        residency_map.insert(
            "currently_resident_expert_bytes".into(),
            json!(rstats.currently_resident_expert_bytes),
        );
        residency_map.insert(
            "actively_leased_expert_bytes".into(),
            json!(rstats.actively_leased_expert_bytes),
        );
        residency_map.insert(
            "prefetched_expert_bytes".into(),
            json!(rstats.prefetched_expert_bytes),
        );
        residency_map.insert(
            "evictable_expert_cache_bytes".into(),
            json!(rstats.evictable_expert_cache_bytes),
        );
        residency_map.insert(
            "peak_resident_expert_bytes".into(),
            json!(rstats.peak_resident_expert_bytes),
        );
        residency_map.insert(
            "expert_acquisitions".into(),
            json!(rstats.expert_acquisitions),
        );
        residency_map.insert("expert_cache_hits".into(), json!(rstats.expert_cache_hits));
        residency_map.insert(
            "expert_cache_hit_bytes".into(),
            json!(rstats.expert_cache_hit_bytes),
        );
        residency_map.insert(
            "expert_cache_misses".into(),
            json!(rstats.expert_cache_misses),
        );
        residency_map.insert(
            "expert_cache_miss_bytes".into(),
            json!(rstats.expert_cache_miss_bytes),
        );
        residency_map.insert(
            "expert_cache_hit_rate_pct".into(),
            json!(rstats.expert_cache_hit_rate_pct()),
        );
        residency_map.insert(
            "expert_byte_hit_rate_pct".into(),
            json!(rstats.expert_byte_hit_rate_pct()),
        );
        residency_map.insert("expert_evictions".into(), json!(rstats.expert_evictions));
        residency_map.insert(
            "expert_evicted_bytes".into(),
            json!(rstats.expert_evicted_bytes),
        );
        residency_map.insert(
            "expert_storage_bytes_read".into(),
            json!(rstats.expert_storage_bytes_read),
        );
        residency_map.insert(
            "expert_acquisition_ms".into(),
            json!(rstats.expert_acquisition_ns as f64 / 1e6),
        );
        residency_map.insert(
            "expert_prefetch_wait_ms".into(),
            json!(rstats.expert_prefetch_wait_ns as f64 / 1e6),
        );
        let residency_json = serde_json::Value::Object(residency_map);
        let moe_json = model.moe_stats().map(|m| {
            json!({
                "layer_count": m.layer_count,
                "expert_count": m.expert_count,
                "experts_per_token": m.experts_per_token,
                "moe_layer_invocations": m.moe_layer_invocations,
                "tokens_routed": m.tokens_routed,
                "total_expert_assignments": m.total_expert_assignments,
                "expert_ffns_executed": m.expert_ffns_executed,
                "unused_experts_skipped": m.unused_experts_skipped,
                "expert_param_bytes_processed": m.expert_param_bytes_processed,
                "router_projection_ms": m.router_projection_ns as f64 / 1e6,
                "topk_selection_ms": m.topk_selection_ns as f64 / 1e6,
                "token_dispatch_ms": m.token_dispatch_ns as f64 / 1e6,
                "expert_compute_ms": m.expert_compute_ns as f64 / 1e6,
                "expert_aggregation_ms": m.expert_aggregation_ns as f64 / 1e6,
                "peak_routing_buffer_bytes": m.peak_routing_buffer_bytes,
                "peak_gather_scatter_buffer_bytes": m.peak_gather_scatter_buffer_bytes,
                "peak_expert_accum_buffer_bytes": m.peak_expert_accum_buffer_bytes,
                "layer_expert_executions": m.layer_expert_executions,
                "layer_expert_tokens": m.layer_expert_tokens,
            })
        });

        let report = json!({
            "profile": format!("{:?}", model.profile()),
            "is_moe": model.config().is_moe(),
            "moe": moe_json,
            "cpu_mode": krep.execution_mode.as_str(),
            "active_tier": krep.active_tier.as_str(),
            "best_hardware_tier": krep.capabilities.best_hardware_tier.as_str(),
            "worker_count": krep.worker_count,
            "prefill_threads": krep.prefill_threads,
            "decode_threads": krep.decode_threads,
            "kv_cache_layout": krep.kv_cache_layout.as_str(),
            "attention_algorithm": krep.attention_algorithm.as_str(),
            "attention_tile_size": krep.attention_tile_size,
            "grouped_projections_enabled": krep.grouped_projections_enabled,
            "shared_output_handle": shared_output_handle,
            "residency": residency_json,
            "unique_owners": model.unique_owner_count(),
            "unique_weight_bytes": model.unique_weight_bytes(),
            "dense_weight_bytes": model.dense_weight_bytes(),
            "quantized_weight_bytes": model.quantized_weight_bytes(),
            "transformed_weight_bytes": krep.transformed_weight_bytes,
            "peak_temp_buffer_bytes": krep.peak_temp_buffer_bytes,
            "peak_worker_scratch_bytes": krep.peak_worker_scratch_bytes,
            "peak_attention_scratch_bytes": krep.peak_attention_scratch_bytes,
            "rope_table_bytes": krep.rope_table_bytes,
            "buffer_pool_peak_bytes": krep.buffer_pool_peak_bytes,
            "buffer_pool_reuse_hits": krep.buffer_pool_reuse_hits,
            "buffer_pool_alloc_misses": krep.buffer_pool_alloc_misses,
            "quant_matvec": krep.quant_matvec.iter().map(|(e, k)| (e.name(), *k)).collect::<std::collections::BTreeMap<_, _>>(),
            "quant_matmul": krep.quant_matmul.iter().map(|(e, k)| (e.name(), *k)).collect::<std::collections::BTreeMap<_, _>>(),
            "rms_norm_kernels": krep.rms_norm_kernels.iter().map(|(d, k)| (d.as_str(), *k)).collect::<std::collections::BTreeMap<_, _>>(),
            "swiglu_kernel": krep.swiglu_kernel,
            "rope_kernel": krep.rope_kernel,
            "add_kernel": krep.add_kernel,
            "rif_open_s": open_s,
            "model_prepare_s": prep_s,
            "forward_s": exec_s,
            "seq_len": seq_len,
            "greedy_ids": greedy_ids,
            "kv_invariants": kv_invariants,
        });
        std::fs::write(path, serde_json::to_string_pretty(&report)? + "\n")?;
    }
    Ok(())
}

fn write_f32(path: PathBuf, values: &[f32]) -> std::io::Result<()> {
    let mut file = BufWriter::new(File::create(path)?);
    for value in values {
        file.write_all(&value.to_le_bytes())?;
    }
    file.flush()
}
