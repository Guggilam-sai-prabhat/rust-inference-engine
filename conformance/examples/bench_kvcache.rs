//! Real-model Milestone 3 parity and context-length benchmark harness.
//!
//! Subcommands:
//!   bench_kvcache parity --model <RIF> --prompt <TEXT> --steps <N> [--snapshot-dir <DIR>]
//!   bench_kvcache context --model <RIF> --mode <cached|uncached> --prompt-len <N>
//!                         --decode-steps <N> [--snapshot-dir <DIR>]

use engine_backend::{KvCache, KvCacheConfig};
use engine_backend_cpu::{CpuReferenceBackend, CpuReferenceConfig};
use engine_format::{Limits, RifReader};
use engine_models::{
    generate, DecoderModel, GenerationConfig, GenerationExecutionMode, PromptInput,
};
use engine_sampler::{SamplingConfig, StopConfig};
use engine_tokenizer::Tokenizer;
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

fn top_k_ids(logits: &[f32], k: usize) -> Vec<u32> {
    let mut ranked: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i as u32, v))
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked.into_iter().take(k).map(|(id, _)| id).collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(subcmd) = args.first().map(String::as_str) else {
        return Err("expected subcommand: parity | context".into());
    };

    let mut model_path: Option<PathBuf> = None;
    let mut snapshot_dir: Option<PathBuf> = None;
    let mut prompt_text = String::from("Gravity is a fundamental force that");
    let mut steps = 8usize;
    let mut mode = String::from("cached");
    let mut prompt_len = 32usize;
    let mut decode_steps = 16usize;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                model_path = Some(PathBuf::from(&args[i]));
            }
            "--snapshot-dir" => {
                i += 1;
                snapshot_dir = Some(PathBuf::from(&args[i]));
            }
            "--prompt" => {
                i += 1;
                prompt_text = args[i].clone();
            }
            "--steps" => {
                i += 1;
                steps = args[i].parse()?;
            }
            "--mode" => {
                i += 1;
                mode = args[i].clone();
            }
            "--prompt-len" => {
                i += 1;
                prompt_len = args[i].parse()?;
            }
            "--decode-steps" => {
                i += 1;
                decode_steps = args[i].parse()?;
            }
            other => return Err(format!("unexpected option {other:?}").into()),
        }
        i += 1;
    }

    let model_path = model_path.ok_or("missing --model")?;

    let t_load = Instant::now();
    let mut reader =
        RifReader::open_with_limits(&model_path, Limits::default(), snapshot_dir.as_deref())?;
    let load_s = t_load.elapsed().as_secs_f64();

    let t_prep = Instant::now();
    let tokenizer = Tokenizer::from_rif(&mut reader)?;
    let model = DecoderModel::load_from_reader(
        reader,
        CpuReferenceBackend::with_config(CpuReferenceConfig::default()),
    )?;
    let prep_s = t_prep.elapsed().as_secs_f64();

    println!(
        "model_info profile={:?} layers={} q_heads={} kv_heads={} head_dim={} max_pos={} unique_weight_bytes={} load_s={load_s:.4} prepare_s={prep_s:.4}",
        model.profile(),
        model.config().layer_count,
        model.config().query_heads,
        model.config().kv_heads,
        model.config().head_dim,
        model.config().max_position_embeddings,
        model.unique_weight_bytes(),
    );

    match subcmd {
        "parity" => {
            let prompt_ids = tokenizer.encode_prompt(&prompt_text, None)?;
            println!(
                "parity_start prompt={prompt_text:?} prompt_tokens={} steps={steps}",
                prompt_ids.len()
            );

            let mut cache = model.create_kv_cache(
                None,
                KvCacheConfig::default().with_initial_capacity(prompt_ids.len() + steps),
            )?;
            let mut prefix = prompt_ids.clone();
            let mut max_err_overall = 0.0f32;
            let mut generated = Vec::with_capacity(steps);

            let t_prefill = Instant::now();
            let cached_logits = model.prefill(&prompt_ids, &mut cache)?;
            let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
            let uncached_logits = model.forward_last_logits(&prefix)?;
            let err0 = max_abs_diff(&cached_logits, &uncached_logits);
            max_err_overall = max_err_overall.max(err0);
            let tok0_c = argmax(&cached_logits);
            let tok0_u = argmax(&uncached_logits);
            let top5_c = top_k_ids(&cached_logits, 5);
            let top5_u = top_k_ids(&uncached_logits, 5);
            println!(
                "step=0 kind=prefill seq_len={} max_abs_err={err0:.6e} top1_match={} top5_match={} token={tok0_c} cached_ms={prefill_ms:.2}",
                prefix.len(),
                tok0_c == tok0_u,
                top5_c == top5_u,
            );
            if tok0_c != tok0_u || top5_c != top5_u {
                return Err(format!(
                    "step 0 mismatch: cached top5={top5_c:?}, uncached top5={top5_u:?}"
                )
                .into());
            }
            generated.push(tok0_c);
            let mut prev_tok = tok0_c;

            for step in 1..steps {
                prefix.push(prev_tok);
                let t_c = Instant::now();
                let c_logits = model.decode_token(prev_tok, &mut cache)?;
                let c_ms = t_c.elapsed().as_secs_f64() * 1000.0;

                let t_u = Instant::now();
                let u_logits = model.forward_last_logits(&prefix)?;
                let u_ms = t_u.elapsed().as_secs_f64() * 1000.0;

                let err = max_abs_diff(&c_logits, &u_logits);
                max_err_overall = max_err_overall.max(err);
                let tc = argmax(&c_logits);
                let tu = argmax(&u_logits);
                let t5c = top_k_ids(&c_logits, 5);
                let t5u = top_k_ids(&u_logits, 5);
                println!(
                    "step={step} kind=decode seq_len={} max_abs_err={err:.6e} top1_match={} top5_match={} token={tc} cached_ms={c_ms:.2} uncached_ms={u_ms:.2}",
                    prefix.len(),
                    tc == tu,
                    t5c == t5u,
                );
                if tc != tu || t5c != t5u {
                    return Err(format!(
                        "step {step} mismatch: cached top5={t5c:?}, uncached top5={t5u:?}"
                    )
                    .into());
                }
                generated.push(tc);
                prev_tok = tc;
            }
            let stats = cache.memory_stats();
            let decoded = tokenizer.decode(&generated, true)?;
            println!(
                "parity_summary steps={steps} max_abs_err={max_err_overall:.6e} kv_seq_len={} kv_utilized_bytes={} kv_allocated_bytes={} generated_text={decoded:?}",
                stats.seq_len, stats.utilized_bytes, stats.allocated_bytes
            );
        }
        "context" => {
            let execution_mode = match mode.as_str() {
                "cached" => GenerationExecutionMode::Cached,
                "uncached" => GenerationExecutionMode::UncachedReference,
                other => return Err(format!("unknown --mode {other:?}").into()),
            };
            // Build deterministic realistic prompt of exact length `prompt_len` by
            // repeating an encoded sentence and slicing to `prompt_len`.
            let seed_ids = tokenizer.encode_prompt(
                "Gravity is a fundamental force of nature that governs the motion of planets, stars, and galaxies across the universe. ",
                Some(false),
            )?;
            let mut prompt_ids = Vec::with_capacity(prompt_len);
            while prompt_ids.len() < prompt_len {
                for &id in &seed_ids {
                    if prompt_ids.len() == prompt_len {
                        break;
                    }
                    prompt_ids.push(id);
                }
            }
            let cfg = GenerationConfig {
                sampling: SamplingConfig::greedy(),
                stop: StopConfig {
                    max_new_tokens: decode_steps,
                    eos_token_ids: vec![], // ignore EOS so exact decode_steps run
                    stop_sequences: vec![],
                    max_context_len: None,
                },
                skip_special_tokens: true,
                execution_mode,
                kv_cache: None,
            };
            let res = generate(&model, &tokenizer, &PromptInput::TokenIds(prompt_ids), &cfg)?;
            let prefill_s = res.timings.prefill.map_or(0.0, |d| d.as_secs_f64());
            let prefill_tok_s = if prefill_s > 0.0 {
                res.prompt_tokens.len() as f64 / prefill_s
            } else {
                0.0
            };
            let ttft_s = res.timings.first_token.map_or(0.0, |d| d.as_secs_f64());
            let decode_s = res.timings.decode.as_secs_f64();
            let decode_ms_tok = if res.timings.decode_steps > 0 {
                (decode_s * 1000.0) / (res.timings.decode_steps as f64)
            } else {
                0.0
            };
            let gen_s = res.timings.generation.as_secs_f64();
            let gen_tok_s = if gen_s > 0.0 {
                res.generated_tokens.len() as f64 / gen_s
            } else {
                0.0
            };
            let (kv_seq, kv_cap, kv_util, kv_alloc) = match res.kv_cache_stats {
                Some(s) => (
                    s.seq_len,
                    s.capacity_tokens,
                    s.utilized_bytes,
                    s.allocated_bytes,
                ),
                None => (0, 0, 0, 0),
            };
            println!(
                "context_bench mode={mode} prompt_len={} gen_tokens={} prefill_s={prefill_s:.4} prefill_tok_per_s={prefill_tok_s:.2} ttft_s={ttft_s:.4} decode_steps={} decode_s={decode_s:.4} decode_ms_per_tok={decode_ms_tok:.2} generate_s={gen_s:.4} tok_per_s={gen_tok_s:.2} kv_seq={kv_seq} kv_cap={kv_cap} kv_utilized_bytes={kv_util} kv_allocated_bytes={kv_alloc} tokens={:?}",
                res.prompt_tokens.len(),
                res.generated_tokens.len(),
                res.timings.decode_steps,
                res.generated_tokens,
            );
        }
        other => return Err(format!("unknown subcommand {other:?}").into()),
    }

    Ok(())
}
