//! Runtime Milestone 3 conformance tests: native KV cache, prompt prefill,
//! incremental decoding, cached vs uncached parity, GQA sizing, RoPE ordering,
//! Dhir Q/K norm ordering, memory budgets, cache reset, independent sequence
//! caches, and atomic rollback on mid-layer failure.

use engine_backend::{
    Backend, BackendError, BlockEncoding, ExecutionCapabilities, KvCache, KvCacheConfig,
    KvCacheError, KvCacheSpec, Result as BackendResult, SequenceId, WeightEncoding,
};
use engine_backend_cpu::{CpuKvCache, CpuReferenceBackend, CpuReferenceConfig};
use engine_format::{
    write, DType, Limits, ModelMetadata, Provenance, RifReader, SectionInput, TensorEncoding,
    TensorInput, TensorSource, CHAT_TEMPLATES, GENERATION_DEFAULTS, TOKENIZER,
};
use engine_models::{
    generate, generate_streaming, generate_streaming_with_cache, DecoderModel, GenerationConfig,
    GenerationExecutionMode, ModelError, PromptInput,
};
use engine_sampler::{SamplingConfig, StopConfig, StopReason};
use engine_tokenizer::{ChatMessage, Tokenizer};
use serde_json::{json, Map, Value};
use std::cell::Cell;

fn det_f32(seed: u64, idx: usize) -> f32 {
    let mut x = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add((idx as u64).wrapping_mul(1442695040888963407))
        .wrapping_add(1);
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51afd7ed558ccd);
    x ^= x >> 33;
    let unit = ((x >> 40) as f32) / ((1u64 << 24) as f32);
    (unit - 0.5) * 0.5
}

fn encode_weight_bytes(dtype: DType, vals: &[f32]) -> Vec<u8> {
    match dtype {
        DType::F32 => {
            let mut out = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        }
        DType::BF16 => {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                let bits = (v.to_bits() >> 16) as u16;
                out.extend_from_slice(&bits.to_le_bytes());
            }
            out
        }
        DType::F16 => {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
            }
            out
        }
        other => panic!("unsupported test weight dtype {other}"),
    }
}

fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127;
    let frac = bits & 0x007f_ffff;
    if exp < -14 {
        sign
    } else if exp > 15 {
        sign | 0x7c00
    } else {
        let e = ((exp + 15) as u16) << 10;
        let f = (frac >> 13) as u16;
        sign | e | f
    }
}

struct FixtureParams<'a> {
    architecture: &'a str,
    config_version: u32,
    dhir: bool,
    vocab: usize,
    hidden: usize,
    intermediate: usize,
    layers: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    max_pos: usize,
    tied: bool,
    mixed_dtypes: bool,
    hf_cfg: Option<Value>,
    extra_sections: Vec<(u32, Vec<u8>)>,
}

fn build_decoder_rif(p: &FixtureParams<'_>) -> Vec<u8> {
    let q_width = p.q_heads * p.head_dim;
    let kv_width = p.kv_heads * p.head_dim;
    let pick_dtype = |idx: usize| -> DType {
        if !p.mixed_dtypes {
            DType::F32
        } else {
            match idx % 3 {
                0 => DType::F32,
                1 => DType::BF16,
                _ => DType::F16,
            }
        }
    };

    let mut role_defs: Vec<(String, Vec<u64>, DType, bool)> = vec![
        (
            "token_embedding.weight".into(),
            vec![p.vocab as u64, p.hidden as u64],
            if p.mixed_dtypes {
                DType::BF16
            } else {
                DType::F32
            },
            false,
        ),
        (
            "output.weight".into(),
            vec![p.vocab as u64, p.hidden as u64],
            if p.mixed_dtypes {
                DType::BF16
            } else {
                DType::F32
            },
            p.tied,
        ),
        (
            "output_norm.weight".into(),
            vec![p.hidden as u64],
            DType::F32,
            false,
        ),
    ];

    for layer in 0..p.layers {
        role_defs.push((
            format!("layers.{layer}.attention_norm.weight"),
            vec![p.hidden as u64],
            DType::F32,
            false,
        ));
        role_defs.push((
            format!("layers.{layer}.ffn_norm.weight"),
            vec![p.hidden as u64],
            DType::F32,
            false,
        ));
        role_defs.push((
            format!("layers.{layer}.attention.query.weight"),
            vec![q_width as u64, p.hidden as u64],
            pick_dtype(layer * 7 + 1),
            false,
        ));
        role_defs.push((
            format!("layers.{layer}.attention.key.weight"),
            vec![kv_width as u64, p.hidden as u64],
            pick_dtype(layer * 7 + 2),
            false,
        ));
        role_defs.push((
            format!("layers.{layer}.attention.value.weight"),
            vec![kv_width as u64, p.hidden as u64],
            pick_dtype(layer * 7 + 3),
            false,
        ));
        role_defs.push((
            format!("layers.{layer}.attention.output.weight"),
            vec![p.hidden as u64, q_width as u64],
            pick_dtype(layer * 7 + 4),
            false,
        ));
        role_defs.push((
            format!("layers.{layer}.ffn.gate.weight"),
            vec![p.intermediate as u64, p.hidden as u64],
            pick_dtype(layer * 7 + 5),
            false,
        ));
        role_defs.push((
            format!("layers.{layer}.ffn.up.weight"),
            vec![p.intermediate as u64, p.hidden as u64],
            pick_dtype(layer * 7 + 6),
            false,
        ));
        role_defs.push((
            format!("layers.{layer}.ffn.down.weight"),
            vec![p.hidden as u64, p.intermediate as u64],
            pick_dtype(layer * 7 + 7),
            false,
        ));
        if p.dhir {
            role_defs.push((
                format!("layers.{layer}.attention.query_norm.weight"),
                vec![p.head_dim as u64],
                DType::F32,
                false,
            ));
            role_defs.push((
                format!("layers.{layer}.attention.key_norm.weight"),
                vec![p.head_dim as u64],
                DType::F32,
                false,
            ));
        }
    }
    role_defs.sort_by(|a, b| a.0.cmp(&b.0));

    let emb_id = role_defs
        .iter()
        .position(|(name, _, _, _)| name == "token_embedding.weight")
        .unwrap() as u32
        + 1;

    let mut payloads: Vec<Vec<u8>> = Vec::new();
    for (idx, (_, shape, dtype, is_alias)) in role_defs.iter().enumerate() {
        if *is_alias {
            payloads.push(Vec::new());
            continue;
        }
        let numel: usize = shape.iter().map(|&d| d as usize).product();
        let vals: Vec<f32> = (0..numel).map(|k| det_f32(300 + idx as u64, k)).collect();
        payloads.push(encode_weight_bytes(*dtype, &vals));
    }

    let mut payload_slices: Vec<&[u8]> = payloads.iter().map(Vec::as_slice).collect();
    let mut tensors: Vec<TensorInput<'_>> = role_defs
        .iter()
        .enumerate()
        .zip(payload_slices.iter_mut())
        .map(
            |((idx, (name, shape, dtype, is_alias)), slice)| TensorInput {
                id: idx as u32 + 1,
                name: name.as_str(),
                dtype: *dtype,
                encoding: TensorEncoding::Raw,
                shape: shape.as_slice(),
                source: if *is_alias {
                    TensorSource::Shared(emb_id)
                } else {
                    TensorSource::Data(slice)
                },
            },
        )
        .collect();

    let mut cfg_obj = json!({
        "vocab_size": p.vocab,
        "hidden_size": p.hidden,
        "intermediate_size": p.intermediate,
        "layer_count": p.layers,
        "max_position_embeddings": p.max_pos,
        "attention": {
            "causal": true,
            "query_heads": p.q_heads,
            "kv_heads": p.kv_heads,
            "head_dim": p.head_dim,
            "bias": false,
            "dropout": 0.0,
            "qk_norm": if p.dhir { "per_head_rms_before_rope" } else { "none" }
        },
        "rope": {
            "theta": 10000.0,
            "layout": "split_half",
            "type": "default",
            "parameters": null
        },
        "normalization": {
            "kind": "rms",
            "epsilon": 1e-5,
            "placement": "pre_sublayer"
        },
        "mlp": {
            "kind": "gated",
            "activation": "silu",
            "bias": false
        },
        "tied_embeddings": p.tied
    })
    .as_object()
    .unwrap()
    .clone();
    if let Some(hf) = &p.hf_cfg {
        cfg_obj.insert("hugging_face_config".into(), hf.clone());
    }

    let metadata = ModelMetadata {
        architecture: p.architecture.into(),
        configuration_version: p.config_version,
        configuration: cfg_obj,
        provenance: Provenance::default(),
    };

    let mut section_slices: Vec<(u32, &[u8])> = p
        .extra_sections
        .iter()
        .map(|(id, bytes)| (*id, bytes.as_slice()))
        .collect();
    let mut section_inputs: Vec<SectionInput<'_>> = section_slices
        .iter_mut()
        .map(|(id, slice)| SectionInput {
            id: *id,
            len: slice.len() as u64,
            source: slice,
        })
        .collect();

    let mut out = Vec::new();
    write(
        &mut out,
        &metadata,
        &mut tensors,
        &mut section_inputs,
        Limits::default(),
    )
    .unwrap();
    out
}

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

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn build_hfas(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut sorted: Vec<(&str, &[u8])> = entries.to_vec();
    sorted.sort_by_key(|(name, _)| *name);
    let mut out = b"HFAS\x01\0\0\0".to_vec();
    out[6..8].copy_from_slice(&(sorted.len() as u16).to_le_bytes());
    for (name, payload) in sorted {
        out.extend_from_slice(&(name.len() as u16).to_le_bytes());
        out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(payload);
    }
    out
}

fn byte_level_char(b: u8) -> char {
    let direct =
        (b'!'..=b'~').contains(&b) || (0xA1..=0xAC).contains(&b) || (0xAE..=0xFF).contains(&b);
    if direct {
        char::from(b)
    } else {
        let mut idx = 0u32;
        for c in 0..b {
            let d = (b'!'..=b'~').contains(&c)
                || (0xA1..=0xAC).contains(&c)
                || (0xAE..=0xFF).contains(&c);
            if !d {
                idx += 1;
            }
        }
        char::from_u32(256 + idx).unwrap()
    }
}

fn synthetic_tokenizer_sections() -> Vec<(u32, Vec<u8>)> {
    let mut tokens = vec![
        "<pad>".to_string(),
        "<eos>".to_string(),
        "<bos>".to_string(),
        "<|user|>".to_string(),
        "<|assistant|>".to_string(),
        "<|end_of_turn|>".to_string(),
        "<|system|>".to_string(),
    ];
    for b in 0..=255u8 {
        tokens.push(byte_level_char(b).to_string());
    }
    let merges = vec![
        ("h", "e"),
        ("he", "l"),
        ("hel", "l"),
        ("hell", "o"),
        ("Ġ", "w"),
        ("Ġw", "o"),
        ("Ġwo", "r"),
        ("Ġwor", "l"),
        ("Ġworl", "d"),
    ];
    for (a, b) in &merges {
        tokens.push(format!("{a}{b}"));
    }
    assert_eq!(tokens.len(), 272);

    let mut vocab = Map::new();
    for (idx, tok) in tokens.iter().enumerate() {
        vocab.insert(tok.clone(), json!(idx));
    }
    let merge_pairs: Vec<Value> = merges.iter().map(|(a, b)| json!([a, b])).collect();
    let tok_json = serde_json::to_vec(&json!({
        "version": "1.0",
        "added_tokens": [
            {"id": 0, "content": "<pad>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 1, "content": "<eos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 2, "content": "<bos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 3, "content": "<|user|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 4, "content": "<|assistant|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 5, "content": "<|end_of_turn|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 6, "content": "<|system|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ],
        "normalizer": null,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                {"SpecialToken": {"id": "<bos>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}}
            ],
            "special_tokens": {
                "<bos>": {"id": "<bos>", "ids": [2], "tokens": ["<bos>"]}
            }
        },
        "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": false,
            "ignore_merges": false,
            "vocab": vocab,
            "merges": merge_pairs
        }
    }))
    .unwrap();
    let tok_cfg = serde_json::to_vec(&json!({
        "bos_token": "<bos>",
        "eos_token": "<eos>",
        "pad_token": "<pad>",
        "vocab_size": 272
    }))
    .unwrap();
    let chat_jinja = b"{% for m in messages %}{{ '<|system|>' if m['role']=='system' else ('<|user|>' if m['role']=='user' else '<|assistant|>') }}{{ m['content'] + '<|end_of_turn|>' }}{% endfor %}{% if add_generation_prompt %}{{ '<|assistant|>' }}{% endif %}";
    let gen_cfg = serde_json::to_vec(&json!({
        "bos_token_id": 2,
        "eos_token_id": [1, 5],
        "pad_token_id": 0
    }))
    .unwrap();

    vec![
        (
            TOKENIZER,
            build_hfas(&[
                ("tokenizer.json", &tok_json),
                ("tokenizer_config.json", &tok_cfg),
            ]),
        ),
        (
            CHAT_TEMPLATES,
            build_hfas(&[("chat_template.jinja", chat_jinja)]),
        ),
        (GENERATION_DEFAULTS, gen_cfg),
    ]
}

#[test]
fn llama_and_dhir_cached_vs_uncached_logits_gqa_and_rope_positions() {
    let cases = [
        ("org.rif.llama", 1, false, true, true),
        ("org.rif.llama", 2, false, false, false),
        ("org.rif.dhir", 1, true, true, true),
    ];

    for (arch, rev, dhir, tied, mixed_dtypes) in cases {
        let rif = build_decoder_rif(&FixtureParams {
            architecture: arch,
            config_version: rev,
            dhir,
            vocab: 32,
            hidden: 24,
            intermediate: 36,
            layers: 3,
            q_heads: 6,
            kv_heads: 2, // 3:1 GQA ratio
            head_dim: 4,
            max_pos: 64,
            tied,
            mixed_dtypes,
            hf_cfg: None,
            extra_sections: vec![],
        });

        let model = DecoderModel::load_from_bytes(&rif, CpuReferenceBackend::new()).unwrap();
        let mut cache = model
            .create_kv_cache(None, KvCacheConfig::default().with_initial_capacity(8))
            .unwrap();

        // Confirm KV cache allocates strictly for kv_heads (2), not query_heads (6).
        assert_eq!(cache.spec().kv_heads, 2);
        assert_eq!(cache.spec().layer_count, 3);
        assert_eq!(cache.spec().head_dim, 4);
        // 3 layers * 2 (K+V) * 2 kv_heads * 4 head_dim * 4 bytes = 192 bytes/token
        assert_eq!(cache.spec().bytes_per_token().unwrap(), 192);
        assert_eq!(cache.memory_stats().allocated_bytes, 8 * 192);
        assert_eq!(cache.memory_stats().utilized_bytes, 0);

        // Prompt contains repeated token IDs (5 at pos 1 and pos 3) to verify RoPE
        // differentiates absolute positions in cached keys!
        let mut seq = vec![1u32, 5, 3, 5, 2];
        let prefill_logits = model.prefill(&seq, &mut cache).unwrap();
        let ref_logits = model.forward_last_logits(&seq).unwrap();
        assert_eq!(cache.seq_len(), seq.len());
        assert_eq!(cache.layer_lens(), vec![5, 5, 5]);
        assert!(
            max_abs_diff(&prefill_logits, &ref_logits) <= 1e-6,
            "{arch} rev {rev}: prefill mismatch {}",
            max_abs_diff(&prefill_logits, &ref_logits)
        );
        assert_eq!(argmax(&prefill_logits), argmax(&ref_logits));

        // Verify RoPE was applied before storing K in layer 0: identical token 5
        // at positions 1 and 3 has identical hidden state at layer 0 input, so
        // pre-RoPE K would be identical, while post-RoPE cached K MUST differ!
        let l0_keys = cache.layer_keys(0).unwrap();
        let kv_width = 2 * 4;
        let k_pos1 = &l0_keys[kv_width..2 * kv_width];
        let k_pos3 = &l0_keys[3 * kv_width..4 * kv_width];
        assert!(
            max_abs_diff(k_pos1, k_pos3) > 1e-3,
            "cached keys at different RoPE positions for identical token must differ"
        );

        // Run 12 incremental decode steps (crossing initial capacity 8 -> bounded growth).
        let mut next_tok = argmax(&prefill_logits);
        for step in 0..12 {
            seq.push(next_tok);
            let cached_logits = model.decode_token(next_tok, &mut cache).unwrap();
            let uncached_logits = model.forward_last_logits(&seq).unwrap();
            let err = max_abs_diff(&cached_logits, &uncached_logits);
            assert!(
                err <= 1e-6,
                "{arch} rev {rev} decode step {step} (pos {}): max_abs_err={err}",
                seq.len() - 1
            );
            assert_eq!(
                argmax(&cached_logits),
                argmax(&uncached_logits),
                "{arch} rev {rev} decode step {step}: greedy token mismatch"
            );
            assert_eq!(cache.seq_len(), seq.len());
            assert_eq!(cache.layer_lens(), vec![seq.len(); 3]);
            next_tok = argmax(&cached_logits);
        }

        let stats = cache.memory_stats();
        assert_eq!(stats.seq_len, 17);
        assert_eq!(stats.utilized_bytes, 17 * 192);
        assert!(stats.allocated_bytes >= stats.utilized_bytes);
        assert!(stats.allocated_bytes <= stats.budget_bytes);
    }
}

#[test]
fn long_prompt_and_repeated_incremental_decoding_with_bounded_growth() {
    let rif = build_decoder_rif(&FixtureParams {
        architecture: "org.rif.dhir",
        config_version: 1,
        dhir: true,
        vocab: 24,
        hidden: 16,
        intermediate: 24,
        layers: 2,
        q_heads: 4,
        kv_heads: 2,
        head_dim: 4,
        max_pos: 192,
        tied: true,
        mixed_dtypes: false,
        hf_cfg: None,
        extra_sections: vec![],
    });
    let model = DecoderModel::load_from_bytes(&rif, CpuReferenceBackend::new()).unwrap();
    // 2 layers * 2 (K+V) * 2 kv_heads * 4 head_dim * 4 bytes = 128 bytes/token
    let mut cache = model
        .create_kv_cache(
            Some(160),
            KvCacheConfig::with_budget(160 * 128)
                .with_initial_capacity(8)
                .with_growth_chunk(16),
        )
        .unwrap();
    assert_eq!(cache.capacity_tokens(), 8);

    // 64-token prompt followed by 48 incremental decode steps (total 112 tokens).
    let mut seq: Vec<u32> = (0..64).map(|i| (i % 24) as u32).collect();
    let prefill_logits = model.prefill(&seq, &mut cache).unwrap();
    let uncached_prefill = model.forward_last_logits(&seq).unwrap();
    assert!(max_abs_diff(&prefill_logits, &uncached_prefill) <= 1e-6);
    assert_eq!(cache.capacity_tokens(), 64);

    let mut next_tok = argmax(&prefill_logits);
    let mut capacity_changes = 0usize;
    let mut prev_cap = cache.capacity_tokens();
    for step in 0..48 {
        seq.push(next_tok);
        let logits = model.decode_token(next_tok, &mut cache).unwrap();
        if cache.capacity_tokens() != prev_cap {
            capacity_changes += 1;
            prev_cap = cache.capacity_tokens();
        }
        // Check exact parity at several checkpoints across growth boundaries.
        if matches!(step, 0 | 1 | 15 | 16 | 31 | 47) {
            let uncached = model.forward_last_logits(&seq).unwrap();
            assert!(
                max_abs_diff(&logits, &uncached) <= 1e-6,
                "long decode step {step} mismatch"
            );
            assert_eq!(argmax(&logits), argmax(&uncached));
        }
        next_tok = argmax(&logits);
    }
    // 64 -> 128 tokens is only ONE growth reallocation across 48 decode steps!
    assert_eq!(capacity_changes, 1);
    assert_eq!(cache.seq_len(), 112);
    assert_eq!(cache.capacity_tokens(), 128);
}

#[test]
fn generation_pipeline_cached_matches_uncached_across_modes_and_reset_reuse() {
    let rif = build_decoder_rif(&FixtureParams {
        architecture: "org.rif.dhir",
        config_version: 1,
        dhir: true,
        vocab: 272,
        hidden: 16,
        intermediate: 24,
        layers: 2,
        q_heads: 4,
        kv_heads: 2,
        head_dim: 4,
        max_pos: 64,
        tied: true,
        mixed_dtypes: true,
        hf_cfg: Some(json!({ "bos_token_id": 2, "eos_token_id": [1, 5], "pad_token_id": 0 })),
        extra_sections: synthetic_tokenizer_sections(),
    });

    let mut reader = RifReader::from_bytes(&rif, Limits::default()).unwrap();
    let tokenizer = Tokenizer::from_rif(&mut reader).unwrap();
    let model = DecoderModel::load_from_reader(reader, CpuReferenceBackend::new()).unwrap();

    // 1. Raw greedy parity
    let raw_prompt = PromptInput::Raw {
        prompt: "hello world".into(),
        force_bos: None,
    };
    let cached_cfg = GenerationConfig {
        sampling: SamplingConfig::greedy(),
        stop: StopConfig {
            max_new_tokens: 12,
            eos_token_ids: vec![1, 5],
            stop_sequences: vec![],
            max_context_len: None,
        },
        skip_special_tokens: true,
        execution_mode: GenerationExecutionMode::Cached,
        kv_cache: None,
    };
    let uncached_cfg = GenerationConfig {
        execution_mode: GenerationExecutionMode::UncachedReference,
        ..cached_cfg.clone()
    };
    let c_res = generate(&model, &tokenizer, &raw_prompt, &cached_cfg).unwrap();
    let u_res = generate(&model, &tokenizer, &raw_prompt, &uncached_cfg).unwrap();
    assert_eq!(c_res.prompt_tokens, u_res.prompt_tokens);
    assert_eq!(c_res.generated_tokens, u_res.generated_tokens);
    assert_eq!(c_res.generated_text, u_res.generated_text);
    assert_eq!(c_res.stop_reason, u_res.stop_reason);
    assert!(c_res.timings.prefill.is_some());
    assert!(c_res.kv_cache_stats.is_some());
    assert!(u_res.kv_cache_stats.is_none());

    // 2. Chat template + seeded sampling + temperature + top-k + top-p + repetition penalty parity
    let chat_prompt = PromptInput::Chat {
        messages: vec![
            ChatMessage::system("Be concise."),
            ChatMessage::user("hello world"),
        ],
        add_generation_prompt: true,
    };
    let sampled_cached_cfg = GenerationConfig {
        sampling: SamplingConfig {
            temperature: 0.85,
            top_k: Some(32),
            top_p: 0.92,
            repetition_penalty: 1.15,
            seed: 42_4242,
        },
        stop: StopConfig {
            max_new_tokens: 10,
            eos_token_ids: vec![],
            stop_sequences: vec![],
            max_context_len: Some(32),
        },
        skip_special_tokens: true,
        execution_mode: GenerationExecutionMode::Cached,
        kv_cache: None,
    };
    let sampled_uncached_cfg = GenerationConfig {
        execution_mode: GenerationExecutionMode::UncachedReference,
        ..sampled_cached_cfg.clone()
    };
    let mut cached_stream = String::new();
    let sc = generate_streaming(
        &model,
        &tokenizer,
        &chat_prompt,
        &sampled_cached_cfg,
        |chunk| {
            cached_stream.push_str(chunk);
            Ok(())
        },
    )
    .unwrap();
    let mut uncached_stream = String::new();
    let su = generate_streaming(
        &model,
        &tokenizer,
        &chat_prompt,
        &sampled_uncached_cfg,
        |chunk| {
            uncached_stream.push_str(chunk);
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(sc.generated_tokens, su.generated_tokens);
    assert_eq!(sc.generated_text, su.generated_text);
    assert_eq!(cached_stream, uncached_stream);
    assert_eq!(sc.stop_reason, su.stop_reason);

    // 3. EOS, stop sequence, and context limit parity
    if c_res.generated_tokens.len() >= 4 {
        let eos_tok = c_res.generated_tokens[3];
        let eos_cached_cfg = GenerationConfig {
            stop: StopConfig {
                max_new_tokens: 12,
                eos_token_ids: vec![eos_tok],
                stop_sequences: vec![],
                max_context_len: None,
            },
            ..cached_cfg.clone()
        };
        let eos_uncached_cfg = GenerationConfig {
            execution_mode: GenerationExecutionMode::UncachedReference,
            ..eos_cached_cfg.clone()
        };
        let ec = generate(&model, &tokenizer, &raw_prompt, &eos_cached_cfg).unwrap();
        let eu = generate(&model, &tokenizer, &raw_prompt, &eos_uncached_cfg).unwrap();
        assert_eq!(ec.stop_reason, StopReason::EosToken(eos_tok));
        assert_eq!(ec.stop_reason, eu.stop_reason);
        assert_eq!(ec.generated_tokens, eu.generated_tokens);
    }

    let ctx_cached_cfg = GenerationConfig {
        stop: StopConfig {
            max_new_tokens: 50,
            eos_token_ids: vec![],
            stop_sequences: vec![],
            max_context_len: Some(c_res.prompt_tokens.len() + 3),
        },
        ..cached_cfg.clone()
    };
    let ctx_uncached_cfg = GenerationConfig {
        execution_mode: GenerationExecutionMode::UncachedReference,
        ..ctx_cached_cfg.clone()
    };
    let xc = generate(&model, &tokenizer, &raw_prompt, &ctx_cached_cfg).unwrap();
    let xu = generate(&model, &tokenizer, &raw_prompt, &ctx_uncached_cfg).unwrap();
    assert_eq!(xc.stop_reason, StopReason::ContextLengthLimit);
    assert_eq!(xc.stop_reason, xu.stop_reason);
    assert_eq!(xc.generated_tokens, xu.generated_tokens);

    // 4. Caller-owned cache reuse via reset() produces identical results with zero stale leakage.
    let mut reusable_cache = model
        .create_kv_cache(
            Some(64),
            KvCacheConfig::for_sequence(SequenceId(1), 1 << 20).with_initial_capacity(32),
        )
        .unwrap();
    let first = generate_streaming_with_cache(
        &model,
        &tokenizer,
        &chat_prompt,
        &sampled_cached_cfg,
        &mut reusable_cache,
        |_| Ok(()),
    )
    .unwrap();
    assert_eq!(first.generated_tokens, sc.generated_tokens);
    // Calling again without reset() must be rejected explicitly.
    let non_empty_err = generate_streaming_with_cache(
        &model,
        &tokenizer,
        &raw_prompt,
        &cached_cfg,
        &mut reusable_cache,
        |_| Ok(()),
    )
    .unwrap_err();
    assert!(matches!(
        non_empty_err,
        ModelError::Backend(BackendError::KvCache(KvCacheError::InvalidPosition {
            expected_pos: 0,
            ..
        }))
    ));
    let cap_before = reusable_cache.capacity_tokens();
    reusable_cache.reset_for_sequence(SequenceId(2));
    assert_eq!(reusable_cache.sequence_id(), SequenceId(2));
    assert_eq!(reusable_cache.seq_len(), 0);
    assert_eq!(reusable_cache.capacity_tokens(), cap_before);

    let second = generate_streaming_with_cache(
        &model,
        &tokenizer,
        &raw_prompt,
        &cached_cfg,
        &mut reusable_cache,
        |_| Ok(()),
    )
    .unwrap();
    assert_eq!(second.generated_tokens, c_res.generated_tokens);
    assert_eq!(second.generated_text, c_res.generated_text);
}

#[test]
fn independent_sequence_caches_interleaved_stay_isolated() {
    let rif = build_decoder_rif(&FixtureParams {
        architecture: "org.rif.llama",
        config_version: 1,
        dhir: false,
        vocab: 32,
        hidden: 16,
        intermediate: 24,
        layers: 2,
        q_heads: 4,
        kv_heads: 2,
        head_dim: 4,
        max_pos: 32,
        tied: true,
        mixed_dtypes: false,
        hf_cfg: None,
        extra_sections: vec![],
    });
    let model = DecoderModel::load_from_bytes(&rif, CpuReferenceBackend::new()).unwrap();

    let mut cache_a = model
        .create_kv_cache(None, KvCacheConfig::for_sequence(SequenceId(10), 1 << 20))
        .unwrap();
    let mut cache_b = model
        .create_kv_cache(None, KvCacheConfig::for_sequence(SequenceId(20), 1 << 20))
        .unwrap();

    let mut seq_a = vec![1u32, 4, 9, 2];
    let mut seq_b = vec![7u32, 11, 3, 15, 6, 8];

    let logits_a = model.prefill(&seq_a, &mut cache_a).unwrap();
    let logits_b = model.prefill(&seq_b, &mut cache_b).unwrap();
    assert!(max_abs_diff(&logits_a, &model.forward_last_logits(&seq_a).unwrap()) <= 1e-6);
    assert!(max_abs_diff(&logits_b, &model.forward_last_logits(&seq_b).unwrap()) <= 1e-6);

    let mut next_a = argmax(&logits_a);
    let mut next_b = argmax(&logits_b);
    for _ in 0..8 {
        seq_a.push(next_a);
        let la = model.decode_token(next_a, &mut cache_a).unwrap();
        assert!(max_abs_diff(&la, &model.forward_last_logits(&seq_a).unwrap()) <= 1e-6);
        next_a = argmax(&la);

        seq_b.push(next_b);
        let lb = model.decode_token(next_b, &mut cache_b).unwrap();
        assert!(max_abs_diff(&lb, &model.forward_last_logits(&seq_b).unwrap()) <= 1e-6);
        next_b = argmax(&lb);
    }
    assert_eq!(cache_a.seq_len(), seq_a.len());
    assert_eq!(cache_b.seq_len(), seq_b.len());

    // Reset cache A and start a fresh sequence C while cache B keeps decoding undisturbed.
    cache_a.reset_for_sequence(SequenceId(30));
    let mut seq_c = vec![19u32, 0, 5];
    let lc = model.prefill(&seq_c, &mut cache_a).unwrap();
    assert!(max_abs_diff(&lc, &model.forward_last_logits(&seq_c).unwrap()) <= 1e-6);

    seq_b.push(next_b);
    let lb_after = model.decode_token(next_b, &mut cache_b).unwrap();
    assert!(max_abs_diff(&lb_after, &model.forward_last_logits(&seq_b).unwrap()) <= 1e-6);

    let next_c = argmax(&lc);
    seq_c.push(next_c);
    let lc2 = model.decode_token(next_c, &mut cache_a).unwrap();
    assert!(max_abs_diff(&lc2, &model.forward_last_logits(&seq_c).unwrap()) <= 1e-6);
}

#[test]
fn memory_budgets_context_limits_and_explicit_rejections() {
    let rif_a = build_decoder_rif(&FixtureParams {
        architecture: "org.rif.llama",
        config_version: 1,
        dhir: false,
        vocab: 16,
        hidden: 16,
        intermediate: 24,
        layers: 2,
        q_heads: 4,
        kv_heads: 2,
        head_dim: 4,
        max_pos: 12,
        tied: true,
        mixed_dtypes: false,
        hf_cfg: None,
        extra_sections: vec![],
    });
    let rif_b = build_decoder_rif(&FixtureParams {
        architecture: "org.rif.llama",
        config_version: 1,
        dhir: false,
        vocab: 16,
        hidden: 16,
        intermediate: 24,
        layers: 3, // different layer count!
        q_heads: 4,
        kv_heads: 2,
        head_dim: 4,
        max_pos: 12,
        tied: true,
        mixed_dtypes: false,
        hf_cfg: None,
        extra_sections: vec![],
    });

    // bytes_per_token for rif_a = 2 layers * 2 * 2 kv_heads * 4 head_dim * 4 bytes = 128 bytes
    let backend = CpuReferenceBackend::with_config(CpuReferenceConfig {
        max_context_len: 10, // tighter than model's max_pos=12
        max_kv_cache_bytes: 5 * 128,
        ..CpuReferenceConfig::default()
    });
    let model_a = DecoderModel::load_from_bytes(&rif_a, backend).unwrap();
    let model_b = DecoderModel::load_from_bytes(&rif_b, CpuReferenceBackend::new()).unwrap();

    // 1. Context limit above effective_max_context (10) rejected at cache creation.
    assert!(matches!(
        model_a.create_kv_cache(Some(11), KvCacheConfig::default()),
        Err(ModelError::Backend(BackendError::KvCache(
            KvCacheError::ContextLimitExceeded {
                requested_tokens: 11,
                max_seq_len: 10
            }
        )))
    ));

    // 2. Budget smaller than 1 token rejected at cache creation.
    assert!(matches!(
        model_a.create_kv_cache(None, KvCacheConfig::with_budget(64)),
        Err(ModelError::Backend(BackendError::KvCache(
            KvCacheError::BudgetExceeded {
                capacity_tokens: 1,
                ..
            }
        )))
    ));

    // 3. Budget enforced during decode (backend cap allows 5 tokens = 640 bytes).
    let mut cache = model_a
        .create_kv_cache(Some(10), KvCacheConfig::default())
        .unwrap();
    assert_eq!(cache.max_capacity_tokens(), 5);
    model_a.prefill(&[1, 2, 3, 4], &mut cache).unwrap();
    model_a.decode_token(5, &mut cache).unwrap();
    assert_eq!(cache.seq_len(), 5);
    // 6th token exceeds memory budget; cache stays at 5.
    assert!(matches!(
        model_a.decode_token(6, &mut cache),
        Err(ModelError::Backend(BackendError::KvCache(
            KvCacheError::BudgetExceeded {
                capacity_tokens: 6,
                ..
            }
        )))
    ));
    assert_eq!(cache.seq_len(), 5);

    // 4. Context limit enforced before budget when max_seq_len is smaller.
    let mut tight_ctx = model_a
        .create_kv_cache(Some(3), KvCacheConfig::default())
        .unwrap();
    model_a.prefill(&[1, 2, 3], &mut tight_ctx).unwrap();
    assert!(matches!(
        model_a.decode_token(4, &mut tight_ctx),
        Err(ModelError::Backend(BackendError::KvCache(
            KvCacheError::ContextLimitExceeded {
                requested_tokens: 4,
                max_seq_len: 3
            }
        )))
    ));

    // 5. Invalid position, non-empty prefill, out-of-bounds token, and incompatible cache.
    tight_ctx.reset();
    model_a.prefill(&[1, 2], &mut tight_ctx).unwrap();
    assert!(matches!(
        model_a.prefill(&[3], &mut tight_ctx),
        Err(ModelError::Backend(BackendError::KvCache(
            KvCacheError::InvalidPosition {
                expected_pos: 2,
                actual_pos: 0
            }
        )))
    ));
    assert!(matches!(
        model_a.decode_token_at(3, 1, &mut tight_ctx),
        Err(ModelError::Backend(BackendError::KvCache(
            KvCacheError::InvalidPosition {
                expected_pos: 2,
                actual_pos: 1
            }
        )))
    ));
    assert!(matches!(
        model_a.decode_token(99, &mut tight_ctx),
        Err(ModelError::Backend(BackendError::TokenOutOfBounds {
            token_id: 99,
            vocab_size: 16
        }))
    ));
    assert_eq!(tight_ctx.seq_len(), 2);
    assert_eq!(tight_ctx.layer_lens(), vec![2, 2]);

    let mut wrong_cache = model_b
        .create_kv_cache(Some(8), KvCacheConfig::default())
        .unwrap();
    assert!(matches!(
        model_a.prefill(&[1, 2], &mut wrong_cache),
        Err(ModelError::Backend(BackendError::KvCache(
            KvCacheError::CacheMismatch(_)
        )))
    ));
}

/// Fault-injecting wrapper around `CpuReferenceBackend` to prove that a failure
/// mid-way through a multi-layer prefill or decode rolls back every layer's
/// cache length atomically.
struct FailingLayerBackend {
    inner: CpuReferenceBackend,
    fail_on_layer: Cell<Option<usize>>,
}

impl Backend for FailingLayerBackend {
    type Weight = <CpuReferenceBackend as Backend>::Weight;
    type Tensor = <CpuReferenceBackend as Backend>::Tensor;
    type KvCache = CpuKvCache;

    fn capabilities(&self) -> ExecutionCapabilities {
        self.inner.capabilities()
    }
    fn create_kv_cache(
        &self,
        spec: KvCacheSpec,
        config: KvCacheConfig,
    ) -> BackendResult<Self::KvCache> {
        self.inner.create_kv_cache(spec, config)
    }
    fn reserve_kv_cache(
        &self,
        cache: &mut Self::KvCache,
        target_tokens: usize,
    ) -> BackendResult<()> {
        self.inner.reserve_kv_cache(cache, target_tokens)
    }
    fn cached_causal_gqa(
        &self,
        cache: &mut Self::KvCache,
        layer: usize,
        q: &Self::Tensor,
        k: &Self::Tensor,
        v: &Self::Tensor,
        start_pos: usize,
        scale: f32,
    ) -> BackendResult<Self::Tensor> {
        if self.fail_on_layer.get() == Some(layer) {
            return Err(BackendError::ResourceLimit(format!(
                "injected failure at layer {layer}"
            )));
        }
        self.inner
            .cached_causal_gqa(cache, layer, q, k, v, start_pos, scale)
    }
    fn commit_kv_cache(&self, cache: &mut Self::KvCache, new_seq_len: usize) -> BackendResult<()> {
        self.inner.commit_kv_cache(cache, new_seq_len)
    }
    fn rollback_kv_cache(&self, cache: &mut Self::KvCache) {
        self.inner.rollback_kv_cache(cache);
    }
    fn upload_dense_weight(
        &self,
        dtype: DType,
        shape: Vec<usize>,
        raw_le_bytes: Vec<u8>,
    ) -> BackendResult<Self::Weight> {
        self.inner.upload_dense_weight(dtype, shape, raw_le_bytes)
    }
    fn upload_quantized_weight(
        &self,
        encoding: BlockEncoding,
        shape: Vec<usize>,
        packed_bytes: Vec<u8>,
    ) -> BackendResult<Self::Weight> {
        self.inner
            .upload_quantized_weight(encoding, shape, packed_bytes)
    }
    fn weight_encoding(&self, weight: &Self::Weight) -> WeightEncoding {
        self.inner.weight_encoding(weight)
    }
    fn weight_shape<'a>(&self, weight: &'a Self::Weight) -> &'a [usize] {
        self.inner.weight_shape(weight)
    }
    fn weight_byte_len(&self, weight: &Self::Weight) -> usize {
        self.inner.weight_byte_len(weight)
    }
    fn tensor_shape<'a>(&self, tensor: &'a Self::Tensor) -> &'a [usize] {
        self.inner.tensor_shape(tensor)
    }
    fn tensor_to_f32_vec(&self, tensor: &Self::Tensor) -> BackendResult<Vec<f32>> {
        self.inner.tensor_to_f32_vec(tensor)
    }
    fn embedding_lookup(
        &self,
        table: &Self::Weight,
        token_ids: &[u32],
    ) -> BackendResult<Self::Tensor> {
        self.inner.embedding_lookup(table, token_ids)
    }
    fn rms_norm(
        &self,
        input: &Self::Tensor,
        weight: &Self::Weight,
        eps: f32,
    ) -> BackendResult<Self::Tensor> {
        self.inner.rms_norm(input, weight, eps)
    }
    fn matvec(&self, input: &Self::Tensor, weight: &Self::Weight) -> BackendResult<Self::Tensor> {
        self.inner.matvec(input, weight)
    }
    fn matmul(&self, input: &Self::Tensor, weight: &Self::Weight) -> BackendResult<Self::Tensor> {
        self.inner.matmul(input, weight)
    }
    fn linear(
        &self,
        input: &Self::Tensor,
        weight: &Self::Weight,
        bias: Option<&Self::Weight>,
    ) -> BackendResult<Self::Tensor> {
        self.inner.linear(input, weight, bias)
    }
    fn reshape(&self, input: &Self::Tensor, shape: Vec<usize>) -> BackendResult<Self::Tensor> {
        self.inner.reshape(input, shape)
    }
    fn rope_split_half(
        &self,
        input: &Self::Tensor,
        theta: f32,
        start_pos: usize,
    ) -> BackendResult<Self::Tensor> {
        self.inner.rope_split_half(input, theta, start_pos)
    }
    fn causal_gqa(
        &self,
        q: &Self::Tensor,
        k: &Self::Tensor,
        v: &Self::Tensor,
        scale: f32,
    ) -> BackendResult<Self::Tensor> {
        self.inner.causal_gqa(q, k, v, scale)
    }
    fn add(&self, a: &Self::Tensor, b: &Self::Tensor) -> BackendResult<Self::Tensor> {
        self.inner.add(a, b)
    }
    fn swiglu(&self, gate: &Self::Tensor, up: &Self::Tensor) -> BackendResult<Self::Tensor> {
        self.inner.swiglu(gate, up)
    }
    fn slice_last_row(&self, input: &Self::Tensor) -> BackendResult<Self::Tensor> {
        self.inner.slice_last_row(input)
    }
}

#[test]
fn mid_layer_failure_rolls_back_all_layers_atomically() {
    let rif = build_decoder_rif(&FixtureParams {
        architecture: "org.rif.llama",
        config_version: 1,
        dhir: false,
        vocab: 16,
        hidden: 16,
        intermediate: 24,
        layers: 3,
        q_heads: 4,
        kv_heads: 2,
        head_dim: 4,
        max_pos: 32,
        tied: true,
        mixed_dtypes: false,
        hf_cfg: None,
        extra_sections: vec![],
    });
    let backend = FailingLayerBackend {
        inner: CpuReferenceBackend::new(),
        fail_on_layer: Cell::new(Some(2)),
    };
    let model = DecoderModel::load_from_bytes(&rif, backend).unwrap();
    let mut cache = model
        .create_kv_cache(None, KvCacheConfig::default())
        .unwrap();

    // Prefill fails on layer 2 after layers 0 and 1 wrote; all layers must roll back to 0!
    let err = model.prefill(&[1, 2, 3], &mut cache).unwrap_err();
    assert!(err.to_string().contains("injected failure at layer 2"));
    assert_eq!(cache.seq_len(), 0);
    assert_eq!(cache.layer_lens(), vec![0, 0, 0]);

    // Clear fault, prefill succeeds.
    model.backend().fail_on_layer.set(None);
    let prefill_logits = model.prefill(&[1, 2, 3], &mut cache).unwrap();
    assert_eq!(cache.seq_len(), 3);
    assert_eq!(cache.layer_lens(), vec![3, 3, 3]);

    // Inject fault on layer 2 during decode: layers 0 and 1 write pos 3, then layer 2 fails.
    // Rollback must restore ALL layers to 3!
    model.backend().fail_on_layer.set(Some(2));
    let err = model.decode_token(4, &mut cache).unwrap_err();
    assert!(err.to_string().contains("injected failure at layer 2"));
    assert_eq!(cache.seq_len(), 3);
    assert_eq!(cache.layer_lens(), vec![3, 3, 3]);

    // Clear fault and retry decode: result must match uncached reference identically.
    model.backend().fail_on_layer.set(None);
    let dec_logits = model.decode_token(4, &mut cache).unwrap();
    let ref_logits = model.forward_last_logits(&[1, 2, 3, 4]).unwrap();
    assert!(max_abs_diff(&dec_logits, &ref_logits) <= 1e-6);
    assert_eq!(
        argmax(&prefill_logits),
        argmax(&model.forward_last_logits(&[1, 2, 3]).unwrap())
    );
    assert_eq!(cache.seq_len(), 4);
    assert_eq!(cache.layer_lens(), vec![4, 4, 4]);
}
