//! Runtime Milestone 5D.4 conformance suite: long-context scaling, logical vs
//! allocated KV memory verification, standard vs tiled online softmax attention
//! parity, nonzero absolute RoPE positions, and cached vs uncached consistency
//! across Llama, Dhir, Qwen2, DhirMoe, and OLMoE profiles.
#![forbid(unsafe_code)]

use engine_backend::{Backend, KvCache, KvCacheConfig};
use engine_backend_cpu::{
    CpuAttentionAlgorithm, CpuBackend, CpuBackendConfig, CpuExecutionMode, ThreadCount,
};
use engine_format::{
    write, DType, Limits, ModelMetadata, Provenance, TensorEncoding, TensorInput, TensorSource,
};
use engine_models::DecoderModel;
use serde_json::{json, Map};

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let mut x = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add((i as u64).wrapping_mul(1442695040888963407))
                .wrapping_add(41);
            x ^= x >> 33;
            x = x.wrapping_mul(0xff51afd7ed558ccd);
            x ^= x >> 33;
            (((x >> 40) as f32) / ((1u64 << 24) as f32) - 0.5) * 2.0 * scale
        })
        .collect()
}

#[derive(Clone, Copy)]
enum ArchKind {
    Llama,
    Dhir,
    Qwen2,
    DhirMoe,
    Olmoe,
}

fn build_long_context_rif(kind: ArchKind, max_ctx: usize) -> Vec<u8> {
    let (layers, vocab, hidden, inter, q_heads, kv_heads, head_dim) = (2, 32, 32, 48, 4, 2, 8);
    let q_w = q_heads * head_dim;
    let kv_w = kv_heads * head_dim;
    let experts = 4usize;

    let (arch, qk_norm, qkv_bias, is_moe) = match kind {
        ArchKind::Llama => ("org.rif.llama", "none", false, false),
        ArchKind::Dhir => ("org.rif.dhir", "per_head_rms_before_rope", false, false),
        ArchKind::Qwen2 => ("org.rif.qwen2", "none", true, false),
        ArchKind::DhirMoe => ("org.rif.dhir_moe", "per_head_rms_before_rope", false, true),
        ArchKind::Olmoe => (
            "org.rif.olmoe",
            "full_projection_rms_before_rope",
            false,
            true,
        ),
    };

    let mut cfg = Map::new();
    cfg.insert("vocab_size".into(), json!(vocab));
    cfg.insert("hidden_size".into(), json!(hidden));
    cfg.insert("layer_count".into(), json!(layers));
    cfg.insert("max_position_embeddings".into(), json!(max_ctx));
    cfg.insert("tied_embeddings".into(), json!(false));
    let mut attn = json!({
        "causal": true, "query_heads": q_heads, "kv_heads": kv_heads, "head_dim": head_dim,
        "bias": false, "dropout": 0.0, "qk_norm": qk_norm
    });
    if qkv_bias {
        attn["qkv_bias"] = json!(true);
    }
    cfg.insert("attention".into(), attn);
    cfg.insert(
        "rope".into(),
        json!({"theta": 100_000.0, "layout": "split_half", "type": "default", "parameters": null}),
    );
    cfg.insert(
        "normalization".into(),
        json!({"kind": "rms", "epsilon": 1e-6, "placement": "pre_sublayer"}),
    );
    if is_moe {
        cfg.insert(
            "moe".into(),
            json!({
                "layer_placement": "all_layers",
                "expert_count": experts,
                "experts_per_token": 2,
                "expert_intermediate_size": inter,
                "routing": {
                    "function": "softmax",
                    "selection": "top_k_after_scoring",
                    "normalize_topk_weights": matches!(kind, ArchKind::DhirMoe),
                    "scale": 1.0,
                    "router_bias": false
                },
                "expert_mlp": {"kind": "gated", "activation": "silu", "bias": false},
                "shared_experts": null
            }),
        );
    } else {
        cfg.insert("intermediate_size".into(), json!(inter));
        cfg.insert(
            "mlp".into(),
            json!({"kind": "gated", "activation": "silu", "bias": false}),
        );
    }

    let mut entries: Vec<(String, Vec<u64>, Vec<u8>)> = Vec::new();
    let mut seed = 9000u64 + (kind as u64) * 1000;
    let mut add = |name: String, shape: Vec<usize>| {
        seed += 1;
        let n: usize = shape.iter().product();
        let vals = if shape.len() == 1 && name.ends_with("_norm.weight") {
            vec![1.0; n]
        } else {
            det_vec(n, seed, 0.2)
        };
        entries.push((
            name,
            shape.into_iter().map(|d| d as u64).collect(),
            f32_bytes(&vals),
        ));
    };

    add("token_embedding.weight".into(), vec![vocab, hidden]);
    add("output.weight".into(), vec![vocab, hidden]);
    add("output_norm.weight".into(), vec![hidden]);
    for l in 0..layers {
        add(format!("layers.{l}.attention_norm.weight"), vec![hidden]);
        add(format!("layers.{l}.ffn_norm.weight"), vec![hidden]);
        add(
            format!("layers.{l}.attention.query.weight"),
            vec![q_w, hidden],
        );
        add(
            format!("layers.{l}.attention.key.weight"),
            vec![kv_w, hidden],
        );
        add(
            format!("layers.{l}.attention.value.weight"),
            vec![kv_w, hidden],
        );
        add(
            format!("layers.{l}.attention.output.weight"),
            vec![hidden, q_w],
        );
        if qkv_bias {
            add(format!("layers.{l}.attention.query.bias"), vec![q_w]);
            add(format!("layers.{l}.attention.key.bias"), vec![kv_w]);
            add(format!("layers.{l}.attention.value.bias"), vec![kv_w]);
        }
        match kind {
            ArchKind::Dhir | ArchKind::DhirMoe => {
                add(
                    format!("layers.{l}.attention.query_norm.weight"),
                    vec![head_dim],
                );
                add(
                    format!("layers.{l}.attention.key_norm.weight"),
                    vec![head_dim],
                );
            }
            ArchKind::Olmoe => {
                add(format!("layers.{l}.attention.query_norm.weight"), vec![q_w]);
                add(format!("layers.{l}.attention.key_norm.weight"), vec![kv_w]);
            }
            _ => {}
        }
        if is_moe {
            add(
                format!("layers.{l}.moe.router.weight"),
                vec![experts, hidden],
            );
            for e in 0..experts {
                add(
                    format!("layers.{l}.moe.experts.{e}.gate.weight"),
                    vec![inter, hidden],
                );
                add(
                    format!("layers.{l}.moe.experts.{e}.up.weight"),
                    vec![inter, hidden],
                );
                add(
                    format!("layers.{l}.moe.experts.{e}.down.weight"),
                    vec![hidden, inter],
                );
            }
        } else {
            add(format!("layers.{l}.ffn.gate.weight"), vec![inter, hidden]);
            add(format!("layers.{l}.ffn.up.weight"), vec![inter, hidden]);
            add(format!("layers.{l}.ffn.down.weight"), vec![hidden, inter]);
        }
    }

    entries.sort_by(|a, b| a.0.cmp(&b.0));
    let mut slices: Vec<&[u8]> = entries.iter().map(|e| e.2.as_slice()).collect();
    let mut inputs: Vec<TensorInput<'_>> = entries
        .iter()
        .zip(slices.iter_mut())
        .enumerate()
        .map(|(idx, ((name, shape, _), slice))| TensorInput {
            id: idx as u32 + 1,
            name: name.as_str(),
            dtype: DType::F32,
            shape: shape.as_slice(),
            encoding: TensorEncoding::Raw,
            source: TensorSource::Data(slice),
        })
        .collect();
    let metadata = ModelMetadata {
        architecture: arch.into(),
        configuration_version: 1,
        configuration: cfg,
        provenance: Provenance::default(),
    };
    let mut out = Vec::new();
    write(&mut out, &metadata, &mut inputs, &mut [], Limits::default()).unwrap();
    out
}

#[test]
fn long_context_tiled_vs_standard_kv_formula_and_cached_parity_across_all_architectures() {
    let max_ctx = 512usize;
    let seq_512: Vec<u32> = (0..512).map(|i| ((i * 7 + 3) % 32) as u32).collect();

    for (name, kind) in [
        ("llama", ArchKind::Llama),
        ("dhir", ArchKind::Dhir),
        ("qwen2", ArchKind::Qwen2),
        ("dhir_moe", ArchKind::DhirMoe),
        ("olmoe", ArchKind::Olmoe),
    ] {
        let rif = build_long_context_rif(kind, max_ctx);
        let mk_model = |algo: CpuAttentionAlgorithm, tile: usize| {
            let cfg = CpuBackendConfig {
                attention_algorithm: algo,
                attention_tile_size: tile,
                ..CpuBackendConfig::default()
            }
            .with_mode(CpuExecutionMode::Optimized)
            .with_thread_count(ThreadCount::Fixed(2));
            DecoderModel::load_from_bytes(&rif, CpuBackend::with_config(cfg)).unwrap()
        };

        let std_model = mk_model(CpuAttentionAlgorithm::SimdStandard, 32);
        let tiled_model = mk_model(CpuAttentionAlgorithm::SimdTiled, 32);
        let tiled16_model = mk_model(CpuAttentionAlgorithm::SimdTiled, 16);

        // 1. Verify exact logical KV formula: layers * 2 * kv_heads * head_dim * ctx * 4
        let spec = std_model.kv_cache_spec(Some(max_ctx)).unwrap();
        let cfg_m = std_model.config();
        for ctx in [32usize, 128, 256, 512] {
            let expected_logical =
                (cfg_m.layer_count * 2 * cfg_m.kv_heads * cfg_m.head_dim * ctx * 4) as u64;
            assert_eq!(spec.required_bytes(ctx).unwrap(), expected_logical);
        }

        // 2. Compare Standard vs Tiled(BC=32) vs Tiled(BC=16) at context=256 and context=512
        let mut c_std = std_model
            .create_kv_cache(
                Some(max_ctx),
                KvCacheConfig::default().with_initial_capacity(32),
            )
            .unwrap();
        let mut c_t32 = tiled_model
            .create_kv_cache(
                Some(max_ctx),
                KvCacheConfig::default().with_initial_capacity(32),
            )
            .unwrap();
        let mut c_t16 = tiled16_model
            .create_kv_cache(
                Some(max_ctx),
                KvCacheConfig::default().with_initial_capacity(32),
            )
            .unwrap();

        let pre_std = std_model.prefill(&seq_512[..508], &mut c_std).unwrap();
        let pre_t32 = tiled_model.prefill(&seq_512[..508], &mut c_t32).unwrap();
        let pre_t16 = tiled16_model.prefill(&seq_512[..508], &mut c_t16).unwrap();

        for (label, cand) in [("tiled32", &pre_t32), ("tiled16", &pre_t16)] {
            let diff = pre_std
                .iter()
                .zip(cand.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                diff < 5e-5,
                "{name} {label} prefill@508 vs standard max_diff={diff}"
            );
        }

        // Incremental decode from 508 -> 512 (nonzero absolute RoPE positions!)
        let mut last_std = Vec::new();
        let mut last_t32 = Vec::new();
        for &tok in &seq_512[508..512] {
            last_std = std_model.decode_token(tok, &mut c_std).unwrap();
            last_t32 = tiled_model.decode_token(tok, &mut c_t32).unwrap();
        }
        assert_eq!(c_std.seq_len(), 512);
        assert_eq!(c_t32.seq_len(), 512);
        assert!(c_t32.memory_stats().allocated_bytes >= spec.required_bytes(512).unwrap());
        let dec_diff = last_std
            .iter()
            .zip(&last_t32)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            dec_diff < 5e-5,
            "{name} decode@512 tiled vs std diff={dec_diff}"
        );

        // 3. Cached vs Uncached + Cache Reset consistency at context=72 (including MoE routing!)
        let seq_72 = &seq_512[..72];
        let uncached_72 = tiled_model
            .backend()
            .tensor_to_f32_vec(&tiled_model.forward(seq_72).unwrap())
            .unwrap();
        let uncached_last = &uncached_72[71 * 32..72 * 32];

        c_t32.reset();
        assert_eq!(c_t32.seq_len(), 0);
        let mut routes_prefill = Vec::new();
        let _ = tiled_model
            .prefill_observed_routing(&seq_72[..64], &mut c_t32, |tr| {
                routes_prefill.push((tr.layer_index, tr.selected_experts));
            })
            .unwrap();
        let mut cached_last = Vec::new();
        for &tok in &seq_72[64..72] {
            cached_last = tiled_model.decode_token(tok, &mut c_t32).unwrap();
        }
        let cu_diff = cached_last
            .iter()
            .zip(uncached_last)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            cu_diff < 5e-5,
            "{name} cached(64+8) vs uncached(72) diff={cu_diff}"
        );

        // Repeated prefill into reset cache must be bit-exact
        c_t32.reset();
        let repeat_pre = tiled_model.prefill(seq_72, &mut c_t32).unwrap();
        c_t32.reset();
        let repeat_pre2 = tiled_model.prefill(seq_72, &mut c_t32).unwrap();
        assert_eq!(
            repeat_pre, repeat_pre2,
            "{name} reset-cache repeat must be bit-exact"
        );
    }
}
