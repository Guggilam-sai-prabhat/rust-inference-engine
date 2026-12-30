//! Runtime Milestone 5D.4 conformance suite: cross-architecture weight residency
//! stress testing across Qwen2 (Q/K/V biases, tied & untied) and OLMoE (full-proj
//! Q/K norm, selective expert acquisition, diverse routing distributions,
//! reconcilable expert-cache accounting, tight operator-group fallback, and
//! repeated-request memory stability).
#![forbid(unsafe_code)]

use engine_backend::{BlockEncoding, KvCache, KvCacheConfig};
use engine_backend_cpu::{CpuBackend, CpuBackendConfig, CpuExecutionMode, ThreadCount};
use engine_format::{
    write, DType, Limits, ModelMetadata, Provenance, SharedBytes, TensorEncoding, TensorInput,
    TensorSource,
};
use engine_models::{
    DecoderModel, HybridCachePolicy, LayerStreamingGranularity, VocabStreamingMode,
    WeightResidencyConfig,
};
use engine_tensor::BlockFieldType;
use serde_json::{json, Map, Value};

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127;
    let frac = bits & 0x007f_ffff;
    if exp < -14 {
        sign
    } else if exp > 15 {
        sign | 0x7bff
    } else {
        sign | (((exp + 15) as u16) << 10) | ((frac >> 13) as u16)
    }
}

fn encode_packed(enc: BlockEncoding, shape: &[usize], seed: u64) -> Vec<u8> {
    let spec = enc.spec();
    let total = enc.checked_payload_bytes(shape).unwrap();
    let blocks = total / spec.bytes;
    let mut out = vec![0u8; total];
    let scale = f32_to_f16_bits(0.015625).to_le_bytes();
    let mut s = seed ^ u64::from(enc.id());
    for b in 0..blocks {
        let blk = &mut out[b * spec.bytes..(b + 1) * spec.bytes];
        for byte in blk.iter_mut() {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *byte = (s >> 56) as u8;
        }
        for f in spec.fields {
            if f.field_type == BlockFieldType::F16 {
                for i in 0..f.count {
                    let off = f.offset + i * 2;
                    blk[off..off + 2].copy_from_slice(&scale);
                }
            }
        }
    }
    out
}

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let mut x = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add((i as u64).wrapping_mul(1442695040888963407))
                .wrapping_add(29);
            x ^= x >> 33;
            x = x.wrapping_mul(0xff51afd7ed558ccd);
            x ^= x >> 33;
            (((x >> 40) as f32) / ((1u64 << 24) as f32) - 0.5) * 2.0 * scale
        })
        .collect()
}

fn build_qwen2_stress_rif(tied: bool) -> SharedBytes {
    let (layers, vocab, hidden, inter, q_heads, kv_heads, head_dim) = (3, 128, 64, 128, 4, 2, 16);
    let q_w = q_heads * head_dim;
    let kv_w = kv_heads * head_dim;
    let Value::Object(cfg) = json!({
        "vocab_size": vocab, "hidden_size": hidden, "intermediate_size": inter,
        "layer_count": layers, "max_position_embeddings": 128,
        "attention": {
            "causal": true, "query_heads": q_heads, "kv_heads": kv_heads, "head_dim": head_dim,
            "bias": false, "qkv_bias": true, "dropout": 0.0, "qk_norm": "none"
        },
        "rope": {"theta": 1_000_000.0, "layout": "split_half", "type": "default", "parameters": null},
        "normalization": {"kind": "rms", "epsilon": 1e-6, "placement": "pre_sublayer"},
        "mlp": {"kind": "gated", "activation": "silu", "bias": false},
        "tied_embeddings": tied
    }) else {
        unreachable!()
    };

    type OptTensorEntry = (String, Vec<u64>, DType, TensorEncoding, Option<Vec<u8>>);
    let mut entries: Vec<OptTensorEntry> = Vec::new();
    let mut seed = 7000u64;
    let mut add = |name: String, shape: Vec<usize>, enc: TensorEncoding| {
        seed += 1;
        let (dt, bytes) = match enc {
            TensorEncoding::Raw => {
                let n: usize = shape.iter().product();
                let v = if shape.len() == 1 && name.ends_with("_norm.weight") {
                    vec![1.0; n]
                } else {
                    det_vec(n, seed, 0.25)
                };
                (DType::F32, f32_bytes(&v))
            }
            TensorEncoding::Block(be) => (DType::F32, encode_packed(be, &shape, seed)),
        };
        entries.push((
            name,
            shape.into_iter().map(|d| d as u64).collect(),
            dt,
            enc,
            Some(bytes),
        ));
    };

    let q8 = TensorEncoding::Block(BlockEncoding::Q8_0);
    add("token_embedding.weight".into(), vec![vocab, hidden], q8);
    if !tied {
        add("output.weight".into(), vec![vocab, hidden], q8);
    }
    add(
        "output_norm.weight".into(),
        vec![hidden],
        TensorEncoding::Raw,
    );
    for l in 0..layers {
        add(
            format!("layers.{l}.attention_norm.weight"),
            vec![hidden],
            TensorEncoding::Raw,
        );
        add(
            format!("layers.{l}.ffn_norm.weight"),
            vec![hidden],
            TensorEncoding::Raw,
        );
        add(
            format!("layers.{l}.attention.query.weight"),
            vec![q_w, hidden],
            q8,
        );
        add(
            format!("layers.{l}.attention.key.weight"),
            vec![kv_w, hidden],
            q8,
        );
        add(
            format!("layers.{l}.attention.value.weight"),
            vec![kv_w, hidden],
            q8,
        );
        add(
            format!("layers.{l}.attention.query.bias"),
            vec![q_w],
            TensorEncoding::Raw,
        );
        add(
            format!("layers.{l}.attention.key.bias"),
            vec![kv_w],
            TensorEncoding::Raw,
        );
        add(
            format!("layers.{l}.attention.value.bias"),
            vec![kv_w],
            TensorEncoding::Raw,
        );
        add(
            format!("layers.{l}.attention.output.weight"),
            vec![hidden, q_w],
            q8,
        );
        add(
            format!("layers.{l}.ffn.gate.weight"),
            vec![inter, hidden],
            q8,
        );
        add(format!("layers.{l}.ffn.up.weight"), vec![inter, hidden], q8);
        add(
            format!("layers.{l}.ffn.down.weight"),
            vec![hidden, inter],
            q8,
        );
    }
    drop(add);
    if tied {
        entries.push((
            "output.weight".into(),
            vec![vocab as u64, hidden as u64],
            DType::F32,
            q8,
            None,
        ));
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    let emb_id = entries
        .iter()
        .position(|e| e.0 == "token_embedding.weight")
        .unwrap() as u32
        + 1;
    let mut slices: Vec<Option<&[u8]>> = entries.iter().map(|e| e.4.as_deref()).collect();
    let mut inputs: Vec<TensorInput<'_>> = entries
        .iter()
        .zip(slices.iter_mut())
        .enumerate()
        .map(
            |(idx, ((name, shape, dt, enc, _), slice_opt))| TensorInput {
                id: idx as u32 + 1,
                name: name.as_str(),
                dtype: *dt,
                shape: shape.as_slice(),
                encoding: *enc,
                source: match slice_opt {
                    Some(s) => TensorSource::Data(s),
                    None => TensorSource::Shared(emb_id),
                },
            },
        )
        .collect();
    let metadata = ModelMetadata {
        architecture: "org.rif.qwen2".into(),
        configuration_version: 1,
        configuration: cfg,
        provenance: Provenance::default(),
    };
    let mut out = Vec::new();
    write(&mut out, &metadata, &mut inputs, &mut [], Limits::default()).unwrap();
    SharedBytes::from_vec(out)
}

/// Build an OLMoE RIF with 2 layers, 8 experts/layer, top-2 routing where token IDs
/// `0..8` strongly route to distinct pairs of experts (so we can deterministically test
/// concentrated, shifting, balanced, and all-experts-active routing distributions!).
fn build_olmoe_routing_stress_rif() -> SharedBytes {
    let (layers, vocab, hidden, exp_inter, q_heads, kv_heads, head_dim, experts, top_k) =
        (2, 64, 64, 64, 4, 4, 16, 8, 2);
    let mut cfg = Map::new();
    cfg.insert("vocab_size".into(), json!(vocab));
    cfg.insert("hidden_size".into(), json!(hidden));
    cfg.insert("layer_count".into(), json!(layers));
    cfg.insert("max_position_embeddings".into(), json!(128));
    cfg.insert("tied_embeddings".into(), json!(false));
    cfg.insert(
        "attention".into(),
        json!({
            "causal": true, "query_heads": q_heads, "kv_heads": kv_heads, "head_dim": head_dim,
            "bias": false, "dropout": 0.0, "qk_norm": "full_projection_rms_before_rope"
        }),
    );
    cfg.insert(
        "rope".into(),
        json!({"theta": 10_000.0, "layout": "split_half", "type": "default", "parameters": null}),
    );
    cfg.insert(
        "normalization".into(),
        json!({"kind": "rms", "epsilon": 1e-5, "placement": "pre_sublayer"}),
    );
    cfg.insert(
        "moe".into(),
        json!({
            "layer_placement": "all_layers",
            "expert_count": experts,
            "experts_per_token": top_k,
            "expert_intermediate_size": exp_inter,
            "routing": {
                "function": "softmax",
                "selection": "top_k_after_scoring",
                "normalize_topk_weights": false,
                "scale": 1.0,
                "router_bias": false
            },
            "expert_mlp": {"kind": "gated", "activation": "silu", "bias": false},
            "shared_experts": null
        }),
    );

    type TensorEntry = (String, Vec<u64>, DType, TensorEncoding, Vec<u8>);
    let mut entries: Vec<TensorEntry> = Vec::new();
    let mut seed = 8000u64;

    // Embeddings: token `t` has strong positive signal on channel `t % 8` so router
    // picks expert `(t % 8)` and `(t + 1) % 8` cleanly on layer 0!
    let mut emb = vec![0.02f32; vocab * hidden];
    for t in 0..vocab {
        let g = t % 8;
        emb[t * hidden + g] = 5.0;
        emb[t * hidden + ((g + 1) % 8)] = 3.0;
    }
    entries.push((
        "token_embedding.weight".into(),
        vec![vocab as u64, hidden as u64],
        DType::F32,
        TensorEncoding::Raw,
        f32_bytes(&emb),
    ));

    let mut add = |name: String, shape: Vec<usize>, custom: Option<Vec<f32>>| {
        seed += 1;
        let vals = match custom {
            Some(v) => v,
            None => {
                let n: usize = shape.iter().product();
                if shape.len() == 1 {
                    vec![1.0; n]
                } else {
                    det_vec(n, seed, 0.05)
                }
            }
        };
        entries.push((
            name,
            shape.into_iter().map(|d| d as u64).collect(),
            DType::F32,
            TensorEncoding::Raw,
            f32_bytes(&vals),
        ));
    };

    add("output.weight".into(), vec![vocab, hidden], None);
    add("output_norm.weight".into(), vec![hidden], None);

    for l in 0..layers {
        add(
            format!("layers.{l}.attention_norm.weight"),
            vec![hidden],
            None,
        );
        add(format!("layers.{l}.ffn_norm.weight"), vec![hidden], None);
        add(
            format!("layers.{l}.attention.query.weight"),
            vec![hidden, hidden],
            None,
        );
        add(
            format!("layers.{l}.attention.key.weight"),
            vec![hidden, hidden],
            None,
        );
        add(
            format!("layers.{l}.attention.value.weight"),
            vec![hidden, hidden],
            None,
        );
        add(
            format!("layers.{l}.attention.output.weight"),
            vec![hidden, hidden],
            None,
        );
        add(
            format!("layers.{l}.attention.query_norm.weight"),
            vec![hidden],
            None,
        );
        add(
            format!("layers.{l}.attention.key_norm.weight"),
            vec![hidden],
            None,
        );

        // Router aligns expert `e` directly with hidden channel `e`
        let mut router = vec![0.0f32; experts * hidden];
        for e in 0..experts {
            router[e * hidden + e] = 4.0;
        }
        add(
            format!("layers.{l}.moe.router.weight"),
            vec![experts, hidden],
            Some(router),
        );
        for e in 0..experts {
            add(
                format!("layers.{l}.moe.experts.{e}.gate.weight"),
                vec![exp_inter, hidden],
                None,
            );
            add(
                format!("layers.{l}.moe.experts.{e}.up.weight"),
                vec![exp_inter, hidden],
                None,
            );
            add(
                format!("layers.{l}.moe.experts.{e}.down.weight"),
                vec![hidden, exp_inter],
                None,
            );
        }
    }

    entries.sort_by(|a, b| a.0.cmp(&b.0));
    let mut slices: Vec<&[u8]> = entries.iter().map(|e| e.4.as_slice()).collect();
    let mut inputs: Vec<TensorInput<'_>> = entries
        .iter()
        .zip(slices.iter_mut())
        .enumerate()
        .map(|(idx, ((name, shape, dt, enc, _), slice))| TensorInput {
            id: idx as u32 + 1,
            name: name.as_str(),
            dtype: *dt,
            shape: shape.as_slice(),
            encoding: *enc,
            source: TensorSource::Data(slice),
        })
        .collect();
    let metadata = ModelMetadata {
        architecture: "org.rif.olmoe".into(),
        configuration_version: 1,
        configuration: cfg,
        provenance: Provenance::default(),
    };
    let mut out = Vec::new();
    write(&mut out, &metadata, &mut inputs, &mut [], Limits::default()).unwrap();
    SharedBytes::from_vec(out)
}

#[test]
fn qwen2_resident_streaming_operator_group_and_hybrid_parity_and_stability() {
    for tied in [true, false] {
        let rif = build_qwen2_stress_rif(tied);
        let mk_backend = || {
            CpuBackend::with_config(
                CpuBackendConfig::default()
                    .with_mode(CpuExecutionMode::Optimized)
                    .with_thread_count(ThreadCount::Fixed(2)),
            )
        };
        let resident = DecoderModel::load_from_owned_bytes_with_residency(
            rif.clone(),
            Limits::default(),
            &WeightResidencyConfig::resident(),
            mk_backend(),
        )
        .unwrap();
        assert_eq!(resident.has_shared_output_owner(), tied);

        let prompt = [1u32, 17, 42, 63, 9, 100];
        let mut res_cache = resident
            .create_kv_cache(Some(32), KvCacheConfig::default())
            .unwrap();
        let res_pre = resident.prefill(&prompt, &mut res_cache).unwrap();
        let res_dec = resident.decode_token(5, &mut res_cache).unwrap();

        let total = resident.unique_weight_bytes();
        // Test full-layer streaming, ultra-tight operator-group streaming (smaller than 1 layer,
        // forcing sequential Q/K/V + bias fallback & 64-row vocab tiling!), and Hybrid policies.
        let tight_op_budget = 28 * 1024;
        let full_layer_budget = total / 2;
        let policies = [
            (
                "streaming_sync",
                WeightResidencyConfig::streaming(full_layer_budget)
                    .with_prefetch_depth(0)
                    .with_io_buffer_bytes(4096),
            ),
            (
                "streaming_prefetch",
                WeightResidencyConfig::streaming(total * 3 / 4)
                    .with_prefetch_depth(1)
                    .with_io_buffer_bytes(4096),
            ),
            (
                "streaming_operator_group_tiled",
                WeightResidencyConfig::streaming(tight_op_budget)
                    .with_prefetch_depth(0)
                    .with_io_buffer_bytes(4096)
                    .with_vocab_streaming_mode(VocabStreamingMode::ForceTiled)
                    .with_vocab_tile_rows(64),
            ),
            (
                "hybrid_pinned",
                WeightResidencyConfig::hybrid(full_layer_budget)
                    .with_hybrid_cache_policy(HybridCachePolicy::StablePinned)
                    .with_io_buffer_bytes(4096),
            ),
            (
                "hybrid_lru",
                WeightResidencyConfig::hybrid(full_layer_budget)
                    .with_hybrid_cache_policy(HybridCachePolicy::Lru)
                    .with_io_buffer_bytes(4096),
            ),
        ];

        for (label, cfg) in policies {
            let model = DecoderModel::load_from_owned_bytes_with_residency(
                rif.clone(),
                Limits::default(),
                &cfg,
                mk_backend(),
            )
            .unwrap();
            assert_eq!(model.has_shared_output_owner(), tied);
            if label == "streaming_operator_group_tiled" {
                assert_eq!(
                    model.residency_stats().layer_granularity,
                    LayerStreamingGranularity::OperatorGroup
                );
            }

            let mut cache = model
                .create_kv_cache(Some(32), KvCacheConfig::default())
                .unwrap();
            let pre = model.prefill(&prompt, &mut cache).unwrap();
            let dec = model.decode_token(5, &mut cache).unwrap();

            let pre_diff = pre
                .iter()
                .zip(&res_pre)
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let dec_diff = dec
                .iter()
                .zip(&res_dec)
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                pre_diff < 1e-5 && dec_diff < 1e-5,
                "Qwen2 tied={tied} {label} parity failed: pre={pre_diff}, dec={dec_diff}"
            );

            // Sustained repeated requests: verify zero leaks and strict budget enforcement
            for rep in 0..8 {
                cache.reset();
                let _ = model.prefill(&prompt[..3 + (rep % 3)], &mut cache).unwrap();
                let _ = model.decode_token((rep as u32) % 32, &mut cache).unwrap();
            }
            let st = model.residency_stats();
            assert_eq!(st.active_leased_bytes, 0, "{label}: leaked active lease");
            assert_eq!(
                st.in_flight_reserved_bytes, 0,
                "{label}: leaked in-flight reservation"
            );
            assert!(
                st.peak_explicitly_resident_bytes <= st.configured_budget_bytes,
                "{label}: peak {} exceeded budget {}",
                st.peak_explicitly_resident_bytes,
                st.configured_budget_bytes
            );
        }
    }
}

#[test]
fn olmoe_expert_cache_diversity_reconcilable_accounting_and_selective_acquisition() {
    let rif = build_olmoe_routing_stress_rif();
    let mk_backend = || {
        CpuBackend::with_config(
            CpuBackendConfig::default()
                .with_mode(CpuExecutionMode::Optimized)
                .with_thread_count(ThreadCount::Fixed(2)),
        )
    };
    let resident = DecoderModel::load_from_owned_bytes_with_residency(
        rif.clone(),
        Limits::default(),
        &WeightResidencyConfig::resident(),
        mk_backend(),
    )
    .unwrap();

    // Diverse routing workloads:
    // - Concentrated: all tokens map to channel 0 -> experts {0, 1}
    // - Shifted: tokens map to channel 4 -> experts {4, 5}
    // - All-experts: tokens 0..8 activate all 8 experts in layer 0
    let concentrated = [0u32, 8, 16, 24];
    let shifted = [4u32, 12, 20, 28];
    let all_experts = [0u32, 1, 2, 3, 4, 5, 6, 7];

    let mut rc = resident
        .create_kv_cache(Some(32), KvCacheConfig::default())
        .unwrap();
    let ref_conc = resident.prefill(&concentrated, &mut rc).unwrap();
    rc.reset();
    let ref_all = resident.prefill(&all_experts, &mut rc).unwrap();

    let total = resident.unique_weight_bytes();
    // Budget ~65% of total: holds shared weights + ~half of experts, forcing real evictions on shifts!
    let mid_budget = (total * 65) / 100;

    for (label, cfg) in [
        (
            "streaming_sync",
            WeightResidencyConfig::streaming(mid_budget)
                .with_prefetch_depth(0)
                .with_io_buffer_bytes(4096),
        ),
        (
            "streaming_prefetch",
            WeightResidencyConfig::streaming(mid_budget)
                .with_prefetch_depth(1)
                .with_io_buffer_bytes(4096),
        ),
        (
            "hybrid_pinned",
            WeightResidencyConfig::hybrid(mid_budget)
                .with_hybrid_cache_policy(HybridCachePolicy::StablePinned)
                .with_io_buffer_bytes(4096),
        ),
        (
            "hybrid_lru",
            WeightResidencyConfig::hybrid(mid_budget)
                .with_hybrid_cache_policy(HybridCachePolicy::Lru)
                .with_io_buffer_bytes(4096),
        ),
        (
            "hybrid_expert_aware",
            WeightResidencyConfig::hybrid(mid_budget)
                .with_hybrid_cache_policy(HybridCachePolicy::ExpertAware)
                .with_io_buffer_bytes(4096),
        ),
    ] {
        let model = DecoderModel::load_from_owned_bytes_with_residency(
            rif.clone(),
            Limits::default(),
            &cfg,
            mk_backend(),
        )
        .unwrap();
        let mut cache = model
            .create_kv_cache(Some(32), KvCacheConfig::default())
            .unwrap();

        // 1. Concentrated prompt twice (tests selective loading + warm reuse!)
        model.reset_residency_counters();
        let out_conc1 = model.prefill(&concentrated, &mut cache).unwrap();
        let diff_c = out_conc1
            .iter()
            .zip(&ref_conc)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff_c < 1e-5, "OLMoE {label} concentrated diff={diff_c}");
        let st_conc1 = model.residency_stats();
        // Selective acquisition: concentrated prompt only reads <= 4 of 16 total layer-experts!
        assert!(
            st_conc1.expert_storage_bytes_read < st_conc1.total_expert_weight_bytes / 2,
            "OLMoE {label} must not load unselected experts (read {} of {})",
            st_conc1.expert_storage_bytes_read,
            st_conc1.total_expert_weight_bytes
        );

        // Repeat concentrated prompt -> ExpertAware should score high hit rate!
        cache.reset();
        let _ = model.prefill(&concentrated, &mut cache).unwrap();
        let st_conc2 = model.residency_stats();
        if label == "hybrid_expert_aware" {
            assert!(
                st_conc2.expert_cache_hits > 0,
                "ExpertAware must get cache hits on repeated concentrated routing"
            );
        }

        // 2. Shift to disjoint experts, then all-experts prompt
        cache.reset();
        let _ = model.prefill(&shifted, &mut cache).unwrap();
        cache.reset();
        let out_all = model.prefill(&all_experts, &mut cache).unwrap();
        let diff_a = out_all
            .iter()
            .zip(&ref_all)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff_a < 1e-5, "OLMoE {label} all-experts diff={diff_a}");

        // 3. Mathematical reconciliation of residency stats & zero leaks
        let st = model.residency_stats();
        assert_eq!(st.active_leased_bytes, 0, "{label}: active lease leak");
        assert_eq!(
            st.in_flight_reserved_bytes, 0,
            "{label}: in-flight reservation leak"
        );
        assert!(
            st.peak_explicitly_resident_bytes <= st.configured_budget_bytes,
            "{label}: peak {} > budget {}",
            st.peak_explicitly_resident_bytes,
            st.configured_budget_bytes
        );
        assert_eq!(
            st.expert_cache_hits + st.expert_cache_misses,
            st.expert_acquisitions,
            "{label}: expert hits + misses must equal expert acquisitions"
        );
        assert!(
            st.expert_storage_bytes_read >= st.expert_cache_miss_bytes,
            "{label}: storage reads ({}) < miss bytes ({})",
            st.expert_storage_bytes_read,
            st.expert_cache_miss_bytes
        );
    }
}
