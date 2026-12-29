//! Runtime Milestone 5D.3 conformance tests: MoE router mathematics, top-k
//! tie-breaking, non-finite rejection, sparse execution with recognizable
//! expert weights, weighted aggregation, expert-grouped prefill, mixed dense &
//! packed encodings, scalar vs SIMD parity, cached vs uncached parity,
//! multithreaded bit-exact determinism, and KV cache integration.
#![forbid(unsafe_code)]

use engine_backend::{Backend, BlockEncoding, KvCache, KvCacheConfig, SequenceId};
use engine_backend_cpu::{CpuBackend, CpuBackendConfig, CpuExecutionMode, CpuReferenceBackend};
use engine_format::{
    write, DType, Limits, ModelMetadata, Provenance, TensorEncoding, TensorInput, TensorSource,
};
use engine_models::{
    compute_routing_plan, DecoderModel, MoeConfig, RouterScoreFunction, RoutingConfig,
    TopKSelectionOrder,
};
use engine_tensor::BlockFieldType;
use serde_json::{json, Map};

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

fn encode_dense(dtype: DType, vals: &[f32]) -> Vec<u8> {
    match dtype {
        DType::F32 => vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
        DType::BF16 => vals
            .iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect(),
        DType::F16 => vals
            .iter()
            .flat_map(|v| f32_to_f16_bits(*v).to_le_bytes())
            .collect(),
        other => panic!("unsupported dtype {other}"),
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
                .wrapping_add(1);
            x ^= x >> 33;
            x = x.wrapping_mul(0xff51afd7ed558ccd);
            x ^= x >> 33;
            let unit = ((x >> 40) as f32) / ((1u64 << 24) as f32);
            (unit - 0.5) * 2.0 * scale
        })
        .collect()
}

struct SyntheticMoeSpec {
    layers: usize,
    vocab: usize,
    hidden: usize,
    q_heads: usize,
    kv_heads: usize,
    experts: usize,
    top_k: usize,
    exp_inter: usize,
    normalize_topk: bool,
    mixed_encodings: bool,
}

/// Build a valid `org.rif.dhir_moe` rev 1 RIF 1.1 artifact in memory.
/// Allows optional custom override of any tensor's F32 values (used to build
/// exact recognizable expert weights and deterministic routing tests).
fn build_moe_rif(
    spec: &SyntheticMoeSpec,
    override_f32: impl Fn(&str, &[usize]) -> Option<Vec<f32>>,
) -> Vec<u8> {
    let head_dim = spec.hidden / spec.q_heads;
    let q_w = spec.q_heads * head_dim;
    let kv_w = spec.kv_heads * head_dim;

    let mut config = Map::new();
    config.insert("vocab_size".into(), json!(spec.vocab));
    config.insert("hidden_size".into(), json!(spec.hidden));
    config.insert("layer_count".into(), json!(spec.layers));
    config.insert("max_position_embeddings".into(), json!(128));
    config.insert("tied_embeddings".into(), json!(false));
    config.insert(
        "attention".into(),
        json!({
            "query_heads": spec.q_heads,
            "kv_heads": spec.kv_heads,
            "head_dim": head_dim,
            "causal": true,
            "bias": false,
            "dropout": 0.0,
            "qk_norm": "per_head_rms_before_rope"
        }),
    );
    config.insert(
        "rope".into(),
        json!({
            "theta": 10_000_000.0,
            "layout": "split_half",
            "type": "default",
            "parameters": null
        }),
    );
    config.insert(
        "normalization".into(),
        json!({
            "kind": "rms",
            "epsilon": 1e-6,
            "placement": "pre_sublayer"
        }),
    );
    config.insert(
        "moe".into(),
        json!({
            "layer_placement": "all_layers",
            "expert_count": spec.experts,
            "experts_per_token": spec.top_k,
            "expert_intermediate_size": spec.exp_inter,
            "routing": {
                "function": "softmax",
                "selection": "top_k_after_scoring",
                "normalize_topk_weights": spec.normalize_topk,
                "scale": 1.0,
                "router_bias": false
            },
            "expert_mlp": {
                "kind": "gated",
                "activation": "silu",
                "bias": false
            },
            "shared_experts": null
        }),
    );

    let metadata = ModelMetadata {
        architecture: "org.rif.dhir_moe".into(),
        configuration_version: 1,
        configuration: config,
        provenance: Provenance::default(),
    };

    type TensorEntry = (String, Vec<u64>, DType, TensorEncoding, Vec<u8>);
    let mut entries: Vec<TensorEntry> = Vec::new();
    let mut seed = 100u64;
    let mut add = |name: String, shape: Vec<usize>, dt: DType, enc: TensorEncoding| {
        seed += 1;
        let bytes = if let Some(custom) = override_f32(&name, &shape) {
            assert_eq!(enc, TensorEncoding::Raw);
            encode_dense(dt, &custom)
        } else {
            match enc {
                TensorEncoding::Raw => {
                    let count: usize = shape.iter().product();
                    let vals = if shape.len() == 1 {
                        vec![1.0f32; count]
                    } else {
                        det_vec(count, seed, 0.25)
                    };
                    encode_dense(dt, &vals)
                }
                TensorEncoding::Block(be) => encode_packed(be, &shape, seed),
            }
        };
        let shape_u64 = shape.into_iter().map(|d| d as u64).collect();
        entries.push((name, shape_u64, dt, enc, bytes));
    };

    let emb_enc = if spec.mixed_encodings {
        TensorEncoding::Block(BlockEncoding::Q8_0)
    } else {
        TensorEncoding::Raw
    };
    let out_enc = if spec.mixed_encodings {
        TensorEncoding::Block(BlockEncoding::Q6_K)
    } else {
        TensorEncoding::Raw
    };

    add(
        "token_embedding.weight".into(),
        vec![spec.vocab, spec.hidden],
        DType::F32,
        emb_enc,
    );
    add(
        "output.weight".into(),
        vec![spec.vocab, spec.hidden],
        DType::F32,
        out_enc,
    );
    add(
        "output_norm.weight".into(),
        vec![spec.hidden],
        DType::F32,
        TensorEncoding::Raw,
    );

    for l in 0..spec.layers {
        let attn_enc = if spec.mixed_encodings {
            TensorEncoding::Block(BlockEncoding::Q8_0)
        } else {
            TensorEncoding::Raw
        };
        add(
            format!("layers.{l}.attention_norm.weight"),
            vec![spec.hidden],
            DType::F32,
            TensorEncoding::Raw,
        );
        add(
            format!("layers.{l}.attention.query.weight"),
            vec![q_w, spec.hidden],
            DType::F32,
            attn_enc,
        );
        add(
            format!("layers.{l}.attention.key.weight"),
            vec![kv_w, spec.hidden],
            DType::F32,
            attn_enc,
        );
        add(
            format!("layers.{l}.attention.value.weight"),
            vec![kv_w, spec.hidden],
            DType::F32,
            attn_enc,
        );
        add(
            format!("layers.{l}.attention.query_norm.weight"),
            vec![head_dim],
            DType::F32,
            TensorEncoding::Raw,
        );
        add(
            format!("layers.{l}.attention.key_norm.weight"),
            vec![head_dim],
            DType::F32,
            TensorEncoding::Raw,
        );
        add(
            format!("layers.{l}.attention.output.weight"),
            vec![spec.hidden, q_w],
            DType::F32,
            attn_enc,
        );
        add(
            format!("layers.{l}.ffn_norm.weight"),
            vec![spec.hidden],
            DType::F32,
            TensorEncoding::Raw,
        );
        add(
            format!("layers.{l}.moe.router.weight"),
            vec![spec.experts, spec.hidden],
            DType::F32,
            TensorEncoding::Raw,
        );

        for e in 0..spec.experts {
            let (ge, ue, de, dt) = if spec.mixed_encodings {
                match e % 3 {
                    0 => (
                        TensorEncoding::Block(BlockEncoding::Q4_K),
                        TensorEncoding::Block(BlockEncoding::Q4_K),
                        TensorEncoding::Block(BlockEncoding::Q6_K),
                        DType::F32,
                    ),
                    1 => (
                        TensorEncoding::Block(BlockEncoding::Q8_0),
                        TensorEncoding::Block(BlockEncoding::Q8_0),
                        TensorEncoding::Block(BlockEncoding::Q8_0),
                        DType::F32,
                    ),
                    _ => (
                        TensorEncoding::Raw,
                        TensorEncoding::Raw,
                        TensorEncoding::Raw,
                        DType::BF16,
                    ),
                }
            } else {
                (
                    TensorEncoding::Raw,
                    TensorEncoding::Raw,
                    TensorEncoding::Raw,
                    DType::F32,
                )
            };
            add(
                format!("layers.{l}.moe.experts.{e}.gate.weight"),
                vec![spec.exp_inter, spec.hidden],
                dt,
                ge,
            );
            add(
                format!("layers.{l}.moe.experts.{e}.up.weight"),
                vec![spec.exp_inter, spec.hidden],
                dt,
                ue,
            );
            add(
                format!("layers.{l}.moe.experts.{e}.down.weight"),
                vec![spec.hidden, spec.exp_inter],
                dt,
                de,
            );
        }
    }

    entries.sort_by(|a, b| a.0.cmp(&b.0));
    let mut slices: Vec<&[u8]> = entries.iter().map(|e| e.4.as_slice()).collect();
    let mut inputs: Vec<TensorInput<'_>> = entries
        .iter()
        .enumerate()
        .zip(slices.iter_mut())
        .map(|((idx, (name, shape, dt, enc, _)), slice)| TensorInput {
            id: (idx + 1) as u32,
            name: name.as_str(),
            dtype: *dt,
            encoding: *enc,
            shape: shape.as_slice(),
            source: TensorSource::Data(slice),
        })
        .collect();

    let mut out = Vec::new();
    write(&mut out, &metadata, &mut inputs, &mut [], Limits::default()).unwrap();
    out
}

fn diff_max_abs(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

// ============================================================================
// Router unit tests (Section 29)
// ============================================================================

#[test]
fn router_top1_top2_topk_eq_e_ties_large_ranges_normalization_and_nonfinite() {
    let mk_cfg = |e, k, norm| MoeConfig {
        expert_count: e,
        experts_per_token: k,
        expert_intermediate_size: 16,
        routing: RoutingConfig {
            function: RouterScoreFunction::Softmax,
            selection: TopKSelectionOrder::AfterScoring,
            normalize_topk_weights: norm,
            scale: 1.0,
            router_bias: false,
        },
    };

    // 1. Top-1 routing.
    let (p1, _) =
        compute_routing_plan(&[0.1, 2.5, -1.0, 0.4], 1, &mk_cfg(4, 1, true), false).unwrap();
    assert_eq!(p1.selected_experts, vec![vec![1]]);
    assert!((p1.selected_weights[0][0] - 1.0).abs() < 1e-6);
    assert_eq!(p1.active_expert_count(), 1);
    assert_eq!(p1.skipped_expert_count(), 3);

    // 2. Top-2 routing with unequal probabilities, normalization ON vs OFF.
    let logits = [1.0f32, 3.0, 2.0, 0.0];
    let (p2_norm, probs_opt) = compute_routing_plan(&logits, 1, &mk_cfg(4, 2, true), true).unwrap();
    let (p2_raw, _) = compute_routing_plan(&logits, 1, &mk_cfg(4, 2, false), false).unwrap();
    assert_eq!(p2_norm.selected_experts, vec![vec![1, 2]]);
    assert_eq!(p2_raw.selected_experts, vec![vec![1, 2]]);
    assert!((p2_norm.weight_sums[0] - 1.0).abs() < 1e-6);
    assert!(p2_raw.weight_sums[0] < 0.99 && p2_raw.weight_sums[0] > 0.8);
    let probs = probs_opt.unwrap();
    assert!((probs.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    assert!((p2_raw.selected_weights[0][0] - probs[1]).abs() < 1e-6);
    assert!((p2_norm.selected_weights[0][0] - probs[1] / (probs[1] + probs[2])).abs() < 1e-6);

    // 3. Top-k == expert_count selects all experts without duplicates.
    let (p_all, _) = compute_routing_plan(&[0.0, 1.0, 2.0], 1, &mk_cfg(3, 3, true), false).unwrap();
    assert_eq!(p_all.selected_experts, vec![vec![2, 1, 0]]);
    assert_eq!(p_all.active_expert_count(), 3);
    assert_eq!(p_all.skipped_expert_count(), 0);

    // 4. Exact tie-breaking deterministically selects smaller expert_id.
    let (p_tie, _) =
        compute_routing_plan(&[1.0, 1.0, 1.0, 1.0], 1, &mk_cfg(4, 2, true), false).unwrap();
    assert_eq!(p_tie.selected_experts, vec![vec![0, 1]]);
    assert!((p_tie.selected_weights[0][0] - 0.5).abs() < 1e-6);
    assert!((p_tie.selected_weights[0][1] - 0.5).abs() < 1e-6);

    // 5. Large positive & negative score ranges stay finite and stable.
    let (p_big, _) = compute_routing_plan(
        &[-1000.0, 999.0, 1000.0, -500.0],
        1,
        &mk_cfg(4, 2, true),
        false,
    )
    .unwrap();
    assert_eq!(p_big.selected_experts, vec![vec![2, 1]]);
    assert!(p_big.selected_weights[0]
        .iter()
        .all(|w| w.is_finite() && *w > 0.0));
    assert!((p_big.weight_sums[0] - 1.0).abs() < 1e-6);

    // 6. Non-finite scores fail explicitly.
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(compute_routing_plan(&[0.0, bad, 1.0], 1, &mk_cfg(3, 2, true), false).is_err());
    }

    // 7. Invalid router shape fails explicitly.
    assert!(compute_routing_plan(&[0.0, 1.0], 1, &mk_cfg(4, 2, true), false).is_err());
}

// ============================================================================
// Recognizable expert weights: proves ONLY selected experts execute and exact
// weighted aggregation matches hand calculation!
// ============================================================================

#[test]
fn sparse_execution_with_recognizable_experts_matches_exact_weighted_sum() {
    // 1 layer, hidden=8, 4 experts, top_k=2, exp_inter=4.
    // Attention output is zeroed (`attn_o = 0`) so post-attention residual == embedding!
    // Token 0 embeds to [1,0,0,0, 0,0,0,0] -> routes strongly to experts (0, 2).
    // Token 1 embeds to [0,1,0,0, 0,0,0,0] -> routes strongly to experts (1, 3).
    // Each expert e writes a unique recognizable constant magnitude `10^(e+1)` on channel `e`!
    let spec = SyntheticMoeSpec {
        layers: 1,
        vocab: 4,
        hidden: 8,
        q_heads: 2,
        kv_heads: 2,
        experts: 4,
        top_k: 2,
        exp_inter: 4,
        normalize_topk: true,
        mixed_encodings: false,
    };

    let rif = build_moe_rif(&spec, |name, shape| match name {
        "token_embedding.weight" => {
            let mut w = vec![0.0f32; 4 * 8];
            w[0] = 1.0; // tok 0
            w[8 + 1] = 1.0; // tok 1
            w[16] = 1.0; // tok 2 (same route as tok 0)
            w[24 + 2] = 1.0; // tok 3
            Some(w)
        }
        "output.weight" => {
            // Identity-like projection on first 4 channels.
            let mut w = vec![0.0f32; 4 * 8];
            for r in 0..4 {
                w[r * 8 + r] = 1.0;
            }
            Some(w)
        }
        "layers.0.attention.output.weight" => Some(vec![0.0f32; shape.iter().product()]),
        "layers.0.moe.router.weight" => {
            // [4, 8]
            let mut w = vec![0.0f32; 4 * 8];
            // Token 0 (col 0): expert 0 = +4.0, expert 2 = +2.0, others = -4.0.
            w[0] = 4.0;
            w[8] = -4.0;
            w[2 * 8] = 2.0;
            w[3 * 8] = -4.0;
            // Token 1 (col 1): expert 1 = +3.0, expert 3 = +3.0 (exact tie!), others = -4.0.
            w[1] = -4.0;
            w[8 + 1] = 3.0;
            w[2 * 8 + 1] = -4.0;
            w[3 * 8 + 1] = 3.0;
            Some(w)
        }
        n if n.starts_with("layers.0.moe.experts.") => {
            let parts: Vec<&str> = n.split('.').collect();
            let e: usize = parts[4].parse().unwrap();
            let proj = parts[5];
            match proj {
                "gate" | "up" => {
                    // Row 0 sums all input features (= sqrt(8) after RMSNorm for unit basis vecs).
                    let mut w = vec![0.0f32; 4 * 8];
                    w[..8].fill(0.5);
                    Some(w)
                }
                "down" => {
                    // Distinct recognizable signature per expert: channel `e` gets `(e + 1) as f32`.
                    let mut w = vec![0.0f32; 8 * 4];
                    w[e * 4] = (e + 1) as f32;
                    Some(w)
                }
                _ => None,
            }
        }
        _ => None,
    });

    let model = DecoderModel::load_from_bytes(&rif, CpuReferenceBackend::default()).unwrap();

    // Single token 0 -> selects ONLY experts {0, 2}; experts {1, 3} MUST NOT execute!
    let mut traces = Vec::new();
    let mut executed_experts = Vec::new();
    let mut moe_out_tok0 = Vec::new();
    let _ = model
        .forward_observed_logits_with_routing(
            &[0],
            |layer, name, tensor| {
                if layer == Some(0) && name == "moe_output" {
                    moe_out_tok0 = model.backend().tensor_to_f32_vec(tensor).unwrap();
                }
            },
            |tr| traces.push(tr),
            |_layer, eid, name, _t| {
                if name == "down" {
                    executed_experts.push(eid);
                }
            },
        )
        .unwrap();

    assert_eq!(traces.len(), 1);
    assert_eq!(traces[0].selected_experts, vec![vec![0, 2]]);
    assert_eq!(
        executed_experts,
        vec![0, 2],
        "only selected experts must execute"
    );

    let stats = model.moe_stats().unwrap();
    assert_eq!(stats.expert_ffns_executed, 2);
    assert_eq!(stats.unused_experts_skipped, 2);
    assert_eq!(stats.layer_expert_executions[0], vec![1, 0, 1, 0]);

    // Unselected channels 1 and 3 must be EXACTLY 0.0; selected channels 0 and 2 must be positive
    // and match exact weighted ratio: w0 * 1 vs w2 * 3!
    assert_eq!(moe_out_tok0[1], 0.0);
    assert_eq!(moe_out_tok0[3], 0.0);
    assert!(moe_out_tok0[0] > 0.0 && moe_out_tok0[2] > 0.0);
    let w0 = traces[0].selected_weights[0][0];
    let w2 = traces[0].selected_weights[0][1];
    let expected_ratio = (w0 * 1.0) / (w2 * 3.0);
    let actual_ratio = moe_out_tok0[0] / moe_out_tok0[2];
    assert!(
        (actual_ratio - expected_ratio).abs() < 1e-5,
        "weighted aggregation mismatch: actual={actual_ratio}, expected={expected_ratio}"
    );

    // Multi-token prompt [0, 1, 2] -> uneven groups: experts 0 & 2 get 2 tokens ([0,2]), experts 1 & 3 get 1 token ([1])!
    model.reset_moe_stats();
    let mut multi_traces = Vec::new();
    let _ = model
        .forward_observed_logits_with_routing(
            &[0, 1, 2],
            |_, _, _| {},
            |tr| multi_traces.push(tr),
            |_, _, _, _| {},
        )
        .unwrap();
    assert_eq!(multi_traces[0].expert_token_counts, vec![2, 1, 2, 1]);
    let mstats = model.moe_stats().unwrap();
    assert_eq!(mstats.total_expert_assignments, 6); // 3 tokens * top-2
    assert_eq!(mstats.expert_ffns_executed, 4);
    assert_eq!(mstats.unused_experts_skipped, 0);
}

// ============================================================================
// Mixed dense + packed encodings, scalar vs SIMD parity, grouped vs per-token,
// cached vs uncached, and 1T/2T/4T/8T bit-exact thread determinism
// ============================================================================

#[test]
fn moe_mixed_packed_scalar_vs_simd_grouped_cached_and_thread_determinism() {
    // 256-aligned hidden & exp_inter so Q4_K / Q6_K / Q8_0 / BF16 all mix cleanly!
    let spec = SyntheticMoeSpec {
        layers: 2,
        vocab: 32,
        hidden: 256,
        q_heads: 4,
        kv_heads: 2,
        experts: 6,
        top_k: 2,
        exp_inter: 256,
        normalize_topk: true,
        mixed_encodings: true,
    };
    let rif = build_moe_rif(&spec, |_, _| None);
    let prompt = vec![1u32, 5, 9, 13, 17, 21, 25, 29];

    // 1. Scalar reference (grouped & per-token & cached).
    let scalar = DecoderModel::load_from_bytes(&rif, CpuReferenceBackend::default()).unwrap();
    let scalar_grouped = scalar.forward_last_logits(&prompt).unwrap();
    let scalar_per_tok = scalar.forward_moe_per_token_last_logits(&prompt).unwrap();
    let err_pt = diff_max_abs(&scalar_grouped, &scalar_per_tok);
    assert!(
        err_pt < 1e-4,
        "scalar grouped vs per-token max_abs={err_pt}"
    );

    let mut scalar_cache = scalar
        .create_kv_cache(Some(32), KvCacheConfig::default())
        .unwrap();
    let scalar_prefill = scalar.prefill(&prompt[..6], &mut scalar_cache).unwrap();
    let _ = scalar_prefill;
    let _ = scalar.decode_token(prompt[6], &mut scalar_cache).unwrap();
    let scalar_cached = scalar.decode_token(prompt[7], &mut scalar_cache).unwrap();
    assert!(
        diff_max_abs(&scalar_grouped, &scalar_cached) < 1e-4,
        "scalar cached vs uncached mismatch"
    );

    // Verify single-token decode executed exactly 2 experts per layer (4 skipped/layer).
    scalar.reset_moe_stats();
    let _ = scalar.decode_token(3, &mut scalar_cache).unwrap();
    let dec_stats = scalar.moe_stats().unwrap();
    assert_eq!(dec_stats.moe_layer_invocations, 2);
    assert_eq!(dec_stats.expert_ffns_executed, 4); // 2 layers * top-2
    assert_eq!(dec_stats.unused_experts_skipped, 8); // 2 layers * (6 - 2)

    // 2. Optimized SIMD across 1T, 2T, 4T, 8T -> bit-exact across ALL thread counts!
    let mut opt_1t_prefill = Vec::new();
    let mut opt_1t_decode = Vec::new();
    for threads in [1usize, 2, 4, 8] {
        let backend = CpuBackend::try_with_config(
            CpuBackendConfig::default()
                .with_mode(CpuExecutionMode::Optimized)
                .with_threads(threads),
        )
        .unwrap();
        let model = DecoderModel::load_from_bytes(&rif, backend).unwrap();
        let mut cache = model
            .create_kv_cache(Some(32), KvCacheConfig::default())
            .unwrap();
        let pre = model.prefill(&prompt, &mut cache).unwrap();
        let dec = model.decode_token(3, &mut cache).unwrap();

        // SIMD vs scalar tolerance check (FMA contraction + horizontal reduction).
        let err_vs_scalar = diff_max_abs(&scalar_grouped, &pre);
        let max_mag = scalar_grouped
            .iter()
            .map(|v| v.abs())
            .fold(1.0f32, f32::max);
        let rel_vs_scalar = err_vs_scalar / max_mag;
        assert!(
            err_vs_scalar < 5e-3 && rel_vs_scalar < 1e-4,
            "SIMD {threads}T vs scalar max_abs={err_vs_scalar}, rel={rel_vs_scalar} (max_mag={max_mag})"
        );
        let argmax = |v: &[f32]| {
            v.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0
        };
        assert_eq!(
            argmax(&scalar_grouped),
            argmax(&pre),
            "SIMD {threads}T top-1 differs from scalar"
        );

        if threads == 1 {
            opt_1t_prefill = pre;
            opt_1t_decode = dec;
        } else {
            assert!(
                pre.iter()
                    .zip(&opt_1t_prefill)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "prefill not bit-exact between 1T and {threads}T"
            );
            assert!(
                dec.iter()
                    .zip(&opt_1t_decode)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "decode not bit-exact between 1T and {threads}T"
            );
        }
    }

    // 3. KV sequence isolation & reset bit-exact check on MoE model.
    let backend = CpuBackend::try_with_config(
        CpuBackendConfig::default()
            .with_mode(CpuExecutionMode::Optimized)
            .with_threads(2),
    )
    .unwrap();
    let model = DecoderModel::load_from_bytes(&rif, backend).unwrap();
    let mut ca = model
        .create_kv_cache(
            Some(32),
            KvCacheConfig::for_sequence(SequenceId(1), 16 << 20),
        )
        .unwrap();
    let mut cb = model
        .create_kv_cache(
            Some(32),
            KvCacheConfig::for_sequence(SequenceId(2), 16 << 20),
        )
        .unwrap();
    let pa = model.prefill(&prompt, &mut ca).unwrap();
    let _ = model.prefill(&[2, 4, 6, 8], &mut cb).unwrap();
    let da = model.decode_token(3, &mut ca).unwrap();
    ca.reset();
    let pa2 = model.prefill(&prompt, &mut ca).unwrap();
    let da2 = model.decode_token(3, &mut ca).unwrap();
    assert_eq!(pa, pa2);
    assert_eq!(da, da2);
}
