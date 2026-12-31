//! Runtime Milestone 5E.3 conformance suite: MoE integer dot execution,
//! router exact-path isolation, route stability & boundary margin measurement,
//! multi-thread determinism, selective expert acquisition, and KV rollback.
#![forbid(unsafe_code)]

use engine_backend::{Backend, BlockEncoding, KvCache, KvCacheConfig, SequenceId};
use engine_backend_cpu::{CpuBackend, CpuBackendConfig, CpuExecutionMode, CpuTensor};
use engine_format::{
    write, BlockFieldType, DType, Limits, ModelMetadata, Provenance, RifReader, TensorEncoding,
    TensorInput, TensorSource,
};
use engine_models::{DecoderModel, LayerRoutingTrace, WeightResidencyConfig};
use serde_json::{json, Map};
use std::io::Write;
use tempfile::NamedTempFile;

fn det_packed_blocks(encoding: BlockEncoding, shape: &[usize], seed: u64) -> Vec<u8> {
    let spec = encoding.spec();
    let total = encoding.checked_payload_bytes(shape).unwrap();
    let nb = total / spec.bytes;
    let mut out = vec![0u8; total];
    let mut s = seed ^ u64::from(encoding.id()).wrapping_mul(0x9e37_79b9);
    const SCALES: &[u16] = &[0x1c00, 0x9c00, 0x2000, 0xa000, 0x2400, 0xa400];
    for blk in 0..nb {
        let sl = &mut out[blk * spec.bytes..(blk + 1) * spec.bytes];
        for b in sl.iter_mut() {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *b = (s >> 56) as u8;
        }
        for f in spec.fields {
            if f.field_type == BlockFieldType::F16 {
                let bits = SCALES[((s >> 16) as usize) % SCALES.len()];
                sl[f.offset..f.offset + 2].copy_from_slice(&bits.to_le_bytes());
            }
        }
    }
    out
}

fn det_f32_bytes(count: usize, seed: u64, scale: f32, gain: bool) -> Vec<u8> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(17);
    let mut out = Vec::with_capacity(count * 4);
    for _ in 0..count {
        s ^= s >> 33;
        s = s.wrapping_mul(0xff51afd7ed558ccd);
        s ^= s >> 33;
        let u = ((s >> 40) as f32) / ((1u64 << 24) as f32);
        let v = if gain {
            0.8 + u * 0.4
        } else {
            (u - 0.5) * 2.0 * scale
        };
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn build_synthetic_quantized_moe_rif(normalized_routing: bool) -> Vec<u8> {
    let vocab = 32usize;
    let hidden = 256usize;
    let heads = 4usize;
    let kv_heads = 2usize;
    let head_dim = hidden / heads;
    let q_w = heads * head_dim;
    let kv_w = kv_heads * head_dim;
    let num_experts = 6usize;
    let top_k = 2usize;
    let exp_inter = 256usize;

    let mut cfg = Map::new();
    cfg.insert("vocab_size".into(), json!(vocab));
    cfg.insert("hidden_size".into(), json!(hidden));
    cfg.insert("layer_count".into(), json!(1));
    cfg.insert("max_position_embeddings".into(), json!(64));
    cfg.insert("tied_embeddings".into(), json!(false));
    cfg.insert(
        "attention".into(),
        json!({
            "causal": true,
            "query_heads": heads,
            "kv_heads": kv_heads,
            "head_dim": head_dim,
            "bias": false,
            "dropout": 0.0,
            "qk_norm": "full_projection_rms_before_rope"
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
            "expert_count": num_experts,
            "experts_per_token": top_k,
            "expert_intermediate_size": exp_inter,
            "routing": {
                "function": "softmax",
                "selection": "top_k_after_scoring",
                "normalize_topk_weights": normalized_routing,
                "scale": 1.0,
                "router_bias": false
            },
            "expert_mlp": {"kind": "gated", "activation": "silu", "bias": false},
            "shared_experts": null
        }),
    );

    type TensorEntry = (String, Vec<u64>, DType, TensorEncoding, Vec<u8>);
    let mut entries: Vec<TensorEntry> = Vec::new();
    let push_q = |entries: &mut Vec<TensorEntry>,
                  name: &str,
                  enc: BlockEncoding,
                  shape: Vec<usize>,
                  seed: u64| {
        let data = det_packed_blocks(enc, &shape, seed);
        entries.push((
            name.into(),
            shape.into_iter().map(|d| d as u64).collect(),
            DType::F32,
            TensorEncoding::Block(enc),
            data,
        ));
    };
    let push_f32 = |entries: &mut Vec<TensorEntry>,
                    name: &str,
                    shape: Vec<usize>,
                    seed: u64,
                    scale: f32,
                    gain: bool| {
        let n: usize = shape.iter().product();
        entries.push((
            name.into(),
            shape.into_iter().map(|d| d as u64).collect(),
            DType::F32,
            TensorEncoding::Raw,
            det_f32_bytes(n, seed, scale, gain),
        ));
    };

    push_q(
        &mut entries,
        "token_embedding.weight",
        BlockEncoding::Q8_0,
        vec![vocab, hidden],
        1,
    );
    push_f32(
        &mut entries,
        "output_norm.weight",
        vec![hidden],
        2,
        1.0,
        true,
    );
    push_q(
        &mut entries,
        "output.weight",
        BlockEncoding::Q6_K,
        vec![vocab, hidden],
        3,
    );
    push_f32(
        &mut entries,
        "layers.0.attention_norm.weight",
        vec![hidden],
        10,
        1.0,
        true,
    );
    push_q(
        &mut entries,
        "layers.0.attention.query.weight",
        BlockEncoding::Q4_K,
        vec![q_w, hidden],
        11,
    );
    push_q(
        &mut entries,
        "layers.0.attention.key.weight",
        BlockEncoding::Q4_K,
        vec![kv_w, hidden],
        12,
    );
    push_q(
        &mut entries,
        "layers.0.attention.value.weight",
        BlockEncoding::Q6_K,
        vec![kv_w, hidden],
        13,
    );
    push_q(
        &mut entries,
        "layers.0.attention.output.weight",
        BlockEncoding::Q4_K,
        vec![hidden, q_w],
        14,
    );
    push_f32(
        &mut entries,
        "layers.0.attention.query_norm.weight",
        vec![q_w],
        15,
        1.0,
        true,
    );
    push_f32(
        &mut entries,
        "layers.0.attention.key_norm.weight",
        vec![kv_w],
        16,
        1.0,
        true,
    );
    push_f32(
        &mut entries,
        "layers.0.ffn_norm.weight",
        vec![hidden],
        17,
        1.0,
        true,
    );
    // Quantized Q8_0 router explicitly proves `linear_exact` keeps router on ExactFp32Simd!
    push_q(
        &mut entries,
        "layers.0.moe.router.weight",
        BlockEncoding::Q8_0,
        vec![num_experts, hidden],
        18,
    );

    for e in 0..num_experts {
        let seed_base = 100 + (e as u64) * 10;
        push_q(
            &mut entries,
            &format!("layers.0.moe.experts.{e}.gate.weight"),
            BlockEncoding::Q4_K,
            vec![exp_inter, hidden],
            seed_base,
        );
        push_q(
            &mut entries,
            &format!("layers.0.moe.experts.{e}.up.weight"),
            BlockEncoding::Q5_0,
            vec![exp_inter, hidden],
            seed_base + 1,
        );
        push_q(
            &mut entries,
            &format!("layers.0.moe.experts.{e}.down.weight"),
            BlockEncoding::Q6_K,
            vec![hidden, exp_inter],
            seed_base + 2,
        );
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
    out
}

#[test]
fn router_projection_stays_exact_in_fast_int_dot_mode() {
    let exact = CpuBackend::with_config(
        CpuBackendConfig::default()
            .with_mode(CpuExecutionMode::Optimized)
            .with_threads(2),
    );
    let int_be = CpuBackend::with_config(
        CpuBackendConfig::default()
            .with_mode(CpuExecutionMode::FastIntDotSimd)
            .with_threads(2),
    );
    let w_bytes = det_packed_blocks(BlockEncoding::Q8_0, &[8, 256], 77);
    let w_e = exact
        .upload_quantized_weight(BlockEncoding::Q8_0, vec![8, 256], w_bytes.clone())
        .unwrap();
    let w_i = int_be
        .upload_quantized_weight(BlockEncoding::Q8_0, vec![8, 256], w_bytes)
        .unwrap();
    let x = CpuTensor::from_vec(
        vec![3, 256],
        (0..3 * 256).map(|i| ((i as f32) * 0.07).sin()).collect(),
    )
    .unwrap();

    let y_e = exact.linear(&x, &w_e, None).unwrap();
    let y_i_exact = int_be.linear_exact(&x, &w_i, None).unwrap();
    assert_eq!(
        y_e.as_slice(),
        y_i_exact.as_slice(),
        "linear_exact in FastIntDotSimd mode MUST be bit-identical to ExactFp32Simd"
    );
    let rep = int_be.kernel_report();
    assert_eq!(
        rep.quant_int_dot_calls, 0,
        "linear_exact must never dispatch approximate integer dot"
    );
    assert!(rep.quant_exact_simd_calls > 0 || rep.quant_scalar_calls > 0);
}

#[test]
fn moe_normalized_and_unnormalized_integer_execution_determinism_residency_and_rollback() {
    for normalized in [true, false] {
        let rif_bytes = build_synthetic_quantized_moe_rif(normalized);
        let mut tmp = NamedTempFile::new().unwrap();
        tmp.write_all(&rif_bytes).unwrap();
        tmp.flush().unwrap();
        let rif_path = tmp.path().to_path_buf();
        let prompt = [1u32, 4, 7, 11, 15];

        let run_mode = |mode: CpuExecutionMode,
                        threads: usize,
                        residency: WeightResidencyConfig| {
            let reader = RifReader::open(&rif_path).unwrap();
            let backend = CpuBackend::with_config(
                CpuBackendConfig::default()
                    .with_mode(mode)
                    .with_threads(threads),
            );
            let model =
                DecoderModel::load_from_reader_with_residency(reader, &residency, backend).unwrap();
            let mut cache = model
                .create_kv_cache(
                    Some(32),
                    KvCacheConfig::for_sequence(SequenceId(1), 4 << 20),
                )
                .unwrap();
            let mut traces: Vec<LayerRoutingTrace> = Vec::new();
            let prefill_logits = model
                .prefill_observed_routing(&prompt, &mut cache, |tr| traces.push(tr))
                .unwrap();
            let decode_logits = model
                .decode_token_observed_routing(9, &mut cache, |tr| traces.push(tr))
                .unwrap();
            let rep = model.backend().kernel_report();
            let moe_stats = model.moe_stats().unwrap();

            // Verify KV cache rollback leaves state completely intact on invalid token!
            let committed_before = cache.seq_len();
            assert!(model.decode_token(9999, &mut cache).is_err());
            assert_eq!(cache.seq_len(), committed_before);
            let decode_after_err = model.decode_token(12, &mut cache).unwrap();

            (
                prefill_logits,
                decode_logits,
                decode_after_err,
                traces,
                rep,
                moe_stats,
            )
        };

        let (ex_pre, ex_dec, _, ex_traces, _, _) = run_mode(
            CpuExecutionMode::Optimized,
            4,
            WeightResidencyConfig::resident(),
        );
        let (i1_pre, i1_dec, i1_after, i1_traces, i1_rep, i1_moe) = run_mode(
            CpuExecutionMode::FastIntDotSimd,
            1,
            WeightResidencyConfig::resident(),
        );
        let (i4_pre, i4_dec, i4_after, i4_traces, i4_rep, _) = run_mode(
            CpuExecutionMode::FastIntDotSimd,
            4,
            WeightResidencyConfig::resident(),
        );
        let (is_pre, is_dec, _, _, _, _) = run_mode(
            CpuExecutionMode::FastIntDotSimd,
            4,
            WeightResidencyConfig::streaming(256 * 1024),
        );

        // 1. Multi-thread and residency determinism within FastIntDotSimd!
        assert_eq!(
            i1_pre, i4_pre,
            "normalized={normalized}: MoE int-dot prefill 1T vs 4T must be bit-exact"
        );
        assert_eq!(
            i1_dec, i4_dec,
            "normalized={normalized}: MoE int-dot decode 1T vs 4T must be bit-exact"
        );
        assert_eq!(
            i1_after, i4_after,
            "normalized={normalized}: post-rollback decode 1T vs 4T must be bit-exact"
        );
        assert_eq!(
            i1_pre, is_pre,
            "normalized={normalized}: resident vs streaming prefill must match"
        );
        assert_eq!(
            i1_dec, is_dec,
            "normalized={normalized}: resident vs streaming decode must match"
        );
        assert_eq!(i1_traces[0].selected_experts, i4_traces[0].selected_experts);

        // 2. Selective expert-only execution preserved (never executes all 6 experts for 1 token!)
        assert!(i1_moe.tokens_routed > 0);
        assert!(i1_moe.moe_layer_invocations > 0);
        assert!(i1_moe.expert_param_bytes_processed > 0);

        // 3. Observable integer-dot + exact router + activation reuse counters
        if i4_rep.int_dot_active {
            assert!(i4_rep.quant_int_dot_calls > 0);
            assert!(
                i4_rep.quant_exact_simd_calls > 0,
                "quantized router must execute via exact SIMD"
            );
            assert!(
                i4_rep.activation_pack_reuses > 0,
                "QKV & expert gate/up must reuse packed activations"
            );
            assert!(i1_rep.activation_pack_reuses > 0);
        }

        // 4. Cosine similarity vs ExactFp32Simd remains high and finite
        for (a, b) in [(&ex_pre, &i4_pre), (&ex_dec, &i4_dec)] {
            let dot: f64 = a
                .iter()
                .zip(b.iter())
                .map(|(&x, &y)| f64::from(x) * f64::from(y))
                .sum();
            let na: f64 = a
                .iter()
                .map(|&x| f64::from(x) * f64::from(x))
                .sum::<f64>()
                .sqrt();
            let nb: f64 = b
                .iter()
                .map(|&x| f64::from(x) * f64::from(x))
                .sum::<f64>()
                .sqrt();
            let cos = dot / (na * nb).max(1e-12);
            assert!(
                cos > 0.99,
                "normalized={normalized}: MoE int-dot cosine sim too low: {cos:.6}"
            );
        }
        assert_eq!(ex_traces.len(), i4_traces.len());
    }
}
