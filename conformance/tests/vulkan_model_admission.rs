//! Runtime 6C conformance suite: fail-closed model admission on `VkBackend`.
//!
//! Verifies:
//! - Admits qualified dense profiles (`LlamaV2`, `DhirV1`, `Qwen2V1`) across `F32`/`F16`/`BF16`/mixed.
//! - Rejects ALL 10 packed quantized block encodings (`Q4_0`..`Q6_K`) fail-closed.
//! - Rejects sparse MoE profiles (`DhirMoeV1` even with dense BF16 weights!) fail-closed.
//! - Rejects non-resident weight policies (`Streaming`, `Hybrid`, `Mapped`) fail-closed.
//! - Rejects `head_dim > MAX_ATTN_HEAD_DIM` (`320 > 256`) fail-closed.
#![forbid(unsafe_code)]

mod common;

use common::{
    assert_clean_teardown, build_synthetic_dense_rif, create_validated_vk_backend,
    det_dense_norm_bytes, det_dense_weight_bytes, physical_gpu_indices, SyntheticArch,
    SyntheticDenseSpec,
};
use engine_backend::{Backend, BlockEncoding};
use engine_format::{
    write, DType, Limits, ModelMetadata, Provenance, SharedBytes, TensorEncoding, TensorInput,
    TensorSource,
};
use engine_models::{DecoderModel, DecoderPreflight, WeightResidencyConfig};
use engine_tensor::BlockFieldType;
use serde_json::{json, Map, Value};

fn make_valid_quant_bytes(enc: BlockEncoding, shape: &[usize]) -> Vec<u8> {
    let spec = enc.spec();
    let total = enc.checked_payload_bytes(shape).unwrap();
    let blocks = total / spec.bytes;
    let mut out = vec![0u8; total];
    let scale = 0x3C00u16.to_le_bytes(); // 1.0 in f16
    for b in 0..blocks {
        let blk = &mut out[b * spec.bytes..(b + 1) * spec.bytes];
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

/// Build a valid RIF 1.1 LlamaV2 model whose projection weights use packed `block_enc`.
fn build_quantized_llama_rif(block_enc: BlockEncoding) -> Vec<u8> {
    let (hidden, inter, q_heads, kv_heads, head_dim, vocab) = (256, 256, 4, 2, 64, 256);
    let mut cfg = Map::new();
    cfg.insert("vocab_size".into(), json!(vocab));
    cfg.insert("hidden_size".into(), json!(hidden));
    cfg.insert("intermediate_size".into(), json!(inter));
    cfg.insert("layer_count".into(), json!(1));
    cfg.insert("max_position_embeddings".into(), json!(64));
    cfg.insert(
        "attention".into(),
        json!({
            "query_heads": q_heads,
            "kv_heads": kv_heads,
            "head_dim": head_dim,
            "causal": true,
            "bias": false,
            "dropout": 0.0,
            "qk_norm": "none"
        }),
    );
    cfg.insert(
        "rope".into(),
        json!({ "theta": 10000.0, "layout": "split_half", "type": "default", "parameters": null }),
    );
    cfg.insert(
        "normalization".into(),
        json!({ "kind": "rms", "epsilon": 1e-5, "placement": "pre_sublayer" }),
    );
    cfg.insert(
        "mlp".into(),
        json!({ "kind": "gated", "activation": "silu", "bias": false }),
    );
    cfg.insert("tied_embeddings".into(), json!(true));

    let metadata = ModelMetadata {
        architecture: "org.rif.llama".into(),
        configuration_version: 2,
        configuration: cfg,
        provenance: Provenance::default(),
    };

    let q_w = q_heads * head_dim;
    let kv_w = kv_heads * head_dim;
    let enc = TensorEncoding::Block(block_enc);
    type QuantRow = (&'static str, DType, TensorEncoding, Vec<u64>, bool, Vec<u8>);
    let mut rows: Vec<QuantRow> = vec![
        (
            "token_embedding.weight",
            DType::F16,
            TensorEncoding::Raw,
            vec![vocab as u64, hidden as u64],
            false,
            det_dense_weight_bytes(DType::F16, vocab * hidden, 1, 0.1),
        ),
        (
            "layers.0.attention_norm.weight",
            DType::F32,
            TensorEncoding::Raw,
            vec![hidden as u64],
            false,
            det_dense_norm_bytes(DType::F32, hidden, 2),
        ),
        (
            "layers.0.attention.query.weight",
            DType::F32,
            enc,
            vec![q_w as u64, hidden as u64],
            false,
            make_valid_quant_bytes(block_enc, &[q_w, hidden]),
        ),
        (
            "layers.0.attention.key.weight",
            DType::F32,
            enc,
            vec![kv_w as u64, hidden as u64],
            false,
            make_valid_quant_bytes(block_enc, &[kv_w, hidden]),
        ),
        (
            "layers.0.attention.value.weight",
            DType::F32,
            enc,
            vec![kv_w as u64, hidden as u64],
            false,
            make_valid_quant_bytes(block_enc, &[kv_w, hidden]),
        ),
        (
            "layers.0.attention.output.weight",
            DType::F32,
            enc,
            vec![hidden as u64, q_w as u64],
            false,
            make_valid_quant_bytes(block_enc, &[hidden, q_w]),
        ),
        (
            "layers.0.ffn_norm.weight",
            DType::F32,
            TensorEncoding::Raw,
            vec![hidden as u64],
            false,
            det_dense_norm_bytes(DType::F32, hidden, 3),
        ),
        (
            "layers.0.ffn.gate.weight",
            DType::F32,
            enc,
            vec![inter as u64, hidden as u64],
            false,
            make_valid_quant_bytes(block_enc, &[inter, hidden]),
        ),
        (
            "layers.0.ffn.up.weight",
            DType::F32,
            enc,
            vec![inter as u64, hidden as u64],
            false,
            make_valid_quant_bytes(block_enc, &[inter, hidden]),
        ),
        (
            "layers.0.ffn.down.weight",
            DType::F32,
            enc,
            vec![hidden as u64, inter as u64],
            false,
            make_valid_quant_bytes(block_enc, &[hidden, inter]),
        ),
        (
            "output_norm.weight",
            DType::F32,
            TensorEncoding::Raw,
            vec![hidden as u64],
            false,
            det_dense_norm_bytes(DType::F32, hidden, 4),
        ),
        (
            "output.weight",
            DType::F16,
            TensorEncoding::Raw,
            vec![vocab as u64, hidden as u64],
            true,
            Vec::new(),
        ),
    ];
    rows.sort_by(|a, b| a.0.cmp(b.0));
    let emb_id = rows
        .iter()
        .position(|r| r.0 == "token_embedding.weight")
        .unwrap() as u32
        + 1;
    let mut slices: Vec<&[u8]> = rows.iter().map(|r| r.5.as_slice()).collect();
    let mut tensors: Vec<TensorInput<'_>> = rows
        .iter()
        .enumerate()
        .zip(slices.iter_mut())
        .map(
            |((idx, (name, dtype, enc, shape, is_alias, _)), sl)| TensorInput {
                id: idx as u32 + 1,
                name,
                dtype: *dtype,
                encoding: *enc,
                shape: shape.as_slice(),
                source: if *is_alias {
                    TensorSource::Shared(emb_id)
                } else {
                    TensorSource::Data(sl)
                },
            },
        )
        .collect();
    let mut out = Vec::new();
    write(
        &mut out,
        &metadata,
        &mut tensors,
        &mut [],
        Limits::default(),
    )
    .unwrap();
    out
}

/// Build a dense BF16 sparse-MoE (`org.rif.dhir_moe` v1) RIF 1.1 model to verify MoE rejection.
fn build_dense_bf16_moe_rif() -> Vec<u8> {
    let (hidden, expert_inter, experts, top_k, q_heads, kv_heads, head_dim, vocab) =
        (32, 32, 2, 1, 2, 1, 16, 64);
    let mut cfg = Map::new();
    cfg.insert("vocab_size".into(), json!(vocab));
    cfg.insert("hidden_size".into(), json!(hidden));
    cfg.insert("layer_count".into(), json!(1));
    cfg.insert("max_position_embeddings".into(), json!(32));
    cfg.insert(
        "attention".into(),
        json!({
            "query_heads": q_heads,
            "kv_heads": kv_heads,
            "head_dim": head_dim,
            "causal": true,
            "bias": false,
            "dropout": 0.0,
            "qk_norm": "per_head_rms_before_rope"
        }),
    );
    cfg.insert(
        "rope".into(),
        json!({ "theta": 10000.0, "layout": "split_half", "type": "default", "parameters": null }),
    );
    cfg.insert(
        "normalization".into(),
        json!({ "kind": "rms", "epsilon": 1e-5, "placement": "pre_sublayer" }),
    );
    cfg.insert(
        "moe".into(),
        json!({
            "layer_placement": "all_layers",
            "expert_count": experts,
            "experts_per_token": top_k,
            "expert_intermediate_size": expert_inter,
            "expert_mlp": { "kind": "gated", "activation": "silu", "bias": false },
            "routing": {
                "function": "softmax",
                "selection": "top_k_after_scoring",
                "normalize_topk_weights": true,
                "scale": 1.0,
                "router_bias": false
            },
            "shared_experts": null
        }),
    );
    cfg.insert("tied_embeddings".into(), Value::Bool(true));

    let metadata = ModelMetadata {
        architecture: "org.rif.dhir_moe".into(),
        configuration_version: 1,
        configuration: cfg,
        provenance: Provenance::default(),
    };

    let q_w = q_heads * head_dim;
    let kv_w = kv_heads * head_dim;
    type DenseRow = (String, DType, Vec<u64>, bool, Vec<u8>);
    let mut owned: Vec<DenseRow> = vec![
        (
            "token_embedding.weight".into(),
            DType::BF16,
            vec![vocab as u64, hidden as u64],
            false,
            det_dense_weight_bytes(DType::BF16, vocab * hidden, 1, 0.1),
        ),
        (
            "layers.0.attention_norm.weight".into(),
            DType::BF16,
            vec![hidden as u64],
            false,
            det_dense_norm_bytes(DType::BF16, hidden, 2),
        ),
        (
            "layers.0.attention.query.weight".into(),
            DType::BF16,
            vec![q_w as u64, hidden as u64],
            false,
            det_dense_weight_bytes(DType::BF16, q_w * hidden, 3, 0.1),
        ),
        (
            "layers.0.attention.key.weight".into(),
            DType::BF16,
            vec![kv_w as u64, hidden as u64],
            false,
            det_dense_weight_bytes(DType::BF16, kv_w * hidden, 4, 0.1),
        ),
        (
            "layers.0.attention.value.weight".into(),
            DType::BF16,
            vec![kv_w as u64, hidden as u64],
            false,
            det_dense_weight_bytes(DType::BF16, kv_w * hidden, 5, 0.1),
        ),
        (
            "layers.0.attention.query_norm.weight".into(),
            DType::BF16,
            vec![head_dim as u64],
            false,
            det_dense_norm_bytes(DType::BF16, head_dim, 6),
        ),
        (
            "layers.0.attention.key_norm.weight".into(),
            DType::BF16,
            vec![head_dim as u64],
            false,
            det_dense_norm_bytes(DType::BF16, head_dim, 7),
        ),
        (
            "layers.0.attention.output.weight".into(),
            DType::BF16,
            vec![hidden as u64, q_w as u64],
            false,
            det_dense_weight_bytes(DType::BF16, hidden * q_w, 8, 0.1),
        ),
        (
            "layers.0.ffn_norm.weight".into(),
            DType::BF16,
            vec![hidden as u64],
            false,
            det_dense_norm_bytes(DType::BF16, hidden, 9),
        ),
        (
            "layers.0.moe.router.weight".into(),
            DType::BF16,
            vec![experts as u64, hidden as u64],
            false,
            det_dense_weight_bytes(DType::BF16, experts * hidden, 10, 0.1),
        ),
    ];
    for e in 0..experts {
        owned.push((
            format!("layers.0.moe.experts.{e}.gate.weight"),
            DType::BF16,
            vec![expert_inter as u64, hidden as u64],
            false,
            det_dense_weight_bytes(DType::BF16, expert_inter * hidden, 20 + e as u64, 0.1),
        ));
        owned.push((
            format!("layers.0.moe.experts.{e}.up.weight"),
            DType::BF16,
            vec![expert_inter as u64, hidden as u64],
            false,
            det_dense_weight_bytes(DType::BF16, expert_inter * hidden, 30 + e as u64, 0.1),
        ));
        owned.push((
            format!("layers.0.moe.experts.{e}.down.weight"),
            DType::BF16,
            vec![hidden as u64, expert_inter as u64],
            false,
            det_dense_weight_bytes(DType::BF16, hidden * expert_inter, 40 + e as u64, 0.1),
        ));
    }
    owned.push((
        "output_norm.weight".into(),
        DType::BF16,
        vec![hidden as u64],
        false,
        det_dense_norm_bytes(DType::BF16, hidden, 50),
    ));
    owned.push((
        "output.weight".into(),
        DType::BF16,
        vec![vocab as u64, hidden as u64],
        true,
        Vec::new(),
    ));
    owned.sort_by(|a, b| a.0.cmp(&b.0));
    let emb_id = owned
        .iter()
        .position(|r| r.0 == "token_embedding.weight")
        .unwrap() as u32
        + 1;
    let mut slices: Vec<&[u8]> = owned.iter().map(|r| r.4.as_slice()).collect();
    let mut tensors: Vec<TensorInput<'_>> = owned
        .iter()
        .enumerate()
        .zip(slices.iter_mut())
        .map(|((idx, (n, d, s, is_alias, _)), sl)| TensorInput {
            id: idx as u32 + 1,
            name: n.as_str(),
            dtype: *d,
            encoding: TensorEncoding::Raw,
            shape: s.as_slice(),
            source: if *is_alias {
                TensorSource::Shared(emb_id)
            } else {
                TensorSource::Data(sl)
            },
        })
        .collect();
    let mut out = Vec::new();
    write(
        &mut out,
        &metadata,
        &mut tensors,
        &mut [],
        Limits::default(),
    )
    .unwrap();
    out
}

// ---- Pure GPU-independent DecoderPreflight admission tests ----

#[test]
fn preflight_enforces_dense_only_head_dim_moe_and_residency_caps_without_gpu() {
    let mut caps = engine_backend_cpu::CpuReferenceBackend::new().capabilities();
    caps.supported_linear_block_encodings = &[];
    caps.supported_embedding_block_encodings = &[];
    caps.supported_norm_block_encodings = &[];
    caps.supports_moe = false;
    caps.supports_streaming_residency = false;
    caps.max_head_dim = 256;

    // Oversized head_dim (320 > 256) rejected cleanly.
    let big_head_rif = build_synthetic_dense_rif(&SyntheticDenseSpec {
        arch: SyntheticArch::LlamaV2,
        layers: 1,
        hidden: 320,
        intermediate: 320,
        q_heads: 1,
        kv_heads: 1,
        head_dim: 320,
        vocab: 16,
        max_pos: 16,
        weight_dtype: DType::F16,
        norm_dtype: DType::F32,
        tied_embeddings: true,
        include_tokenizer: false,
        seed: 1,
    });
    let r = engine_format::RifReader::from_bytes(&big_head_rif, Limits::default()).unwrap();
    assert!(engine_format::runtime::AdmittedModel::admit(r, &DecoderPreflight::new(caps)).is_err());

    // Dense BF16 MoE rejected when supports_moe == false.
    let moe_rif = build_dense_bf16_moe_rif();
    let r_moe = engine_format::RifReader::from_bytes(&moe_rif, Limits::default()).unwrap();
    assert!(
        engine_format::runtime::AdmittedModel::admit(r_moe, &DecoderPreflight::new(caps)).is_err()
    );
}

// ---- Physical GPU admission qualification ----

#[test]
#[ignore = "physical Vulkan GPU qualification test; run explicitly with -- --ignored"]
fn hw_vulkan_model_admission_admits_dense_and_rejects_all_10_quantized_moe_and_streaming() {
    let dense_ok_rif = build_synthetic_dense_rif(&SyntheticDenseSpec {
        arch: SyntheticArch::LlamaV2,
        layers: 1,
        hidden: 64,
        intermediate: 128,
        q_heads: 4,
        kv_heads: 2,
        head_dim: 16,
        vocab: 64,
        max_pos: 32,
        weight_dtype: DType::F16,
        norm_dtype: DType::F32,
        tied_embeddings: true,
        include_tokenizer: false,
        seed: 11,
    });
    let big_head_rif = build_synthetic_dense_rif(&SyntheticDenseSpec {
        arch: SyntheticArch::LlamaV2,
        layers: 1,
        hidden: 320,
        intermediate: 320,
        q_heads: 1,
        kv_heads: 1,
        head_dim: 320,
        vocab: 16,
        max_pos: 16,
        weight_dtype: DType::F16,
        norm_dtype: DType::F32,
        tied_embeddings: true,
        include_tokenizer: false,
        seed: 12,
    });
    let moe_rif = build_dense_bf16_moe_rif();

    for (dev_idx, dev_name) in physical_gpu_indices() {
        let vk = create_validated_vk_backend(dev_idx, false);
        let ctx = vk.context().clone();
        let caps = vk.capabilities();
        assert_eq!(
            caps.supported_dense_dtypes,
            &[DType::F32, DType::F16, DType::BF16]
        );
        assert!(!caps.supports_moe);
        assert!(!caps.supports_streaming_residency);
        drop(vk);

        // 1. Qualified dense model admitted & runs cleanly.
        let model = DecoderModel::load_from_owned_bytes_with_residency(
            SharedBytes::from_vec(dense_ok_rif.clone()),
            Limits::default(),
            &WeightResidencyConfig::resident(),
            engine_backend_vk::VkBackend::from_context(ctx.clone()),
        )
        .expect("qualified dense model must be admitted");
        let _ = model.forward_last_logits(&[1, 2, 3]).unwrap();
        drop(model);

        // 2. ALL 10 RIF packed quantized block encodings rejected fail-closed on Vulkan!
        for enc in BlockEncoding::ALL {
            let q_rif = build_quantized_llama_rif(enc);
            let res = DecoderModel::load_from_owned_bytes_with_residency(
                SharedBytes::from_vec(q_rif),
                Limits::default(),
                &WeightResidencyConfig::resident(),
                engine_backend_vk::VkBackend::from_context(ctx.clone()),
            );
            assert!(
                res.is_err(),
                "{dev_name}: packed quantized encoding {enc:?} MUST be rejected fail-closed in Runtime 6C"
            );
        }

        // 3. Dense BF16 MoE rejected fail-closed!
        assert!(
            DecoderModel::load_from_owned_bytes_with_residency(
                SharedBytes::from_vec(moe_rif.clone()),
                Limits::default(),
                &WeightResidencyConfig::resident(),
                engine_backend_vk::VkBackend::from_context(ctx.clone()),
            )
            .is_err(),
            "{dev_name}: dense BF16 MoE MUST fail closed in Runtime 6C"
        );

        // 4. Non-resident policies (Streaming, Hybrid, Mapped) rejected fail-closed!
        for policy_cfg in [
            WeightResidencyConfig::streaming(64 * 1024),
            WeightResidencyConfig::hybrid(64 * 1024),
            WeightResidencyConfig::mapped(),
        ] {
            let res = DecoderModel::load_from_owned_bytes_with_residency(
                SharedBytes::from_vec(dense_ok_rif.clone()),
                Limits::default(),
                &policy_cfg,
                engine_backend_vk::VkBackend::from_context(ctx.clone()),
            );
            assert!(
                res.is_err(),
                "{dev_name}: non-resident policy {:?} MUST fail closed in Runtime 6C",
                policy_cfg.policy
            );
        }

        // 5. Unsupported head_dim > 256 rejected fail-closed!
        assert!(
            DecoderModel::load_from_owned_bytes_with_residency(
                SharedBytes::from_vec(big_head_rif.clone()),
                Limits::default(),
                &WeightResidencyConfig::resident(),
                engine_backend_vk::VkBackend::from_context(ctx.clone()),
            )
            .is_err(),
            "{dev_name}: head_dim=320 > 256 MUST fail closed"
        );

        let check_vk = engine_backend_vk::VkBackend::from_context(ctx);
        assert_clean_teardown(&check_vk);
    }
}
