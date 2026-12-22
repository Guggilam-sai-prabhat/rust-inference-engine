//! Runtime Milestone 4 conformance tests: native quantized CPU execution.
//!
//! Covers:
//! - Every registered RIF 1.1 block encoding (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`,
//!   `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`).
//! - End-to-end quantized models compared against independently decoded FP32
//!   reference RIF models (using `engine_format::reference::decode_block`).
//! - Mixed dense (`F32`/`F16`/`BF16`) and quantized tensors within one model
//!   across both Llama (`LlamaV1`/`LlamaV2`) and Dhir (`DhirV1` with per-head
//!   Q/K RMSNorm before RoPE).
//! - Tied quantized `token_embedding.weight` + `output.weight` ownership sharing
//!   and untied heterogeneous quantized embeddings/output heads.
//! - Real GGUF-converted mixed-quant fixture (`llama-mixed.gguf`) vs independently
//!   decoded FP32 reference.
//! - Cached vs uncached quantized logits, prefill + incremental decode, streaming
//!   generation, sequence isolation, and transactional KV rollback.
//! - Explicit preflight rejection of unsupported encoding/operation combinations
//!   (quantized RMSNorm, dense-only backend, embedding-only backend rejecting
//!   tied output projection, encoding-subset backend).

use engine_backend::{
    Backend, BackendError, BlockEncoding, ExecutionCapabilities, KvCache, KvCacheConfig,
    KvCacheSpec, Result as BackendResult, SequenceId, WeightEncoding,
};
use engine_backend_cpu::{CpuKvCache, CpuReferenceBackend, CpuReferenceConfig};
use engine_format::checkpoint;
use engine_format::reference::decode_block;
use engine_format::runtime::{AdmissionError, AdmittedModel, Profile};
use engine_format::{
    write, BlockFieldType, DType, Limits, ModelMetadata, Provenance, RifReader, SectionInput,
    TensorEncoding, TensorInput, TensorSource, TOKENIZER,
};
use engine_models::{
    generate, generate_streaming, DecoderModel, DecoderPreflight, GenerationConfig,
    GenerationExecutionMode, ModelError, PromptInput,
};
use engine_sampler::{SamplingConfig, StopConfig};
use engine_tokenizer::Tokenizer;
use serde_json::{json, Map};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::path::Path;

fn det_packed_blocks(encoding: BlockEncoding, num_blocks: usize, seed: u64) -> Vec<u8> {
    let spec = encoding.spec();
    let mut out = vec![0u8; num_blocks * spec.bytes];
    let mut state = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(u64::from(encoding.id()).wrapping_mul(1442695040888963407))
        .wrapping_add(1);
    let mut next_u64 = || {
        state ^= state >> 33;
        state = state.wrapping_mul(0xff51afd7ed558ccd);
        state ^= state >> 33;
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        state
    };
    // Small finite scales to keep multi-layer activations well-conditioned.
    const SCALES: &[u16] = &[
        0x2000, // 0.0078125
        0xa000, // -0.0078125
        0x1c00, // 0.00390625
        0x9c00, // -0.00390625
        0x2400, // 0.015625
        0xa400, // -0.015625
        0x1800, // 0.001953125
        0x0010, // positive subnormal
        0x8010, // negative subnormal
        0x0000, // +0.0
    ];
    for blk in 0..num_blocks {
        let slice = &mut out[blk * spec.bytes..(blk + 1) * spec.bytes];
        for b in slice.iter_mut() {
            *b = (next_u64() & 0xff) as u8;
        }
        for field in spec.fields {
            if field.field_type == BlockFieldType::F16 {
                let bits = SCALES[(next_u64() as usize) % SCALES.len()];
                slice[field.offset..field.offset + 2].copy_from_slice(&bits.to_le_bytes());
            }
        }
    }
    out
}

fn det_dense_bytes(dtype: DType, count: usize, seed: u64, norm_gain: bool) -> Vec<u8> {
    let mut state = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let mut next_f32 = || {
        state ^= state >> 33;
        state = state.wrapping_mul(0xff51afd7ed558ccd);
        state ^= state >> 33;
        state = state.wrapping_add(1);
        let unit = ((state >> 40) as f32) / ((1u64 << 24) as f32);
        if norm_gain {
            0.75 + unit * 0.5
        } else {
            (unit - 0.5) * 0.25
        }
    };
    match dtype {
        DType::F32 => {
            let mut out = Vec::with_capacity(count * 4);
            for _ in 0..count {
                out.extend_from_slice(&next_f32().to_le_bytes());
            }
            out
        }
        DType::BF16 => {
            let mut out = Vec::with_capacity(count * 2);
            for _ in 0..count {
                let bits = (next_f32().to_bits() >> 16) as u16;
                out.extend_from_slice(&bits.to_le_bytes());
            }
            out
        }
        DType::F16 => {
            let mut out = Vec::with_capacity(count * 2);
            for _ in 0..count {
                let v = next_f32();
                let bits = v.to_bits();
                let sign = ((bits >> 16) & 0x8000) as u16;
                let exp = ((bits >> 23) & 0xff) as i32 - 127;
                let frac = bits & 0x007f_ffff;
                let f16 = if exp < -14 {
                    sign
                } else {
                    sign | (((exp + 15) as u16) << 10) | ((frac >> 13) as u16)
                };
                out.extend_from_slice(&f16.to_le_bytes());
            }
            out
        }
        other => panic!("unsupported test dense dtype {other}"),
    }
}

/// Independently decode an entire RIF 1.1 artifact's packed block tensors into
/// a new dense FP32 RIF 1.1 artifact (preserving dense tensors, aliases,
/// configuration, and optional sections verbatim) using `engine_format::reference::decode_block`.
fn dequantize_rif_to_f32_reference(rif_bytes: &[u8]) -> Vec<u8> {
    let mut reader = RifReader::from_bytes(rif_bytes, Limits::default()).unwrap();
    let metadata = reader.index().metadata().clone();

    // Copy optional sections verbatim.
    let mut extra_sections: Vec<(u32, Vec<u8>)> = Vec::new();
    let optional_ids: Vec<u32> = reader
        .index()
        .sections()
        .iter()
        .filter(|s| !s.required)
        .map(|s| s.id)
        .collect();
    for id in optional_ids {
        let mut buf = Vec::new();
        reader.copy_section(id, &mut buf).unwrap();
        extra_sections.push((id, buf));
    }

    struct RawTensorRecord {
        id: u32,
        name: String,
        shape: Vec<u64>,
        dtype: DType,
        shared_with: Option<u32>,
        bytes: Vec<u8>,
    }

    let tensor_infos: Vec<_> = reader.index().tensors().to_vec();
    let mut records = Vec::with_capacity(tensor_infos.len());
    for info in tensor_infos {
        let encoding = info.storage_encoding().unwrap();
        if let Some(target) = info.shared_with {
            let dtype = match encoding {
                TensorEncoding::Raw => info.dtype,
                TensorEncoding::Block(_) => DType::F32,
            };
            records.push(RawTensorRecord {
                id: info.id,
                name: info.name,
                shape: info.shape,
                dtype,
                shared_with: Some(target),
                bytes: Vec::new(),
            });
            continue;
        }
        let mut packed = Vec::new();
        reader.copy_tensor(info.id, &mut packed).unwrap();
        match encoding {
            TensorEncoding::Raw => {
                records.push(RawTensorRecord {
                    id: info.id,
                    name: info.name,
                    shape: info.shape,
                    dtype: info.dtype,
                    shared_with: None,
                    bytes: packed,
                });
            }
            TensorEncoding::Block(block_enc) => {
                let spec = block_enc.spec();
                let mut decoded_block = vec![0.0f32; spec.elements];
                let num_blocks = packed.len() / spec.bytes;
                let mut f32_bytes = Vec::with_capacity(num_blocks * spec.elements * 4);
                for block in packed.chunks_exact(spec.bytes) {
                    decode_block(block_enc, block, &mut decoded_block).unwrap();
                    for &v in &decoded_block {
                        f32_bytes.extend_from_slice(&v.to_le_bytes());
                    }
                }
                records.push(RawTensorRecord {
                    id: info.id,
                    name: info.name,
                    shape: info.shape,
                    dtype: DType::F32,
                    shared_with: None,
                    bytes: f32_bytes,
                });
            }
        }
    }

    let mut slices: Vec<&[u8]> = records.iter().map(|r| r.bytes.as_slice()).collect();
    let mut inputs: Vec<TensorInput<'_>> = records
        .iter()
        .zip(slices.iter_mut())
        .map(|(r, slice)| TensorInput {
            id: r.id,
            name: &r.name,
            dtype: r.dtype,
            encoding: TensorEncoding::Raw,
            shape: &r.shape,
            source: match r.shared_with {
                Some(target) => TensorSource::Shared(target),
                None => TensorSource::Data(slice),
            },
        })
        .collect();
    let mut sec_slices: Vec<&[u8]> = extra_sections.iter().map(|(_, b)| b.as_slice()).collect();
    let mut sections: Vec<SectionInput<'_>> = extra_sections
        .iter()
        .zip(sec_slices.iter_mut())
        .map(|((id, bytes), slice)| SectionInput {
            id: *id,
            len: bytes.len() as u64,
            source: slice,
        })
        .collect();

    let mut out = Vec::new();
    write(
        &mut out,
        &metadata,
        &mut inputs,
        &mut sections,
        Limits::default(),
    )
    .unwrap();
    out
}

#[derive(Clone, Copy)]
enum RoleStorage {
    Dense(DType),
    Block(BlockEncoding),
}

struct QuantFixtureSpec<'a> {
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
    role_storage: BTreeMap<String, RoleStorage>,
    default_linear: RoleStorage,
    default_embedding: RoleStorage,
    default_output: RoleStorage,
    extra_sections: Vec<(u32, Vec<u8>)>,
}

fn build_quantized_rif(spec: &QuantFixtureSpec<'_>) -> Vec<u8> {
    let q_width = spec.q_heads * spec.head_dim;
    let kv_width = spec.kv_heads * spec.head_dim;

    let mut role_defs: Vec<(String, Vec<u64>, RoleStorage, bool, bool)> = vec![
        (
            "token_embedding.weight".into(),
            vec![spec.vocab as u64, spec.hidden as u64],
            spec.role_storage
                .get("token_embedding.weight")
                .copied()
                .unwrap_or(spec.default_embedding),
            false,
            false,
        ),
        (
            "output.weight".into(),
            vec![spec.vocab as u64, spec.hidden as u64],
            spec.role_storage
                .get("output.weight")
                .copied()
                .unwrap_or(if spec.tied {
                    spec.default_embedding
                } else {
                    spec.default_output
                }),
            spec.tied,
            false,
        ),
        (
            "output_norm.weight".into(),
            vec![spec.hidden as u64],
            spec.role_storage
                .get("output_norm.weight")
                .copied()
                .unwrap_or(RoleStorage::Dense(DType::F32)),
            false,
            true,
        ),
    ];

    for layer in 0..spec.layers {
        let mut push_role = |name: String, shape: Vec<u64>, default: RoleStorage, is_norm: bool| {
            let storage = spec.role_storage.get(&name).copied().unwrap_or(default);
            role_defs.push((name, shape, storage, false, is_norm));
        };
        push_role(
            format!("layers.{layer}.attention_norm.weight"),
            vec![spec.hidden as u64],
            RoleStorage::Dense(DType::F32),
            true,
        );
        push_role(
            format!("layers.{layer}.ffn_norm.weight"),
            vec![spec.hidden as u64],
            RoleStorage::Dense(DType::F16),
            true,
        );
        push_role(
            format!("layers.{layer}.attention.query.weight"),
            vec![q_width as u64, spec.hidden as u64],
            spec.default_linear,
            false,
        );
        push_role(
            format!("layers.{layer}.attention.key.weight"),
            vec![kv_width as u64, spec.hidden as u64],
            spec.default_linear,
            false,
        );
        push_role(
            format!("layers.{layer}.attention.value.weight"),
            vec![kv_width as u64, spec.hidden as u64],
            spec.default_linear,
            false,
        );
        push_role(
            format!("layers.{layer}.attention.output.weight"),
            vec![spec.hidden as u64, q_width as u64],
            spec.default_linear,
            false,
        );
        push_role(
            format!("layers.{layer}.ffn.gate.weight"),
            vec![spec.intermediate as u64, spec.hidden as u64],
            spec.default_linear,
            false,
        );
        push_role(
            format!("layers.{layer}.ffn.up.weight"),
            vec![spec.intermediate as u64, spec.hidden as u64],
            spec.default_linear,
            false,
        );
        push_role(
            format!("layers.{layer}.ffn.down.weight"),
            vec![spec.hidden as u64, spec.intermediate as u64],
            spec.default_linear,
            false,
        );
        if spec.dhir {
            push_role(
                format!("layers.{layer}.attention.query_norm.weight"),
                vec![spec.head_dim as u64],
                RoleStorage::Dense(DType::F32),
                true,
            );
            push_role(
                format!("layers.{layer}.attention.key_norm.weight"),
                vec![spec.head_dim as u64],
                RoleStorage::Dense(DType::BF16),
                true,
            );
        }
    }
    role_defs.sort_by(|a, b| a.0.cmp(&b.0));

    let emb_id = role_defs
        .iter()
        .position(|(name, _, _, _, _)| name == "token_embedding.weight")
        .unwrap() as u32
        + 1;

    let mut payloads: Vec<Vec<u8>> = Vec::with_capacity(role_defs.len());
    for (idx, (_, shape, storage, is_alias, is_norm)) in role_defs.iter().enumerate() {
        if *is_alias {
            payloads.push(Vec::new());
            continue;
        }
        let shape_usize: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
        let bytes = match *storage {
            RoleStorage::Dense(dtype) => {
                let numel: usize = shape_usize.iter().product();
                det_dense_bytes(dtype, numel, 1000 + idx as u64, *is_norm)
            }
            RoleStorage::Block(block) => {
                let payload_bytes = block.checked_payload_bytes(&shape_usize).unwrap();
                let num_blocks = payload_bytes / block.block_bytes();
                det_packed_blocks(block, num_blocks, 2000 + idx as u64)
            }
        };
        payloads.push(bytes);
    }

    let mut payload_slices: Vec<&[u8]> = payloads.iter().map(Vec::as_slice).collect();
    let mut inputs: Vec<TensorInput<'_>> = role_defs
        .iter()
        .enumerate()
        .zip(payload_slices.iter_mut())
        .map(|((idx, (name, shape, storage, is_alias, _)), slice)| {
            let (dtype, encoding) = match *storage {
                RoleStorage::Dense(d) => (d, TensorEncoding::Raw),
                RoleStorage::Block(b) => (DType::F32, TensorEncoding::Block(b)),
            };
            TensorInput {
                id: idx as u32 + 1,
                name,
                dtype,
                encoding,
                shape,
                source: if *is_alias {
                    TensorSource::Shared(emb_id)
                } else {
                    TensorSource::Data(slice)
                },
            }
        })
        .collect();

    let mut cfg = Map::new();
    cfg.insert("vocab_size".into(), json!(spec.vocab));
    cfg.insert("hidden_size".into(), json!(spec.hidden));
    cfg.insert("intermediate_size".into(), json!(spec.intermediate));
    cfg.insert("layer_count".into(), json!(spec.layers));
    cfg.insert("max_position_embeddings".into(), json!(spec.max_pos));
    cfg.insert(
        "attention".into(),
        json!({
            "causal": true,
            "query_heads": spec.q_heads,
            "kv_heads": spec.kv_heads,
            "head_dim": spec.head_dim,
            "bias": false,
            "dropout": 0.0,
            "qk_norm": if spec.dhir { "per_head_rms_before_rope" } else { "none" }
        }),
    );
    cfg.insert(
        "rope".into(),
        json!({
            "theta": if spec.dhir { 1_000_000.0 } else { 10_000.0 },
            "layout": "split_half",
            "type": "default",
            "parameters": null
        }),
    );
    cfg.insert(
        "normalization".into(),
        json!({
            "kind": "rms",
            "epsilon": 1e-5,
            "placement": "pre_sublayer"
        }),
    );
    cfg.insert(
        "mlp".into(),
        json!({
            "kind": "gated",
            "activation": "silu",
            "bias": false
        }),
    );
    cfg.insert("tied_embeddings".into(), json!(spec.tied));

    let metadata = ModelMetadata {
        architecture: spec.architecture.into(),
        configuration_version: spec.config_version,
        configuration: cfg,
        provenance: Provenance::default(),
    };
    let mut sec_slices: Vec<&[u8]> = spec
        .extra_sections
        .iter()
        .map(|(_, bytes)| bytes.as_slice())
        .collect();
    let mut sections: Vec<SectionInput<'_>> = spec
        .extra_sections
        .iter()
        .zip(sec_slices.iter_mut())
        .map(|((id, bytes), slice)| SectionInput {
            id: *id,
            len: bytes.len() as u64,
            source: slice,
        })
        .collect();
    let mut out = Vec::new();
    write(
        &mut out,
        &metadata,
        &mut inputs,
        &mut sections,
        Limits::default(),
    )
    .unwrap();
    out
}

fn build_hfas_tokenizer_section(vocab_size: usize) -> Vec<u8> {
    assert!(vocab_size >= 16);
    let mut vocab = Map::new();
    vocab.insert("<bos>".into(), json!(0));
    vocab.insert("<eos>".into(), json!(1));
    for id in 2..vocab_size {
        let ch = char::from(b'a' + ((id - 2) % 26) as u8);
        let tok = if id < 28 {
            ch.to_string()
        } else {
            format!("{ch}{}", id - 28)
        };
        vocab.insert(tok, json!(id));
    }
    let tok_json = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [
            {"id": 0, "content": "<bos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 1, "content": "<eos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ],
        "normalizer": null,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                {"SpecialToken": {"id": "<bos>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}}
            ],
            "pair": [
                {"SpecialToken": {"id": "<bos>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
                {"Sequence": {"id": "B", "type_id": 1}}
            ],
            "special_tokens": {
                "<bos>": {"id": "<bos>", "ids": [0], "tokens": ["<bos>"]}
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
            "vocab": vocab,
            "merges": []
        }
    });
    let tok_cfg = json!({
        "bos_token": "<bos>",
        "eos_token": "<eos>"
    });
    let files: [(&str, Vec<u8>); 2] = [
        ("tokenizer.json", serde_json::to_vec(&tok_json).unwrap()),
        (
            "tokenizer_config.json",
            serde_json::to_vec(&tok_cfg).unwrap(),
        ),
    ];
    let mut section = Vec::new();
    section.extend_from_slice(b"HFAS");
    section.extend_from_slice(&1u16.to_le_bytes());
    section.extend_from_slice(&(files.len() as u16).to_le_bytes());
    for (name, bytes) in &files {
        section.extend_from_slice(&(name.len() as u16).to_le_bytes());
        section.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        section.extend_from_slice(name.as_bytes());
        section.extend_from_slice(bytes);
    }
    section
}

fn assert_bits_equal(actual: &[f32], expected: &[f32], context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            e.to_bits(),
            "{context}: mismatch at index {i}: actual {a} ({:#010x}) vs expected {e} ({:#010x})",
            a.to_bits(),
            e.to_bits()
        );
    }
}

#[test]
fn every_registered_block_encoding_executes_and_matches_decoded_fp32_reference() {
    // Test all 10 encodings (legacy 32-element and K 256-element) in end-to-end
    // decoder models (tied quantized embedding + output head, quantized projections,
    // dense RMSNorms), checking both uncached forward and cached prefill + decode.
    for encoding in BlockEncoding::ALL {
        let block_elems = encoding.block_elements();
        let spec = QuantFixtureSpec {
            architecture: "org.rif.llama",
            config_version: 2,
            dhir: false,
            vocab: 16,
            hidden: block_elems,
            intermediate: block_elems,
            layers: 1,
            q_heads: 4,
            kv_heads: 2,
            head_dim: block_elems / 4,
            max_pos: 32,
            tied: true,
            role_storage: BTreeMap::new(),
            default_linear: RoleStorage::Block(encoding),
            default_embedding: RoleStorage::Block(encoding),
            default_output: RoleStorage::Block(encoding),
            extra_sections: Vec::new(),
        };
        let q_rif = build_quantized_rif(&spec);
        let ref_rif = dequantize_rif_to_f32_reference(&q_rif);

        let q_model = DecoderModel::load_from_bytes(&q_rif, CpuReferenceBackend::new()).unwrap();
        let ref_model =
            DecoderModel::load_from_bytes(&ref_rif, CpuReferenceBackend::new()).unwrap();

        // Tied quantized ownership must be preserved with zero FP32 expansion.
        assert!(q_model.token_embedding().ptr_eq(q_model.output_weight()));
        assert_eq!(
            q_model.token_embedding().encoding(),
            WeightEncoding::Block(encoding)
        );
        assert!(q_model.quantized_weight_bytes() > 0);
        assert!(
            q_model.unique_weight_bytes() < ref_model.unique_weight_bytes(),
            "{encoding}: quantized unique bytes ({}) should be smaller than F32 ({})",
            q_model.unique_weight_bytes(),
            ref_model.unique_weight_bytes()
        );

        // Uncached single-token (matvec) and multi-token (matmul) parity.
        let tokens = [3u32, 7, 1, 12];
        let q_logits_1 = q_model.forward_logits(&tokens[..1]).unwrap();
        let ref_logits_1 = ref_model.forward_logits(&tokens[..1]).unwrap();
        assert_bits_equal(
            &q_logits_1,
            &ref_logits_1,
            &format!("{encoding} uncached seq=1"),
        );

        let q_logits_4 = q_model.forward_logits(&tokens).unwrap();
        let ref_logits_4 = ref_model.forward_logits(&tokens).unwrap();
        assert_bits_equal(
            &q_logits_4,
            &ref_logits_4,
            &format!("{encoding} uncached seq=4"),
        );

        // Cached prefill + incremental decode parity vs both uncached quantized and FP32 reference.
        let mut cache = q_model
            .create_kv_cache(None, KvCacheConfig::default().with_initial_capacity(8))
            .unwrap();
        let prefill_logits = q_model.prefill(&tokens[..3], &mut cache).unwrap();
        let ref_prefill = ref_model.forward_last_logits(&tokens[..3]).unwrap();
        assert_bits_equal(
            &prefill_logits,
            &ref_prefill,
            &format!("{encoding} cached prefill"),
        );

        let dec_logits = q_model.decode_token(tokens[3], &mut cache).unwrap();
        let uncached_last = q_model.forward_last_logits(&tokens).unwrap();
        let ref_last = ref_model.forward_last_logits(&tokens).unwrap();
        assert_bits_equal(
            &dec_logits,
            &uncached_last,
            &format!("{encoding} cached vs uncached decode"),
        );
        assert_bits_equal(
            &dec_logits,
            &ref_last,
            &format!("{encoding} cached vs decoded FP32 reference"),
        );
    }
}

#[test]
fn mixed_dense_and_all_ten_block_encodings_llama_and_dhir_match_reference() {
    // 2-layer model using ALL 10 block encodings + F32/F16/BF16 dense weights
    // simultaneously, tested on both LlamaV2 (untied heterogeneous embeddings/output)
    // and DhirV1 (tied quantized embeddings/output + per-head Q/K RMSNorm before RoPE).
    let mut role_storage = BTreeMap::new();
    role_storage.insert(
        "token_embedding.weight".into(),
        RoleStorage::Block(BlockEncoding::Q8_0),
    );
    role_storage.insert(
        "output.weight".into(),
        RoleStorage::Block(BlockEncoding::Q6_K),
    );
    // Layer 0: Q4_0, Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, dense BF16
    role_storage.insert(
        "layers.0.attention.query.weight".into(),
        RoleStorage::Block(BlockEncoding::Q4_0),
    );
    role_storage.insert(
        "layers.0.attention.key.weight".into(),
        RoleStorage::Block(BlockEncoding::Q4_1),
    );
    role_storage.insert(
        "layers.0.attention.value.weight".into(),
        RoleStorage::Block(BlockEncoding::Q5_0),
    );
    role_storage.insert(
        "layers.0.attention.output.weight".into(),
        RoleStorage::Block(BlockEncoding::Q5_1),
    );
    role_storage.insert(
        "layers.0.ffn.gate.weight".into(),
        RoleStorage::Block(BlockEncoding::Q2_K),
    );
    role_storage.insert(
        "layers.0.ffn.up.weight".into(),
        RoleStorage::Block(BlockEncoding::Q3_K),
    );
    role_storage.insert(
        "layers.0.ffn.down.weight".into(),
        RoleStorage::Dense(DType::BF16),
    );
    // Layer 1: Q4_K, Q5_K, Q6_K, Q8_0, dense F16, dense F32, Q4_K
    role_storage.insert(
        "layers.1.attention.query.weight".into(),
        RoleStorage::Block(BlockEncoding::Q4_K),
    );
    role_storage.insert(
        "layers.1.attention.key.weight".into(),
        RoleStorage::Block(BlockEncoding::Q5_K),
    );
    role_storage.insert(
        "layers.1.attention.value.weight".into(),
        RoleStorage::Block(BlockEncoding::Q6_K),
    );
    role_storage.insert(
        "layers.1.attention.output.weight".into(),
        RoleStorage::Block(BlockEncoding::Q8_0),
    );
    role_storage.insert(
        "layers.1.ffn.gate.weight".into(),
        RoleStorage::Dense(DType::F16),
    );
    role_storage.insert(
        "layers.1.ffn.up.weight".into(),
        RoleStorage::Dense(DType::F32),
    );
    role_storage.insert(
        "layers.1.ffn.down.weight".into(),
        RoleStorage::Block(BlockEncoding::Q4_K),
    );

    // 1. Untied mixed LlamaV2 (embedding=Q8_0, output=Q6_K).
    let llama_spec = QuantFixtureSpec {
        architecture: "org.rif.llama",
        config_version: 2,
        dhir: false,
        vocab: 24,
        hidden: 256,
        intermediate: 256,
        layers: 2,
        q_heads: 4,
        kv_heads: 2,
        head_dim: 64,
        max_pos: 32,
        tied: false,
        role_storage: role_storage.clone(),
        default_linear: RoleStorage::Block(BlockEncoding::Q4_K),
        default_embedding: RoleStorage::Block(BlockEncoding::Q8_0),
        default_output: RoleStorage::Block(BlockEncoding::Q6_K),
        extra_sections: Vec::new(),
    };
    let llama_q_rif = build_quantized_rif(&llama_spec);
    let llama_ref_rif = dequantize_rif_to_f32_reference(&llama_q_rif);
    let llama_q = DecoderModel::load_from_bytes(&llama_q_rif, CpuReferenceBackend::new()).unwrap();
    let llama_ref =
        DecoderModel::load_from_bytes(&llama_ref_rif, CpuReferenceBackend::new()).unwrap();
    assert_eq!(llama_q.profile(), Profile::LlamaV2);
    assert!(!llama_q.token_embedding().ptr_eq(llama_q.output_weight()));
    assert_eq!(
        llama_q.token_embedding().encoding(),
        WeightEncoding::Block(BlockEncoding::Q8_0)
    );
    assert_eq!(
        llama_q.output_weight().encoding(),
        WeightEncoding::Block(BlockEncoding::Q6_K)
    );
    assert!(llama_q.dense_weight_bytes() > 0);
    assert!(llama_q.quantized_weight_bytes() > 0);

    let tokens = [2u32, 19, 5, 11, 0];
    let mut cache = llama_q
        .create_kv_cache(None, KvCacheConfig::default().with_initial_capacity(8))
        .unwrap();
    let pre = llama_q.prefill(&tokens[..3], &mut cache).unwrap();
    assert_bits_equal(
        &pre,
        &llama_ref.forward_last_logits(&tokens[..3]).unwrap(),
        "mixed LlamaV2 prefill",
    );
    for step in 3..tokens.len() {
        let dec = llama_q.decode_token(tokens[step], &mut cache).unwrap();
        let ref_step = llama_ref.forward_last_logits(&tokens[..=step]).unwrap();
        assert_bits_equal(
            &dec,
            &ref_step,
            &format!("mixed LlamaV2 decode step {step}"),
        );
    }

    // 2. Tied mixed DhirV1 (per-head Q/K RMSNorm before split-half RoPE, tied Q4_K emb/output).
    role_storage.insert(
        "token_embedding.weight".into(),
        RoleStorage::Block(BlockEncoding::Q4_K),
    );
    role_storage.insert(
        "output.weight".into(),
        RoleStorage::Block(BlockEncoding::Q4_K),
    );
    let dhir_spec = QuantFixtureSpec {
        architecture: "org.rif.dhir",
        config_version: 1,
        dhir: true,
        vocab: 24,
        hidden: 256,
        intermediate: 256,
        layers: 2,
        q_heads: 4,
        kv_heads: 2,
        head_dim: 64,
        max_pos: 32,
        tied: true,
        role_storage,
        default_linear: RoleStorage::Block(BlockEncoding::Q4_K),
        default_embedding: RoleStorage::Block(BlockEncoding::Q4_K),
        default_output: RoleStorage::Block(BlockEncoding::Q4_K),
        extra_sections: Vec::new(),
    };
    let dhir_q_rif = build_quantized_rif(&dhir_spec);
    let dhir_ref_rif = dequantize_rif_to_f32_reference(&dhir_q_rif);
    let dhir_q = DecoderModel::load_from_bytes(&dhir_q_rif, CpuReferenceBackend::new()).unwrap();
    let dhir_ref =
        DecoderModel::load_from_bytes(&dhir_ref_rif, CpuReferenceBackend::new()).unwrap();
    assert_eq!(dhir_q.profile(), Profile::DhirV1);
    assert!(dhir_q.token_embedding().ptr_eq(dhir_q.output_weight()));
    assert_eq!(
        dhir_q.token_embedding().encoding(),
        WeightEncoding::Block(BlockEncoding::Q4_K)
    );

    let mut dhir_cache = dhir_q
        .create_kv_cache(None, KvCacheConfig::default().with_initial_capacity(8))
        .unwrap();
    let pre = dhir_q.prefill(&tokens[..2], &mut dhir_cache).unwrap();
    assert_bits_equal(
        &pre,
        &dhir_ref.forward_last_logits(&tokens[..2]).unwrap(),
        "mixed DhirV1 prefill",
    );
    for step in 2..tokens.len() {
        let dec = dhir_q.decode_token(tokens[step], &mut dhir_cache).unwrap();
        let uncached = dhir_q.forward_last_logits(&tokens[..=step]).unwrap();
        let ref_step = dhir_ref.forward_last_logits(&tokens[..=step]).unwrap();
        assert_bits_equal(
            &dec,
            &uncached,
            &format!("DhirV1 cached vs uncached {step}"),
        );
        assert_bits_equal(
            &dec,
            &ref_step,
            &format!("DhirV1 cached vs FP32 ref {step}"),
        );
    }
}

#[test]
fn real_gguf_mixed_fixture_matches_independently_decoded_fp32_reference() {
    let dir = tempfile::tempdir().unwrap();
    let mixed_gguf = Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/fixtures/gguf/llama-mixed.gguf"
    ));
    let mixed_rif_path = dir.path().join("llama-mixed.rif");
    checkpoint::convert(mixed_gguf, &mixed_rif_path, &checkpoint::Options::default()).unwrap();
    let q_bytes = std::fs::read(&mixed_rif_path).unwrap();
    let ref_bytes = dequantize_rif_to_f32_reference(&q_bytes);

    let q_model = DecoderModel::load_from_bytes(&q_bytes, CpuReferenceBackend::new()).unwrap();
    let ref_model = DecoderModel::load_from_bytes(&ref_bytes, CpuReferenceBackend::new()).unwrap();
    assert_eq!(q_model.profile(), Profile::LlamaV2);
    assert!(q_model.token_embedding().ptr_eq(q_model.output_weight()));
    assert!(q_model.quantized_weight_bytes() > 0);
    assert!(q_model.dense_weight_bytes() > 0);

    let tokens = [0u32, 1, 2, 1];
    let q_uncached = q_model.forward_logits(&tokens).unwrap();
    let ref_uncached = ref_model.forward_logits(&tokens).unwrap();
    assert_bits_equal(&q_uncached, &ref_uncached, "llama-mixed.gguf uncached");

    let mut cache = q_model
        .create_kv_cache(None, KvCacheConfig::default().with_initial_capacity(8))
        .unwrap();
    let pre = q_model.prefill(&tokens[..2], &mut cache).unwrap();
    assert_bits_equal(
        &pre,
        &ref_model.forward_last_logits(&tokens[..2]).unwrap(),
        "llama-mixed.gguf prefill",
    );
    for step in 2..tokens.len() {
        let dec = q_model.decode_token(tokens[step], &mut cache).unwrap();
        assert_bits_equal(
            &dec,
            &ref_model.forward_last_logits(&tokens[..=step]).unwrap(),
            &format!("llama-mixed.gguf decode step {step}"),
        );
    }
}

#[test]
fn quantized_generation_streaming_cached_and_uncached_match_fp32_reference() {
    let vocab = 32usize;
    let tok_section = build_hfas_tokenizer_section(vocab);
    let mut role_storage = BTreeMap::new();
    role_storage.insert(
        "layers.0.attention.query.weight".into(),
        RoleStorage::Block(BlockEncoding::Q5_0),
    );
    role_storage.insert(
        "layers.0.attention.key.weight".into(),
        RoleStorage::Block(BlockEncoding::Q5_1),
    );
    role_storage.insert(
        "layers.0.attention.value.weight".into(),
        RoleStorage::Block(BlockEncoding::Q8_0),
    );
    role_storage.insert(
        "layers.0.ffn.gate.weight".into(),
        RoleStorage::Block(BlockEncoding::Q4_K),
    );
    role_storage.insert(
        "layers.0.ffn.up.weight".into(),
        RoleStorage::Block(BlockEncoding::Q5_K),
    );
    role_storage.insert(
        "layers.0.ffn.down.weight".into(),
        RoleStorage::Block(BlockEncoding::Q6_K),
    );

    let spec = QuantFixtureSpec {
        architecture: "org.rif.llama",
        config_version: 1,
        dhir: false,
        vocab,
        hidden: 256,
        intermediate: 256,
        layers: 1,
        q_heads: 4,
        kv_heads: 2,
        head_dim: 64,
        max_pos: 32,
        tied: true,
        role_storage,
        default_linear: RoleStorage::Block(BlockEncoding::Q4_0),
        default_embedding: RoleStorage::Block(BlockEncoding::Q8_0),
        default_output: RoleStorage::Block(BlockEncoding::Q8_0),
        extra_sections: vec![(TOKENIZER, tok_section)],
    };
    let q_rif = build_quantized_rif(&spec);
    let ref_rif = dequantize_rif_to_f32_reference(&q_rif);

    let mut q_reader = RifReader::from_bytes(&q_rif, Limits::default()).unwrap();
    let tokenizer = Tokenizer::from_rif(&mut q_reader).unwrap();
    let q_model = DecoderModel::load_from_reader(q_reader, CpuReferenceBackend::new()).unwrap();
    let ref_model = DecoderModel::load_from_bytes(&ref_rif, CpuReferenceBackend::new()).unwrap();

    let prompt = PromptInput::Raw {
        prompt: "abcd".into(),
        force_bos: None,
    };

    for sampling in [
        SamplingConfig::greedy(),
        SamplingConfig {
            temperature: 0.8,
            top_k: Some(8),
            top_p: 0.9,
            repetition_penalty: 1.15,
            seed: 12345,
        },
    ] {
        let cached_cfg = GenerationConfig {
            sampling: sampling.clone(),
            stop: StopConfig {
                max_new_tokens: 10,
                eos_token_ids: vec![1],
                stop_sequences: vec![],
                max_context_len: None,
            },
            skip_special_tokens: true,
            execution_mode: GenerationExecutionMode::Cached,
            kv_cache: None,
        };
        let mut uncached_cfg = cached_cfg.clone();
        uncached_cfg.execution_mode = GenerationExecutionMode::UncachedReference;

        let mut streamed = String::new();
        let res_q_cached = generate_streaming(&q_model, &tokenizer, &prompt, &cached_cfg, |c| {
            streamed.push_str(c);
            Ok(())
        })
        .unwrap();
        let res_q_uncached = generate(&q_model, &tokenizer, &prompt, &uncached_cfg).unwrap();
        let res_ref_cached = generate(&ref_model, &tokenizer, &prompt, &cached_cfg).unwrap();

        assert_eq!(streamed, res_q_cached.generated_text);
        assert_eq!(res_q_cached.prompt_tokens, res_q_uncached.prompt_tokens);
        assert_eq!(
            res_q_cached.generated_tokens,
            res_q_uncached.generated_tokens
        );
        assert_eq!(res_q_cached.generated_text, res_q_uncached.generated_text);
        assert_eq!(res_q_cached.stop_reason, res_q_uncached.stop_reason);
        assert_eq!(
            res_q_cached.generated_tokens,
            res_ref_cached.generated_tokens
        );
        assert_eq!(res_q_cached.generated_text, res_ref_cached.generated_text);
        assert!(res_q_cached.kv_cache_stats.is_some());
    }
}

#[test]
fn preflight_rejects_unsupported_quantized_role_and_capability_combinations() {
    // 1. Quantized RMSNorm weight must be rejected before loading.
    let mut bad_norm_roles = BTreeMap::new();
    bad_norm_roles.insert(
        "output_norm.weight".into(),
        RoleStorage::Block(BlockEncoding::Q8_0),
    );
    let bad_norm_rif = build_quantized_rif(&QuantFixtureSpec {
        architecture: "org.rif.llama",
        config_version: 2,
        dhir: false,
        vocab: 8,
        hidden: 32,
        intermediate: 32,
        layers: 1,
        q_heads: 2,
        kv_heads: 1,
        head_dim: 16,
        max_pos: 16,
        tied: true,
        role_storage: bad_norm_roles,
        default_linear: RoleStorage::Block(BlockEncoding::Q4_0),
        default_embedding: RoleStorage::Block(BlockEncoding::Q4_0),
        default_output: RoleStorage::Block(BlockEncoding::Q4_0),
        extra_sections: Vec::new(),
    });
    let err = DecoderModel::load_from_bytes(&bad_norm_rif, CpuReferenceBackend::new())
        .err()
        .expect("quantized output_norm must be rejected");
    assert!(
        matches!(
            err,
            ModelError::Admission(AdmissionError::Tensor { ref role, .. })
                if role == "output_norm.weight"
        ),
        "unexpected error: {err}"
    );
    assert!(err.to_string().contains("rms_norm"));

    // 2. Quantized per-head Q/K norm on DhirV1 must also be rejected before loading.
    let mut bad_qknorm_roles = BTreeMap::new();
    bad_qknorm_roles.insert(
        "layers.0.attention.query_norm.weight".into(),
        RoleStorage::Block(BlockEncoding::Q4_0),
    );
    let bad_qknorm_rif = build_quantized_rif(&QuantFixtureSpec {
        architecture: "org.rif.dhir",
        config_version: 1,
        dhir: true,
        vocab: 8,
        hidden: 64,
        intermediate: 64,
        layers: 1,
        q_heads: 2,
        kv_heads: 1,
        head_dim: 32,
        max_pos: 16,
        tied: true,
        role_storage: bad_qknorm_roles,
        default_linear: RoleStorage::Block(BlockEncoding::Q4_0),
        default_embedding: RoleStorage::Block(BlockEncoding::Q4_0),
        default_output: RoleStorage::Block(BlockEncoding::Q4_0),
        extra_sections: Vec::new(),
    });
    let err = DecoderModel::load_from_bytes(&bad_qknorm_rif, CpuReferenceBackend::new())
        .err()
        .expect("quantized query_norm must be rejected");
    assert!(
        matches!(
            err,
            ModelError::Admission(AdmissionError::Tensor { ref role, .. })
                if role == "layers.0.attention.query_norm.weight"
        ),
        "unexpected error: {err}"
    );

    // 3. Tied quantized embedding/output: a backend that supports Q8_0 embeddings
    //    but NOT Q8_0 linear projections must reject `output.weight` at preflight!
    let mut tied_roles = BTreeMap::new();
    tied_roles.insert(
        "token_embedding.weight".into(),
        RoleStorage::Block(BlockEncoding::Q8_0),
    );
    let tied_rif = build_quantized_rif(&QuantFixtureSpec {
        architecture: "org.rif.llama",
        config_version: 2,
        dhir: false,
        vocab: 8,
        hidden: 32,
        intermediate: 32,
        layers: 1,
        q_heads: 2,
        kv_heads: 1,
        head_dim: 16,
        max_pos: 16,
        tied: true,
        role_storage: tied_roles,
        default_linear: RoleStorage::Dense(DType::F16),
        default_embedding: RoleStorage::Block(BlockEncoding::Q8_0),
        default_output: RoleStorage::Block(BlockEncoding::Q8_0),
        extra_sections: Vec::new(),
    });
    let mut emb_only_caps = CpuReferenceBackend::new().capabilities();
    emb_only_caps.supported_embedding_block_encodings = &[BlockEncoding::Q8_0];
    emb_only_caps.supported_linear_block_encodings = &[];
    let reader = RifReader::from_bytes(&tied_rif, Limits::default()).unwrap();
    let err = AdmittedModel::admit(reader, &DecoderPreflight::new(emb_only_caps))
        .expect_err("tied Q8_0 output.weight must be rejected when linear Q8_0 is unsupported");
    assert!(
        matches!(
            err,
            AdmissionError::Tensor { ref role, .. } if role == "output.weight"
        ),
        "unexpected error: {err}"
    );
    assert!(err.to_string().contains("linear_projection"));

    // 4. Backend supporting only Q8_0 rejects a model containing Q4_K.
    let q4k_rif = build_quantized_rif(&QuantFixtureSpec {
        architecture: "org.rif.llama",
        config_version: 2,
        dhir: false,
        vocab: 8,
        hidden: 256,
        intermediate: 256,
        layers: 1,
        q_heads: 4,
        kv_heads: 2,
        head_dim: 64,
        max_pos: 16,
        tied: true,
        role_storage: BTreeMap::new(),
        default_linear: RoleStorage::Block(BlockEncoding::Q4_K),
        default_embedding: RoleStorage::Block(BlockEncoding::Q8_0),
        default_output: RoleStorage::Block(BlockEncoding::Q8_0),
        extra_sections: Vec::new(),
    });
    let mut q8_only_caps = CpuReferenceBackend::new().capabilities();
    q8_only_caps.supported_embedding_block_encodings = &[BlockEncoding::Q8_0];
    q8_only_caps.supported_linear_block_encodings = &[BlockEncoding::Q8_0];
    let reader = RifReader::from_bytes(&q4k_rif, Limits::default()).unwrap();
    let err = AdmittedModel::admit(reader, &DecoderPreflight::new(q8_only_caps))
        .expect_err("Q8_0-only backend must reject Q4_K tensor");
    assert!(
        matches!(
            err,
            AdmissionError::Tensor {
                encoding: "Q4_K",
                ..
            }
        ),
        "unexpected error: {err}"
    );
}

struct FailingQuantBackend {
    inner: CpuReferenceBackend,
    fail_on_layer: Cell<Option<usize>>,
}

impl Backend for FailingQuantBackend {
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
                "injected layer {layer} fault"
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
fn quantized_sequence_isolation_and_kv_rollback_preserve_exact_parity() {
    let q_rif = build_quantized_rif(&QuantFixtureSpec {
        architecture: "org.rif.llama",
        config_version: 2,
        dhir: false,
        vocab: 16,
        hidden: 64,
        intermediate: 64,
        layers: 3,
        q_heads: 4,
        kv_heads: 2,
        head_dim: 16,
        max_pos: 32,
        tied: true,
        role_storage: BTreeMap::new(),
        default_linear: RoleStorage::Block(BlockEncoding::Q5_0),
        default_embedding: RoleStorage::Block(BlockEncoding::Q8_0),
        default_output: RoleStorage::Block(BlockEncoding::Q8_0),
        extra_sections: Vec::new(),
    });
    let backend = FailingQuantBackend {
        inner: CpuReferenceBackend::with_config(CpuReferenceConfig::default()),
        fail_on_layer: Cell::new(None),
    };
    let model = DecoderModel::load_from_bytes(&q_rif, backend).unwrap();

    // Two independent sequence caches interleaved on one immutable quantized model.
    let mut seq_a = model
        .create_kv_cache(
            None,
            KvCacheConfig::for_sequence(SequenceId(1), 1 << 20).with_initial_capacity(8),
        )
        .unwrap();
    let mut seq_b = model
        .create_kv_cache(
            None,
            KvCacheConfig::for_sequence(SequenceId(2), 1 << 20).with_initial_capacity(8),
        )
        .unwrap();

    let _ = model.prefill(&[1, 4], &mut seq_a).unwrap();
    let _ = model.prefill(&[9, 2, 7], &mut seq_b).unwrap();

    // Inject mid-layer failure on seq_a; must roll back all 3 layers atomically.
    model.backend().fail_on_layer.set(Some(2));
    assert!(model.decode_token(6, &mut seq_a).is_err());
    assert_eq!(seq_a.seq_len(), 2);
    assert_eq!(seq_a.layer_lens(), vec![2, 2, 2]);
    assert_eq!(seq_b.seq_len(), 3);
    assert_eq!(seq_b.layer_lens(), vec![3, 3, 3]);

    // Clear fault and verify both sequences produce exact uncached parity.
    model.backend().fail_on_layer.set(None);
    let logits_a = model.decode_token(6, &mut seq_a).unwrap();
    let logits_b = model.decode_token(5, &mut seq_b).unwrap();
    assert_bits_equal(
        &logits_a,
        &model.forward_last_logits(&[1, 4, 6]).unwrap(),
        "seq_a after rollback",
    );
    assert_bits_equal(
        &logits_b,
        &model.forward_last_logits(&[9, 2, 7, 5]).unwrap(),
        "seq_b isolated from seq_a",
    );
}
