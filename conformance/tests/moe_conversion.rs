//! Runtime Milestone 5D.3 conformance tests: MoE Safetensors (`dhir_moe`) and
//! GGUF (`dhirmoe`) conversion, lossless stacked expert slicing, metadata and
//! geometry validation, deterministic publication, exact staged verification,
//! and explicit rejection of unsupported or malformed MoE checkpoints.
#![forbid(unsafe_code)]

use engine_format::checkpoint::{convert, verify, Options};
use engine_format::{BlockEncoding, BlockFieldType, DType, Limits, RifReader, TensorEncoding};
use safetensors::tensor::{Dtype as StDtype, TensorView};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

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

fn dense_bytes(dtype: DType, count: usize, tag: u64) -> Vec<u8> {
    let mut out = Vec::new();
    for i in 0..count {
        let v = (((i.wrapping_mul(19) + (tag as usize) * 37) % 127) as f32 - 63.0) * 0.01;
        match dtype {
            DType::F32 => out.extend_from_slice(&v.to_le_bytes()),
            DType::BF16 => out.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes()),
            DType::F16 => out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes()),
            other => panic!("unsupported test dtype {other}"),
        }
    }
    out
}

fn packed_bytes(enc: BlockEncoding, rows: usize, cols: usize, tag: u64) -> Vec<u8> {
    let spec = enc.spec();
    assert_eq!(cols % spec.elements, 0);
    let blocks_per_row = cols / spec.elements;
    let total_blocks = rows * blocks_per_row;
    let mut out = vec![0u8; total_blocks * spec.bytes];
    let scale_bits = f32_to_f16_bits(0.015625).to_le_bytes();
    for b in 0..total_blocks {
        let blk = &mut out[b * spec.bytes..(b + 1) * spec.bytes];
        let mut st = tag
            .wrapping_mul(6364136223846793005)
            .wrapping_add((b as u64).wrapping_mul(1442695040888963407))
            .wrapping_add(u64::from(enc.id()));
        for byte in blk.iter_mut() {
            st ^= st >> 12;
            st ^= st << 25;
            st ^= st >> 27;
            *byte = (st.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 56) as u8;
        }
        for field in spec.fields {
            if field.field_type == BlockFieldType::F16 {
                for i in 0..field.count {
                    let off = field.offset + i * 2;
                    blk[off..off + 2].copy_from_slice(&scale_bits);
                }
            }
        }
    }
    out
}

// ============================================================================
// Safetensors MoE fixture builder
// ============================================================================

struct StTensor {
    name: String,
    dtype: StDtype,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

fn write_st_shard(path: &Path, tensors: &[StTensor]) {
    let views: Vec<(&str, TensorView<'_>)> = tensors
        .iter()
        .map(|t| {
            (
                t.name.as_str(),
                TensorView::new(t.dtype, t.shape.clone(), &t.bytes).unwrap(),
            )
        })
        .collect();
    let bytes = safetensors::serialize(views, None).unwrap();
    fs::write(path, bytes).unwrap();
}

#[allow(clippy::too_many_arguments)]
fn build_dhir_moe_st_dir(
    dir: &Path,
    layers: usize,
    experts: usize,
    top_k: usize,
    hidden: usize,
    exp_inter: usize,
    vocab: usize,
    sharded: bool,
    config_patch: impl FnOnce(&mut Value),
    tensor_patch: impl FnOnce(&mut Vec<StTensor>),
) {
    let q_heads = 4usize;
    let kv_heads = 2usize;
    let head_dim = hidden / q_heads;
    let q_w = q_heads * head_dim;
    let kv_w = kv_heads * head_dim;

    let mut cfg = json!({
        "architectures": ["DhirMoeForCausalLM"],
        "model_type": "dhir_moe",
        "auto_map": {
            "AutoConfig": "configuration_dhir_moe.DhirMoeConfig",
            "AutoModel": "modeling_dhir_moe.DhirMoeModel",
            "AutoModelForCausalLM": "modeling_dhir_moe.DhirMoeForCausalLM"
        },
        "vocab_size": vocab,
        "hidden_size": hidden,
        "moe_intermediate_size": exp_inter,
        "num_hidden_layers": layers,
        "num_attention_heads": q_heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "num_experts": experts,
        "num_experts_per_tok": top_k,
        "norm_topk_prob": true,
        "hidden_act": "silu",
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-6,
        "use_cache": true,
        "tie_word_embeddings": false,
        "rope_theta": 10000000.0,
        "attention_bias": false,
        "attention_dropout": 0.0,
        "bos_token_id": 2,
        "eos_token_id": [1, 12],
        "pad_token_id": 0,
        "torch_dtype": "bfloat16"
    });
    config_patch(&mut cfg);
    fs::write(
        dir.join("config.json"),
        serde_json::to_vec_pretty(&cfg).unwrap(),
    )
    .unwrap();

    let mut tensors = vec![
        StTensor {
            name: "model.embed_tokens.weight".into(),
            dtype: StDtype::BF16,
            shape: vec![vocab, hidden],
            bytes: dense_bytes(DType::BF16, vocab * hidden, 1),
        },
        StTensor {
            name: "lm_head.weight".into(),
            dtype: StDtype::BF16,
            shape: vec![vocab, hidden],
            bytes: dense_bytes(DType::BF16, vocab * hidden, 2),
        },
        StTensor {
            name: "model.norm.weight".into(),
            dtype: StDtype::BF16,
            shape: vec![hidden],
            bytes: dense_bytes(DType::BF16, hidden, 3),
        },
    ];
    let mut tag = 10u64;
    for l in 0..layers {
        for (sub, shape) in [
            ("input_layernorm", vec![hidden]),
            ("self_attn.q_proj", vec![q_w, hidden]),
            ("self_attn.k_proj", vec![kv_w, hidden]),
            ("self_attn.v_proj", vec![kv_w, hidden]),
            ("self_attn.q_norm", vec![head_dim]),
            ("self_attn.k_norm", vec![head_dim]),
            ("self_attn.o_proj", vec![hidden, q_w]),
            ("post_attention_layernorm", vec![hidden]),
            ("mlp.gate", vec![experts, hidden]),
        ] {
            let count: usize = shape.iter().product();
            tensors.push(StTensor {
                name: format!("model.layers.{l}.{sub}.weight"),
                dtype: StDtype::BF16,
                shape,
                bytes: dense_bytes(DType::BF16, count, tag),
            });
            tag += 1;
        }
        for e in 0..experts {
            for (proj, shape) in [
                ("gate_proj", vec![exp_inter, hidden]),
                ("up_proj", vec![exp_inter, hidden]),
                ("down_proj", vec![hidden, exp_inter]),
            ] {
                let count: usize = shape.iter().product();
                tensors.push(StTensor {
                    name: format!("model.layers.{l}.mlp.experts.{e}.{proj}.weight"),
                    dtype: StDtype::BF16,
                    shape,
                    bytes: dense_bytes(DType::BF16, count, tag),
                });
                tag += 1;
            }
        }
    }
    tensor_patch(&mut tensors);

    if sharded && tensors.len() >= 2 {
        let mid = tensors.len() / 2;
        let s1 = "model-00001-of-00002.safetensors";
        let s2 = "model-00002-of-00002.safetensors";
        write_st_shard(&dir.join(s1), &tensors[..mid]);
        write_st_shard(&dir.join(s2), &tensors[mid..]);
        let mut weight_map = BTreeMap::new();
        for t in &tensors[..mid] {
            weight_map.insert(t.name.clone(), s1);
        }
        for t in &tensors[mid..] {
            weight_map.insert(t.name.clone(), s2);
        }
        let total_size: usize = tensors.iter().map(|t| t.bytes.len()).sum();
        let idx = json!({
            "metadata": { "total_size": total_size },
            "weight_map": weight_map,
        });
        fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::to_vec_pretty(&idx).unwrap(),
        )
        .unwrap();
    } else {
        write_st_shard(&dir.join("model.safetensors"), &tensors);
    }
}

// ============================================================================
// GGUF MoE fixture builder
// ============================================================================

fn gguf_str(value: &str) -> Vec<u8> {
    let mut out = (value.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(value.as_bytes());
    out
}

fn ggml_type_id(enc: TensorEncoding, dtype: DType) -> u32 {
    match (enc, dtype) {
        (TensorEncoding::Raw, DType::F32) => 0,
        (TensorEncoding::Raw, DType::F16) => 1,
        (TensorEncoding::Raw, DType::BF16) => 30,
        (TensorEncoding::Block(BlockEncoding::Q8_0), _) => 8,
        (TensorEncoding::Block(BlockEncoding::Q4_K), _) => 12,
        (TensorEncoding::Block(BlockEncoding::Q6_K), _) => 14,
        other => panic!("unsupported test ggml encoding {other:?}"),
    }
}

#[derive(Clone)]
struct GgufTensor {
    name: String,
    gguf_dims: Vec<u64>,
    ggml_type: u32,
    data: Vec<u8>,
}

struct GgufMoeFixture {
    metadata: Vec<(String, u32, Vec<u8>)>,
    tensors: Vec<GgufTensor>,
    alignment: usize,
}

impl GgufMoeFixture {
    fn new(
        layers: usize,
        experts: usize,
        top_k: usize,
        hidden: usize,
        exp_inter: usize,
        vocab: usize,
        mixed_packed: bool,
    ) -> Self {
        let q_heads = 4usize;
        let kv_heads = 2usize;
        let head_dim = hidden / q_heads;
        let q_w = q_heads * head_dim;
        let kv_w = kv_heads * head_dim;

        let metadata = vec![
            ("general.architecture".into(), 8, gguf_str("dhirmoe")),
            ("general.type".into(), 8, gguf_str("model")),
            (
                "general.quantization_version".into(),
                4,
                2u32.to_le_bytes().to_vec(),
            ),
            (
                "dhirmoe.block_count".into(),
                4,
                (layers as u32).to_le_bytes().to_vec(),
            ),
            (
                "dhirmoe.context_length".into(),
                4,
                128u32.to_le_bytes().to_vec(),
            ),
            (
                "dhirmoe.embedding_length".into(),
                4,
                (hidden as u32).to_le_bytes().to_vec(),
            ),
            (
                "dhirmoe.attention.head_count".into(),
                4,
                (q_heads as u32).to_le_bytes().to_vec(),
            ),
            (
                "dhirmoe.attention.head_count_kv".into(),
                4,
                (kv_heads as u32).to_le_bytes().to_vec(),
            ),
            (
                "dhirmoe.attention.key_length".into(),
                4,
                (head_dim as u32).to_le_bytes().to_vec(),
            ),
            (
                "dhirmoe.attention.value_length".into(),
                4,
                (head_dim as u32).to_le_bytes().to_vec(),
            ),
            (
                "dhirmoe.attention.layer_norm_rms_epsilon".into(),
                6,
                1e-6f32.to_le_bytes().to_vec(),
            ),
            (
                "dhirmoe.rope.freq_base".into(),
                6,
                10_000_000.0f32.to_le_bytes().to_vec(),
            ),
            (
                "dhirmoe.expert_count".into(),
                4,
                (experts as u32).to_le_bytes().to_vec(),
            ),
            (
                "dhirmoe.expert_used_count".into(),
                4,
                (top_k as u32).to_le_bytes().to_vec(),
            ),
            (
                "dhirmoe.expert_feed_forward_length".into(),
                4,
                (exp_inter as u32).to_le_bytes().to_vec(),
            ),
        ];

        let mat_data =
            |rows: usize, cols: usize, enc: TensorEncoding, dt: DType, tag: u64| match enc {
                TensorEncoding::Raw => dense_bytes(dt, rows * cols, tag),
                TensorEncoding::Block(be) => packed_bytes(be, rows, cols, tag),
            };

        let emb_enc = if mixed_packed {
            TensorEncoding::Block(BlockEncoding::Q4_K)
        } else {
            TensorEncoding::Raw
        };
        let out_enc = if mixed_packed {
            TensorEncoding::Block(BlockEncoding::Q6_K)
        } else {
            TensorEncoding::Raw
        };
        let attn_enc = if mixed_packed {
            TensorEncoding::Block(BlockEncoding::Q8_0)
        } else {
            TensorEncoding::Raw
        };
        let gate_up_enc = if mixed_packed {
            TensorEncoding::Block(BlockEncoding::Q4_K)
        } else {
            TensorEncoding::Raw
        };
        let down_enc = if mixed_packed {
            TensorEncoding::Block(BlockEncoding::Q6_K)
        } else {
            TensorEncoding::Raw
        };

        let mut tensors = vec![
            GgufTensor {
                name: "token_embd.weight".into(),
                gguf_dims: vec![hidden as u64, vocab as u64],
                ggml_type: ggml_type_id(emb_enc, DType::BF16),
                data: mat_data(vocab, hidden, emb_enc, DType::BF16, 1),
            },
            GgufTensor {
                name: "output.weight".into(),
                gguf_dims: vec![hidden as u64, vocab as u64],
                ggml_type: ggml_type_id(out_enc, DType::BF16),
                data: mat_data(vocab, hidden, out_enc, DType::BF16, 2),
            },
            GgufTensor {
                name: "output_norm.weight".into(),
                gguf_dims: vec![hidden as u64],
                ggml_type: ggml_type_id(TensorEncoding::Raw, DType::F32),
                data: dense_bytes(DType::F32, hidden, 3),
            },
        ];

        let mut tag = 20u64;
        for l in 0..layers {
            for (role, dims, enc, dt) in [
                (
                    "attn_norm",
                    vec![hidden as u64],
                    TensorEncoding::Raw,
                    DType::F32,
                ),
                (
                    "attn_q",
                    vec![hidden as u64, q_w as u64],
                    attn_enc,
                    DType::BF16,
                ),
                (
                    "attn_k",
                    vec![hidden as u64, kv_w as u64],
                    attn_enc,
                    DType::BF16,
                ),
                (
                    "attn_v",
                    vec![hidden as u64, kv_w as u64],
                    attn_enc,
                    DType::BF16,
                ),
                (
                    "attn_q_norm",
                    vec![head_dim as u64],
                    TensorEncoding::Raw,
                    DType::F32,
                ),
                (
                    "attn_k_norm",
                    vec![head_dim as u64],
                    TensorEncoding::Raw,
                    DType::F32,
                ),
                (
                    "attn_output",
                    vec![q_w as u64, hidden as u64],
                    attn_enc,
                    DType::BF16,
                ),
                (
                    "ffn_norm",
                    vec![hidden as u64],
                    TensorEncoding::Raw,
                    DType::F32,
                ),
                (
                    "ffn_gate_inp",
                    vec![hidden as u64, experts as u64],
                    TensorEncoding::Raw,
                    DType::F32,
                ),
            ] {
                let (rows, cols) = if dims.len() == 1 {
                    (1, dims[0] as usize)
                } else {
                    (dims[1] as usize, dims[0] as usize)
                };
                tensors.push(GgufTensor {
                    name: format!("blk.{l}.{role}.weight"),
                    gguf_dims: dims,
                    ggml_type: ggml_type_id(enc, dt),
                    data: mat_data(rows, cols, enc, dt, tag),
                });
                tag += 1;
            }

            // Stacked rank-3 expert tensors: GGUF dims [in, out, experts] -> row-major [experts, out, in].
            for (role, out_dim, in_dim, enc) in [
                ("ffn_gate_exps", exp_inter, hidden, gate_up_enc),
                ("ffn_up_exps", exp_inter, hidden, gate_up_enc),
                ("ffn_down_exps", hidden, exp_inter, down_enc),
            ] {
                let mut stacked = Vec::new();
                for e in 0..experts {
                    stacked.extend_from_slice(&mat_data(
                        out_dim,
                        in_dim,
                        enc,
                        DType::BF16,
                        tag + (e as u64) * 101,
                    ));
                }
                tensors.push(GgufTensor {
                    name: format!("blk.{l}.{role}.weight"),
                    gguf_dims: vec![in_dim as u64, out_dim as u64, experts as u64],
                    ggml_type: ggml_type_id(enc, DType::BF16),
                    data: stacked,
                });
                tag += 1000;
            }
        }

        Self {
            metadata,
            tensors,
            alignment: 32,
        }
    }

    fn build_bytes(&self) -> Vec<u8> {
        let align_up = |v: usize, a: usize| (v + a - 1) & !(a - 1);
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(self.metadata.len() as u64).to_le_bytes());
        for (k, tag, val) in &self.metadata {
            out.extend_from_slice(&gguf_str(k));
            out.extend_from_slice(&tag.to_le_bytes());
            out.extend_from_slice(val);
        }
        let mut rel = 0usize;
        for t in &self.tensors {
            out.extend_from_slice(&gguf_str(&t.name));
            out.extend_from_slice(&(t.gguf_dims.len() as u32).to_le_bytes());
            for &d in &t.gguf_dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&t.ggml_type.to_le_bytes());
            out.extend_from_slice(&(rel as u64).to_le_bytes());
            rel = align_up(rel + t.data.len(), self.alignment);
        }
        let pad = align_up(out.len(), self.alignment) - out.len();
        out.resize(out.len() + pad, 0);
        for t in &self.tensors {
            out.extend_from_slice(&t.data);
            let tpad = align_up(t.data.len(), self.alignment) - t.data.len();
            out.resize(out.len() + tpad, 0);
        }
        out
    }
}

// ============================================================================
// Tests
// ============================================================================

#[test]
fn safetensors_moe_single_and_sharded_convert_deterministically_and_verify() {
    for sharded in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        build_dhir_moe_st_dir(dir.path(), 2, 4, 2, 16, 24, 32, sharded, |_| {}, |_| {});

        let out1 = dir.path().join("moe1.rif");
        let out2 = dir.path().join("moe2.rif");
        let opts = Options {
            snapshot_dir: Some(dir.path().into()),
            ..Options::default()
        };
        let rep = convert(dir.path(), &out1, &opts).unwrap();
        assert_eq!(rep.architecture, "org.rif.dhir_moe");
        assert_eq!(rep.configuration_version, 1);
        // 3 shared global + 2 layers * (9 shared+router + 4*3 experts) = 3 + 2 * 21 = 45.
        assert_eq!(rep.source_tensors, 45);
        assert_eq!(rep.rif_tensors, 45);
        assert_eq!(rep.shard_count, if sharded { 2 } else { 1 });

        // Deterministic repeat output & atomic no-clobber on existing target.
        convert(dir.path(), &out2, &opts).unwrap();
        assert_eq!(fs::read(&out1).unwrap(), fs::read(&out2).unwrap());
        let clobber = convert(dir.path(), &out1, &opts).unwrap_err();
        assert!(clobber.to_string().contains("already exists"), "{clobber}");

        // Independent verify against source passes.
        let ver = verify(dir.path(), &out1, &opts).unwrap();
        assert_eq!(ver.rif_tensors, 45);

        // Verify independently addressable canonical owners and metadata.
        let rif = RifReader::open_with_limits(&out1, Limits::default(), Some(dir.path())).unwrap();
        let meta = rif.index().metadata();
        assert_eq!(meta.architecture, "org.rif.dhir_moe");
        assert_eq!(meta.configuration["moe"]["expert_count"], 4);
        assert_eq!(meta.configuration["moe"]["experts_per_token"], 2);
        assert_eq!(meta.configuration["moe"]["expert_intermediate_size"], 24);
        assert_eq!(meta.configuration["moe"]["shared_experts"], Value::Null);
        let router = rif
            .index()
            .tensor_by_name("layers.0.moe.router.weight")
            .unwrap();
        assert_eq!(router.shape, vec![4, 16]);
        let e3_down = rif
            .index()
            .tensor_by_name("layers.1.moe.experts.3.down.weight")
            .unwrap();
        assert_eq!(e3_down.shape, vec![16, 24]);
        assert!(e3_down.shared_with.is_none());
    }
}

#[test]
fn gguf_moe_stacked_dense_and_mixed_packed_slices_losslessly_and_verifies() {
    for mixed_packed in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        // Use 256-aligned hidden & exp_inter so Q4_K / Q6_K super-blocks are valid.
        let fixture = GgufMoeFixture::new(2, 4, 2, 256, 256, 32, mixed_packed);
        let gguf_path = dir.path().join("moe.gguf");
        fs::write(&gguf_path, fixture.build_bytes()).unwrap();

        let out1 = dir.path().join("moe1.rif");
        let out2 = dir.path().join("moe2.rif");
        let opts = Options {
            snapshot_dir: Some(dir.path().into()),
            ..Options::default()
        };
        let rep = convert(&gguf_path, &out1, &opts).unwrap();
        assert_eq!(rep.architecture, "org.rif.dhir_moe");
        assert_eq!(rep.configuration_version, 1);
        // Source: 3 global + 2 * (9 shared+router + 3 stacked) = 27.
        // RIF:    3 global + 2 * (9 shared+router + 4*3 experts) = 45.
        assert_eq!(rep.source_tensors, 27);
        assert_eq!(rep.rif_tensors, 45);

        // Deterministic output + no-clobber.
        convert(&gguf_path, &out2, &opts).unwrap();
        assert_eq!(fs::read(&out1).unwrap(), fs::read(&out2).unwrap());
        assert!(convert(&gguf_path, &out1, &opts).is_err());

        // Independent verify passes.
        let ver = verify(&gguf_path, &out1, &opts).unwrap();
        assert_eq!(ver.rif_tensors, 45);

        // Independently verify every sliced expert tensor byte-for-byte against stacked GGUF source.
        let rif_bytes = fs::read(&out1).unwrap();
        let rif = RifReader::from_bytes(&rif_bytes, Limits::default()).unwrap();
        for l in 0..2 {
            for (gguf_role, rif_role) in [
                ("ffn_gate_exps", "gate"),
                ("ffn_up_exps", "up"),
                ("ffn_down_exps", "down"),
            ] {
                let src_name = format!("blk.{l}.{gguf_role}.weight");
                let src = fixture.tensors.iter().find(|t| t.name == src_name).unwrap();
                let slice_len = src.data.len() / 4;
                for e in 0..4 {
                    let rif_name = format!("layers.{l}.moe.experts.{e}.{rif_role}.weight");
                    let info = rif.index().tensor_by_name(&rif_name).unwrap();
                    let actual = rif.tensor_bytes(info.id).unwrap();
                    let expected = &src.data[e * slice_len..(e + 1) * slice_len];
                    assert_eq!(actual, expected, "expert slice mismatch for {rif_name}");
                }
            }
        }

        // Verify swapped expert slice is caught by `verify`!
        let mut tampered_fixture = fixture;
        let stacked = tampered_fixture
            .tensors
            .iter_mut()
            .find(|t| t.name == "blk.0.ffn_gate_exps.weight")
            .unwrap();
        let sl = stacked.data.len() / 4;
        let e0 = stacked.data[0..sl].to_vec();
        let e1 = stacked.data[sl..2 * sl].to_vec();
        stacked.data[0..sl].copy_from_slice(&e1);
        stacked.data[sl..2 * sl].copy_from_slice(&e0);
        let tampered_path = dir.path().join("tampered.gguf");
        fs::write(&tampered_path, tampered_fixture.build_bytes()).unwrap();
        assert!(
            verify(&tampered_path, &out1, &opts).is_err(),
            "swapped expert slice must fail independent verification"
        );
    }
}

#[test]
fn moe_converters_reject_invalid_architecture_shapes_and_unsupported_features() {
    let opts = Options::default();

    // 1. Safetensors invalid configurations & tensors.
    type StCase<'a> = (
        &'a str,
        Box<dyn FnOnce(&mut Value)>,
        Box<dyn FnOnce(&mut Vec<StTensor>)>,
    );
    let st_cases: Vec<StCase<'_>> = vec![
        (
            "zero experts",
            Box::new(|c| {
                c["num_experts"] = json!(0);
            }),
            Box::new(|_| {}),
        ),
        (
            "top_k exceeds expert_count",
            Box::new(|c| {
                c["num_experts_per_tok"] = json!(5);
            }),
            Box::new(|_| {}),
        ),
        (
            "shared experts unsupported",
            Box::new(|c| {
                c["shared_expert_intermediate_size"] = json!(24);
            }),
            Box::new(|_| {}),
        ),
        (
            "router bias unsupported",
            Box::new(|c| {
                c["router_bias"] = json!(true);
            }),
            Box::new(|_| {}),
        ),
        (
            "unsupported activation",
            Box::new(|c| {
                c["hidden_act"] = json!("gelu");
            }),
            Box::new(|_| {}),
        ),
        (
            "missing expert tensor",
            Box::new(|_| {}),
            Box::new(|ts| {
                ts.retain(|t| t.name != "model.layers.0.mlp.experts.2.up_proj.weight");
            }),
        ),
        (
            "wrong router shape",
            Box::new(|_| {}),
            Box::new(|ts| {
                let r = ts
                    .iter_mut()
                    .find(|t| t.name == "model.layers.0.mlp.gate.weight")
                    .unwrap();
                r.shape = vec![3, 16];
                r.bytes = dense_bytes(DType::BF16, 3 * 16, 99);
            }),
        ),
        (
            "wrong expert intermediate shape",
            Box::new(|_| {}),
            Box::new(|ts| {
                let g = ts
                    .iter_mut()
                    .find(|t| t.name == "model.layers.0.mlp.experts.0.gate_proj.weight")
                    .unwrap();
                g.shape = vec![16, 16];
                g.bytes = dense_bytes(DType::BF16, 16 * 16, 99);
            }),
        ),
        (
            "unexpected extra expert ID",
            Box::new(|_| {}),
            Box::new(|ts| {
                ts.push(StTensor {
                    name: "model.layers.0.mlp.experts.4.gate_proj.weight".into(),
                    dtype: StDtype::BF16,
                    shape: vec![24, 16],
                    bytes: dense_bytes(DType::BF16, 24 * 16, 777),
                });
            }),
        ),
    ];

    for (label, cfg_patch, tensor_patch) in st_cases {
        let dir = tempfile::tempdir().unwrap();
        build_dhir_moe_st_dir(
            dir.path(),
            1,
            4,
            2,
            16,
            24,
            32,
            false,
            cfg_patch,
            tensor_patch,
        );
        let out = dir.path().join("out.rif");
        assert!(
            convert(dir.path(), &out, &opts).is_err(),
            "Safetensors case {label:?} should be rejected"
        );
        assert!(
            !out.exists(),
            "failed conversion must not publish {label:?}"
        );
    }

    // 2. GGUF invalid configurations, bad expert-axis ordering, bad block geometry, truncated source.
    {
        // Shared experts > 0 rejected.
        let dir = tempfile::tempdir().unwrap();
        let mut f = GgufMoeFixture::new(1, 4, 2, 256, 256, 32, true);
        f.metadata.push((
            "dhirmoe.expert_shared_count".into(),
            4,
            1u32.to_le_bytes().to_vec(),
        ));
        let p = dir.path().join("bad_shared.gguf");
        fs::write(&p, f.build_bytes()).unwrap();
        assert!(convert(&p, &dir.path().join("o.rif"), &opts).is_err());
    }
    {
        // Non-softmax gating function rejected.
        let dir = tempfile::tempdir().unwrap();
        let mut f = GgufMoeFixture::new(1, 4, 2, 256, 256, 32, true);
        f.metadata.push((
            "dhirmoe.expert_gating_func".into(),
            4,
            2u32.to_le_bytes().to_vec(),
        ));
        let p = dir.path().join("bad_gating.gguf");
        fs::write(&p, f.build_bytes()).unwrap();
        assert!(convert(&p, &dir.path().join("o.rif"), &opts).is_err());
    }
    {
        // Incorrect expert-axis ordering [experts, in, out] instead of [in, out, experts] rejected.
        let dir = tempfile::tempdir().unwrap();
        let mut f = GgufMoeFixture::new(1, 4, 2, 256, 256, 32, false);
        let t = f
            .tensors
            .iter_mut()
            .find(|t| t.name == "blk.0.ffn_gate_exps.weight")
            .unwrap();
        t.gguf_dims = vec![4, 256, 256];
        let p = dir.path().join("bad_axis.gguf");
        fs::write(&p, f.build_bytes()).unwrap();
        assert!(convert(&p, &dir.path().join("o.rif"), &opts).is_err());
    }
    {
        // Invalid block geometry (Q4_K requires multiple of 256 columns; 128 rejected).
        let dir = tempfile::tempdir().unwrap();
        let mut f = GgufMoeFixture::new(1, 4, 2, 256, 256, 32, true);
        f.metadata
            .iter_mut()
            .find(|(k, _, _)| k == "dhirmoe.expert_feed_forward_length")
            .unwrap()
            .2 = 128u32.to_le_bytes().to_vec();
        let p = dir.path().join("bad_block.gguf");
        fs::write(&p, f.build_bytes()).unwrap();
        assert!(convert(&p, &dir.path().join("o.rif"), &opts).is_err());
    }
    {
        // Truncated GGUF source rejected cleanly without publishing output.
        let dir = tempfile::tempdir().unwrap();
        let f = GgufMoeFixture::new(1, 4, 2, 256, 256, 32, true);
        let mut bytes = f.build_bytes();
        bytes.truncate(bytes.len() - 64);
        let p = dir.path().join("trunc.gguf");
        fs::write(&p, bytes).unwrap();
        let out = dir.path().join("o.rif");
        assert!(convert(&p, &out, &opts).is_err());
        assert!(!out.exists());
    }
}
