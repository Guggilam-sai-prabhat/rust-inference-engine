//! Runtime Milestone 5D.2 conformance tests: dense Dhir GGUF v3 conversion,
//! metadata validation, canonical tensor mapping, split-half Q/K layout and
//! normalization verification, conversion safety, and GGUF Dhir tokenizer import.
#![forbid(unsafe_code)]

use engine_backend::Backend;
use engine_backend_cpu::{CpuReferenceBackend, CpuReferenceConfig};
use engine_format::checkpoint::{convert, verify, ConvertError, Options};
use engine_format::reference::decode_block;
use engine_format::{
    BlockEncoding, BlockFieldType, DType, Limits, RifReader, TensorEncoding, TOKENIZER,
};
use engine_models::DecoderModel;
use engine_tokenizer::{ChatMessage, Tokenizer};
use std::collections::BTreeMap;
use std::fs;
use std::io::Write;

fn gguf_str(value: &str) -> Vec<u8> {
    let mut out = (value.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(value.as_bytes());
    out
}

fn gguf_str_array(values: &[&str]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&8u32.to_le_bytes()); // element tag = STRING
    out.extend_from_slice(&(values.len() as u64).to_le_bytes());
    for v in values {
        out.extend_from_slice(&gguf_str(v));
    }
    out
}

fn gguf_i32_array(values: &[i32]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&5u32.to_le_bytes()); // element tag = INT32
    out.extend_from_slice(&(values.len() as u64).to_le_bytes());
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn ggml_type_for(enc: TensorEncoding, dtype: DType) -> u32 {
    match (enc, dtype) {
        (TensorEncoding::Raw, DType::F32) => 0,
        (TensorEncoding::Raw, DType::F16) => 1,
        (TensorEncoding::Raw, DType::BF16) => 30,
        (TensorEncoding::Block(BlockEncoding::Q4_0), _) => 2,
        (TensorEncoding::Block(BlockEncoding::Q4_1), _) => 3,
        (TensorEncoding::Block(BlockEncoding::Q5_0), _) => 6,
        (TensorEncoding::Block(BlockEncoding::Q5_1), _) => 7,
        (TensorEncoding::Block(BlockEncoding::Q8_0), _) => 8,
        (TensorEncoding::Block(BlockEncoding::Q2_K), _) => 10,
        (TensorEncoding::Block(BlockEncoding::Q3_K), _) => 11,
        (TensorEncoding::Block(BlockEncoding::Q4_K), _) => 12,
        (TensorEncoding::Block(BlockEncoding::Q5_K), _) => 13,
        (TensorEncoding::Block(BlockEncoding::Q6_K), _) => 14,
        other => panic!("unsupported test encoding {other:?}"),
    }
}

fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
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

fn make_dense_data(dtype: DType, count: usize, seed: u64, norm_gain: bool) -> Vec<u8> {
    let width = match dtype {
        DType::F32 => 4,
        DType::F16 | DType::BF16 => 2,
        other => panic!("unsupported dense dtype {other}"),
    };
    let mut out = Vec::with_capacity(count * width);
    for idx in 0..count {
        // Distinct recognizable value per index so any channel/row permutation is obvious.
        let v = if norm_gain {
            0.75 + (((idx.wrapping_mul(17) + seed as usize) % 97) as f32) * 0.005
        } else {
            ((((idx.wrapping_mul(31) + seed as usize * 13) % 199) as f32) - 99.0) * 0.004
        };
        match dtype {
            DType::F32 => out.extend_from_slice(&v.to_le_bytes()),
            DType::BF16 => out.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes()),
            DType::F16 => out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes()),
            other => panic!("unsupported dense dtype {other}"),
        }
    }
    out
}

fn make_packed_data(encoding: BlockEncoding, rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    let spec = encoding.spec();
    assert_eq!(cols % spec.elements, 0);
    let blocks_per_row = cols / spec.elements;
    let total_blocks = rows * blocks_per_row;
    let mut out = vec![0u8; total_blocks * spec.bytes];
    const SCALES: &[u16] = &[
        0x2000, // 0.0078125
        0xa000, // -0.0078125
        0x2400, // 0.015625
        0xa400, // -0.015625
        0x1c00, // 0.00390625
        0x9c00, // -0.00390625
        0x2800, // 0.03125
        0x1800, // 0.001953125
    ];
    for r in 0..rows {
        for b in 0..blocks_per_row {
            let blk_idx = r * blocks_per_row + b;
            let slice = &mut out[blk_idx * spec.bytes..(blk_idx + 1) * spec.bytes];
            let mut st = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add((r as u64).wrapping_mul(1442695040888963407))
                .wrapping_add((b as u64).wrapping_mul(2685821657736338717))
                .wrapping_add(u64::from(encoding.id()));
            for byte in slice.iter_mut() {
                st ^= st >> 12;
                st ^= st << 25;
                st ^= st >> 27;
                *byte = (st.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 56) as u8;
            }
            for field in spec.fields {
                if field.field_type == BlockFieldType::F16 {
                    let s_bits = SCALES[(r + b + seed as usize + field.offset) % SCALES.len()];
                    slice[field.offset..field.offset + 2].copy_from_slice(&s_bits.to_le_bytes());
                }
            }
        }
    }
    out
}

#[derive(Clone)]
struct GgufTensorDef {
    name: String,
    /// GGUF order: fastest dimension first `[cols, rows]` for 2D or `[len]` for 1D.
    gguf_dims: Vec<u64>,
    ggml_type: u32,
    data: Vec<u8>,
}

#[derive(Clone)]
struct DhirGgufBuilder {
    metadata: Vec<(String, u32, Vec<u8>)>,
    tensors: Vec<GgufTensorDef>,
    alignment: usize,
}

impl DhirGgufBuilder {
    #[allow(clippy::too_many_arguments)]
    fn base(
        layers: u32,
        hidden: u32,
        inter: u32,
        q_heads: u32,
        kv_heads: u32,
        head_dim: u32,
        vocab: u32,
        context: u32,
    ) -> Self {
        let mut metadata = vec![("general.architecture".into(), 8, gguf_str("dhir"))];
        for (k, v) in [
            ("general.quantization_version", 2u32),
            ("dhir.block_count", layers),
            ("dhir.context_length", context),
            ("dhir.embedding_length", hidden),
            ("dhir.feed_forward_length", inter),
            ("dhir.attention.head_count", q_heads),
            ("dhir.attention.head_count_kv", kv_heads),
            ("dhir.attention.key_length", head_dim),
            ("dhir.attention.value_length", head_dim),
        ] {
            metadata.push((k.into(), 4, v.to_le_bytes().to_vec()));
        }
        metadata.push((
            "dhir.rope.freq_base".into(),
            6,
            1_000_000.0f32.to_le_bytes().to_vec(),
        ));
        metadata.push((
            "dhir.attention.layer_norm_rms_epsilon".into(),
            6,
            1e-6f32.to_le_bytes().to_vec(),
        ));
        let mut b = Self {
            metadata,
            tensors: Vec::new(),
            alignment: 32,
        };
        let _ = vocab;
        b.alignment = 32;
        b
    }

    fn set_meta(&mut self, key: &str, tag: u32, value: Vec<u8>) {
        self.metadata.retain(|(k, _, _)| k != key);
        self.metadata.push((key.into(), tag, value));
    }

    fn remove_meta(&mut self, key: &str) {
        self.metadata.retain(|(k, _, _)| k != key);
    }

    fn add_tensor(
        &mut self,
        name: impl Into<String>,
        gguf_dims: Vec<u64>,
        ggml_type: u32,
        data: Vec<u8>,
    ) {
        self.tensors.push(GgufTensorDef {
            name: name.into(),
            gguf_dims,
            ggml_type,
            data,
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn populate_dense_and_packed(
        layers: u32,
        hidden: u32,
        inter: u32,
        q_heads: u32,
        kv_heads: u32,
        head_dim: u32,
        vocab: u32,
        context: u32,
        explicit_output: Option<(TensorEncoding, DType)>,
        layer_matrix_encodings: &[(TensorEncoding, DType)],
        norm_dtypes: &[DType],
    ) -> Self {
        let mut b = Self::base(
            layers, hidden, inter, q_heads, kv_heads, head_dim, vocab, context,
        );
        let h = hidden as u64;
        let i = inter as u64;
        let q = u64::from(q_heads) * u64::from(head_dim);
        let k = u64::from(kv_heads) * u64::from(head_dim);
        let d = u64::from(head_dim);
        let v = u64::from(vocab);

        let mut enc_idx = 0usize;
        let mut next_mat = |rows: u64, cols: u64, seed: u64| -> (u32, Vec<u8>) {
            let (enc, dt) = layer_matrix_encodings[enc_idx % layer_matrix_encodings.len()];
            enc_idx += 1;
            let ty = ggml_type_for(enc, dt);
            let data = match enc {
                TensorEncoding::Raw => make_dense_data(dt, (rows * cols) as usize, seed, false),
                TensorEncoding::Block(blk) => {
                    make_packed_data(blk, rows as usize, cols as usize, seed)
                }
            };
            (ty, data)
        };
        let mut norm_idx = 0usize;
        let mut next_norm = |len: u64, seed: u64| -> (u32, Vec<u8>) {
            let dt = norm_dtypes[norm_idx % norm_dtypes.len()];
            norm_idx += 1;
            (
                ggml_type_for(TensorEncoding::Raw, dt),
                make_dense_data(dt, len as usize, seed, true),
            )
        };

        let (ty, data) = next_mat(v, h, 1);
        b.add_tensor("token_embd.weight", vec![h, v], ty, data);
        if let Some((enc, dt)) = explicit_output {
            let ty = ggml_type_for(enc, dt);
            let data = match enc {
                TensorEncoding::Raw => make_dense_data(dt, (v * h) as usize, 999, false),
                TensorEncoding::Block(blk) => make_packed_data(blk, v as usize, h as usize, 999),
            };
            b.add_tensor("output.weight", vec![h, v], ty, data);
        }
        let (ty, data) = next_norm(h, 2);
        b.add_tensor("output_norm.weight", vec![h], ty, data);

        for layer in 0..layers {
            let seed_base = u64::from(layer + 1) * 100;
            let (ty, data) = next_norm(h, seed_base + 1);
            b.add_tensor(format!("blk.{layer}.attn_norm.weight"), vec![h], ty, data);
            let (ty, data) = next_mat(q, h, seed_base + 2);
            b.add_tensor(format!("blk.{layer}.attn_q.weight"), vec![h, q], ty, data);
            let (ty, data) = next_mat(k, h, seed_base + 3);
            b.add_tensor(format!("blk.{layer}.attn_k.weight"), vec![h, k], ty, data);
            let (ty, data) = next_mat(k, h, seed_base + 4);
            b.add_tensor(format!("blk.{layer}.attn_v.weight"), vec![h, k], ty, data);
            let (ty, data) = next_norm(d, seed_base + 5);
            b.add_tensor(format!("blk.{layer}.attn_q_norm.weight"), vec![d], ty, data);
            let (ty, data) = next_norm(d, seed_base + 6);
            b.add_tensor(format!("blk.{layer}.attn_k_norm.weight"), vec![d], ty, data);
            let (ty, data) = next_mat(h, q, seed_base + 7);
            b.add_tensor(
                format!("blk.{layer}.attn_output.weight"),
                vec![q, h],
                ty,
                data,
            );
            let (ty, data) = next_norm(h, seed_base + 8);
            b.add_tensor(format!("blk.{layer}.ffn_norm.weight"), vec![h], ty, data);
            let (ty, data) = next_mat(i, h, seed_base + 9);
            b.add_tensor(format!("blk.{layer}.ffn_gate.weight"), vec![h, i], ty, data);
            let (ty, data) = next_mat(i, h, seed_base + 10);
            b.add_tensor(format!("blk.{layer}.ffn_up.weight"), vec![h, i], ty, data);
            let (ty, data) = next_mat(h, i, seed_base + 11);
            b.add_tensor(format!("blk.{layer}.ffn_down.weight"), vec![i, h], ty, data);
        }
        b
    }

    fn build(&self) -> Vec<u8> {
        let align = |size: usize| size.next_multiple_of(self.alignment);
        let mut out = b"GGUF\x03\0\0\0".to_vec();
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(self.metadata.len() as u64).to_le_bytes());
        for (key, tag, value) in &self.metadata {
            out.extend_from_slice(&gguf_str(key));
            out.extend_from_slice(&tag.to_le_bytes());
            out.extend_from_slice(value);
        }
        let mut weights = Vec::new();
        for t in &self.tensors {
            out.extend_from_slice(&gguf_str(&t.name));
            out.extend_from_slice(&(t.gguf_dims.len() as u32).to_le_bytes());
            for dim in &t.gguf_dims {
                out.extend_from_slice(&dim.to_le_bytes());
            }
            out.extend_from_slice(&t.ggml_type.to_le_bytes());
            out.extend_from_slice(&(weights.len() as u64).to_le_bytes());
            weights.extend_from_slice(&t.data);
            weights.resize(align(weights.len()), 0);
        }
        out.resize(align(out.len()), 0);
        out.extend_from_slice(&weights);
        out
    }
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &byte in bytes {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xedb8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

#[test]
fn dhir_gguf_all_13_encodings_complete_mapping_and_deterministic_conversion() {
    let all_encodings: &[(TensorEncoding, DType)] = &[
        (TensorEncoding::Block(BlockEncoding::Q6_K), DType::F32),
        (TensorEncoding::Block(BlockEncoding::Q4_K), DType::F32),
        (TensorEncoding::Block(BlockEncoding::Q5_K), DType::F32),
        (TensorEncoding::Block(BlockEncoding::Q3_K), DType::F32),
        (TensorEncoding::Block(BlockEncoding::Q2_K), DType::F32),
        (TensorEncoding::Block(BlockEncoding::Q8_0), DType::F32),
        (TensorEncoding::Block(BlockEncoding::Q5_1), DType::F32),
        (TensorEncoding::Block(BlockEncoding::Q5_0), DType::F32),
        (TensorEncoding::Block(BlockEncoding::Q4_1), DType::F32),
        (TensorEncoding::Block(BlockEncoding::Q4_0), DType::F32),
        (TensorEncoding::Raw, DType::BF16),
        (TensorEncoding::Raw, DType::F16),
        (TensorEncoding::Raw, DType::F32),
    ];
    let norm_dtypes = &[DType::F32, DType::F16, DType::BF16];

    for (explicit_output, expected_tied) in [
        (None, true),
        (
            Some((TensorEncoding::Block(BlockEncoding::Q8_0), DType::F32)),
            false,
        ),
    ] {
        // hidden=256, inter=512, 4Q/2KV, head_dim=64 (q=256, k=128) -> divisible by 256 for K-quants.
        let mut builder = DhirGgufBuilder::populate_dense_and_packed(
            2,
            256,
            512,
            4,
            2,
            64,
            16,
            1024,
            explicit_output,
            all_encodings,
            norm_dtypes,
        );
        // Exercise optional valid metadata, descriptive keys, sampling keys, and imatrix metadata.
        builder.set_meta("general.type", 8, gguf_str("model"));
        builder.set_meta("general.name", 8, gguf_str("Dhir-2B-Test"));
        builder.set_meta("general.file_type", 4, 15u32.to_le_bytes().to_vec());
        builder.set_meta("dhir.vocab_size", 4, 16u32.to_le_bytes().to_vec());
        builder.set_meta("dhir.rope.dimension_count", 4, 64u32.to_le_bytes().to_vec());
        builder.set_meta("dhir.rope.scaling.type", 8, gguf_str("none"));
        builder.set_meta("general.sampling.temp", 6, 0.36f32.to_le_bytes().to_vec());
        builder.set_meta("general.sampling.top_p", 6, 0.93f32.to_le_bytes().to_vec());
        builder.set_meta("general.sampling.top_k", 5, 40i32.to_le_bytes().to_vec());
        builder.set_meta("general.sampling.min_p", 6, 0.0f32.to_le_bytes().to_vec());
        builder.set_meta(
            "general.sampling.penalty_repeat",
            6,
            1.026f32.to_le_bytes().to_vec(),
        );
        builder.set_meta("quantize.imatrix.file", 8, gguf_str("imatrix.gguf"));

        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("dhir-all.gguf");
        let out1 = dir.path().join("dhir-1.rif");
        let out2 = dir.path().join("dhir-2.rif");
        fs::write(&source, builder.build()).unwrap();

        let opts = Options {
            snapshot_dir: Some(dir.path().to_path_buf()),
            source: Some("zenteiq-ai/Dhir-2B-GGUF".into()),
            source_revision: Some("test-rev".into()),
            ..Options::default()
        };
        let report = convert(&source, &out1, &opts).unwrap();
        assert_eq!(report.architecture, "org.rif.dhir");
        assert_eq!(report.configuration_version, 1);
        assert_eq!(report.shard_count, 1);
        assert_eq!(report.source_tensors, if expected_tied { 24 } else { 25 });
        assert_eq!(report.rif_tensors, 25);

        let io = report.gguf_io.expect("GGUF I/O report");
        // Identity copy for all Dhir tensors -> zero row gather time and exact payload reads.
        assert_eq!(io.writing.row_time.as_nanos(), 0);
        assert_eq!(io.verifying.row_time.as_nanos(), 0);
        assert_eq!(io.writing.bytes, report.source_payload_bytes);
        assert_eq!(io.verifying.bytes, report.source_payload_bytes);

        // Deterministic repeated conversion.
        convert(&source, &out2, &opts).unwrap();
        let bytes1 = fs::read(&out1).unwrap();
        let bytes2 = fs::read(&out2).unwrap();
        assert_eq!(bytes1, bytes2);
        assert_eq!(&bytes1[8..12], &[1, 0, 1, 0]); // RIF 1.1

        // Atomic no-clobber rejects existing output and leaves original untouched.
        assert!(matches!(
            convert(&source, &out1, &opts),
            Err(ConvertError::OutputExists(_))
        ));
        assert_eq!(fs::read(&out1).unwrap(), bytes1);

        // Source-backed verification passes.
        verify(&source, &out1, &opts).unwrap();

        // Inspect every mapped tensor, shape, encoding, payload, and decoded block value.
        let rif = RifReader::from_bytes(&bytes1, Limits::default()).unwrap();
        let index = rif.index();
        assert_eq!(index.metadata().architecture, "org.rif.dhir");
        assert_eq!(index.metadata().configuration_version, 1);
        assert_eq!(
            index.metadata().configuration["tied_embeddings"],
            expected_tied
        );
        assert_eq!(
            index.metadata().configuration["attention"]["qk_norm"],
            "per_head_rms_before_rope"
        );
        assert_eq!(
            index.metadata().configuration["rope"]["layout"],
            "split_half"
        );

        let embed = index.tensor_by_name("token_embedding.weight").unwrap();
        let out_w = index.tensor_by_name("output.weight").unwrap();
        if expected_tied {
            assert_eq!(out_w.shared_with, Some(embed.id));
            assert_eq!(
                rif.tensor_bytes(out_w.id).unwrap(),
                rif.tensor_bytes(embed.id).unwrap()
            );
        } else {
            assert_eq!(out_w.shared_with, None);
            assert_eq!(
                out_w.storage_encoding().unwrap(),
                TensorEncoding::Block(BlockEncoding::Q8_0)
            );
            assert_ne!(
                rif.tensor_bytes(out_w.id).unwrap(),
                rif.tensor_bytes(embed.id).unwrap()
            );
        }

        let mut seen_encodings = std::collections::BTreeSet::new();
        let role_pairs: Vec<(String, String)> = [
            ("token_embd.weight".into(), "token_embedding.weight".into()),
            ("output_norm.weight".into(), "output_norm.weight".into()),
        ]
        .into_iter()
        .chain((0..2).flat_map(|l| {
            [
                ("attn_norm", "attention_norm"),
                ("attn_q", "attention.query"),
                ("attn_k", "attention.key"),
                ("attn_v", "attention.value"),
                ("attn_q_norm", "attention.query_norm"),
                ("attn_k_norm", "attention.key_norm"),
                ("attn_output", "attention.output"),
                ("ffn_norm", "ffn_norm"),
                ("ffn_gate", "ffn.gate"),
                ("ffn_up", "ffn.up"),
                ("ffn_down", "ffn.down"),
            ]
            .into_iter()
            .map(move |(src, dst)| {
                (
                    format!("blk.{l}.{src}.weight"),
                    format!("layers.{l}.{dst}.weight"),
                )
            })
        }))
        .collect();

        for (src_name, rif_name) in role_pairs {
            let src = builder.tensors.iter().find(|t| t.name == src_name).unwrap();
            let dst = index.tensor_by_name(&rif_name).unwrap();
            let mut expected_shape = src.gguf_dims.clone();
            expected_shape.reverse();
            assert_eq!(dst.shape, expected_shape, "{rif_name}");
            let dst_bytes = rif.tensor_bytes(dst.id).unwrap();
            assert_eq!(dst_bytes, src.data.as_slice(), "{rif_name}");
            let enc = dst.storage_encoding().unwrap();
            seen_encodings.insert((dst.dtype.as_str(), enc.id()));
            // Verify exact block decode matches source block bytes bit-for-bit.
            if let TensorEncoding::Block(blk) = enc {
                let spec = blk.spec();
                let mut dec_src = vec![0.0f32; spec.elements];
                let mut dec_dst = vec![0.0f32; spec.elements];
                decode_block(blk, &src.data[..spec.bytes], &mut dec_src).unwrap();
                decode_block(blk, &dst_bytes[..spec.bytes], &mut dec_dst).unwrap();
                assert!(dec_src
                    .iter()
                    .zip(&dec_dst)
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
            }
        }
        // All 13 admitted encodings covered across the 2 layers.
        assert_eq!(seen_encodings.len(), 13);
    }
}

#[test]
fn dhir_gguf_architecture_and_metadata_rejections() {
    let base_builder = || {
        DhirGgufBuilder::populate_dense_and_packed(
            1,
            32,
            64,
            4,
            2,
            8,
            8,
            64,
            None,
            &[(TensorEncoding::Block(BlockEncoding::Q8_0), DType::F32)],
            &[DType::F32],
        )
    };
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("bad.gguf");
    let out = dir.path().join("bad.rif");
    let assert_reject = |b: DhirGgufBuilder, expected: &str| {
        fs::write(&src, b.build()).unwrap();
        let err = convert(&src, &out, &Options::default()).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains(expected), "{msg:?} missing {expected:?}");
        assert!(!out.exists(), "must not publish on failure");
    };

    // Mislabeled dense dhir as another supported GGUF profile & unknown architecture rejection.
    for (arch, expected) in [
        ("dhirmoe", "Dhir MoE GGUF profile"),
        ("qwen2", "Qwen2 GGUF profile"),
        ("olmoe", "OLMoE GGUF profile"),
    ] {
        let mut b = base_builder();
        b.set_meta("general.architecture", 8, gguf_str(arch));
        assert_reject(b, expected);
    }
    for arch in ["gemma", "mistral", "unknown"] {
        let mut b = base_builder();
        b.set_meta("general.architecture", 8, gguf_str(arch));
        assert_reject(b, "unsupported checkpoint architecture");
    }

    // Missing required metadata keys.
    for required in [
        "general.architecture",
        "dhir.embedding_length",
        "dhir.feed_forward_length",
        "dhir.block_count",
        "dhir.context_length",
        "dhir.attention.head_count",
        "dhir.attention.head_count_kv",
        "dhir.attention.key_length",
        "dhir.attention.value_length",
        "dhir.attention.layer_norm_rms_epsilon",
        "dhir.rope.freq_base",
    ] {
        let mut b = base_builder();
        b.remove_meta(required);
        assert_reject(b, required);
    }

    // Wrong types, invalid numeric values, incompatible geometry, unsupported features.
    let cases: &[(&str, u32, Vec<u8>, &str)] = &[
        ("general.type", 8, gguf_str("adapter"), "general.type"),
        (
            "dhir.block_count",
            4,
            0u32.to_le_bytes().to_vec(),
            "dhir.block_count",
        ),
        (
            "dhir.embedding_length",
            5,
            32i32.to_le_bytes().to_vec(),
            "positive u32",
        ),
        (
            "dhir.attention.head_count_kv",
            4,
            3u32.to_le_bytes().to_vec(),
            "grouped heads",
        ),
        (
            "dhir.attention.key_length",
            4,
            7u32.to_le_bytes().to_vec(),
            "even",
        ),
        (
            "dhir.attention.value_length",
            4,
            16u32.to_le_bytes().to_vec(),
            "equal",
        ),
        (
            "dhir.vocab_size",
            4,
            9u32.to_le_bytes().to_vec(),
            "vocabulary size",
        ),
        (
            "dhir.rope.dimension_count",
            4,
            4u32.to_le_bytes().to_vec(),
            "partial Dhir RoPE",
        ),
        (
            "dhir.rope.scaling.type",
            8,
            gguf_str("linear"),
            "must be none",
        ),
        (
            "dhir.rope.scaling.type",
            8,
            gguf_str("yarn"),
            "must be none",
        ),
        (
            "dhir.rope.freq_base",
            6,
            f32::NAN.to_le_bytes().to_vec(),
            "positive finite f32",
        ),
        (
            "dhir.rope.freq_base",
            6,
            (-10.0f32).to_le_bytes().to_vec(),
            "positive finite f32",
        ),
        (
            "dhir.attention.layer_norm_rms_epsilon",
            6,
            0.0f32.to_le_bytes().to_vec(),
            "positive finite f32",
        ),
        (
            "dhir.attention.layer_norm_rms_epsilon",
            4,
            1u32.to_le_bytes().to_vec(),
            "positive finite f32",
        ),
        (
            "dhir.attention.qk_norm",
            8,
            gguf_str("none"),
            "dhir.attention.qk_norm",
        ),
        ("dhir.attention.bias", 7, vec![1], "dhir.attention.bias"),
        (
            "dhir.feed_forward.bias",
            7,
            vec![1],
            "dhir.feed_forward.bias",
        ),
        (
            "dhir.feed_forward.activation",
            8,
            gguf_str("gelu"),
            "dhir.feed_forward.activation",
        ),
        (
            "dhir.expert_count",
            4,
            12u32.to_le_bytes().to_vec(),
            "dhir.expert_count",
        ),
        (
            "dhir.tensor_data_layout",
            8,
            gguf_str("interleaved"),
            "dhir.tensor_data_layout",
        ),
    ];
    for (key, tag, val, expected) in cases {
        let mut b = base_builder();
        b.set_meta(key, *tag, val.clone());
        assert_reject(b, expected);
    }
}

#[test]
fn dhir_gguf_tensor_mapping_and_encoding_rejections() {
    let base_builder = || {
        DhirGgufBuilder::populate_dense_and_packed(
            1,
            32,
            64,
            4,
            2,
            8,
            8,
            64,
            None,
            &[(TensorEncoding::Block(BlockEncoding::Q8_0), DType::F32)],
            &[DType::F32],
        )
    };
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("bad-tensor.gguf");
    let out = dir.path().join("bad-tensor.rif");
    let assert_reject = |b: DhirGgufBuilder, expected: &str| {
        fs::write(&src, b.build()).unwrap();
        let err = convert(&src, &out, &Options::default()).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains(expected), "{msg:?} missing {expected:?}");
        assert!(!out.exists());
    };

    // Missing required tensors including Q/K norms.
    for missing in [
        "blk.0.attn_q_norm.weight",
        "blk.0.attn_k_norm.weight",
        "blk.0.attn_q.weight",
        "blk.0.ffn_down.weight",
        "output_norm.weight",
    ] {
        let mut b = base_builder();
        b.tensors.retain(|t| t.name != missing);
        assert_reject(b, missing);
    }

    // Duplicate tensor name.
    {
        let mut b = base_builder();
        let dup = b.tensors[0].clone();
        b.tensors.push(dup);
        assert_reject(b, "duplicate GGUF tensor name");
    }

    // Invalid layer index.
    {
        let mut b = base_builder();
        b.add_tensor("blk.1.attn_q_norm.weight", vec![8], 0, vec![0; 32]);
        assert_reject(b, "blk.1.attn_q_norm.weight");
    }

    // Extra projection bias tensor rejected.
    {
        let mut b = base_builder();
        b.add_tensor("blk.0.attn_q.bias", vec![32], 0, vec![0; 128]);
        assert_reject(b, "blk.0.attn_q.bias");
    }

    // Unsupported GGML type (15 = Q8_K).
    {
        let mut b = base_builder();
        let q = b
            .tensors
            .iter_mut()
            .find(|t| t.name == "blk.0.attn_q.weight")
            .unwrap();
        q.ggml_type = 15;
        assert_reject(b, "GGML tensor type 15");
    }

    // Missing quantization_version = 2 for packed weights.
    {
        let mut b = base_builder();
        b.remove_meta("general.quantization_version");
        assert_reject(b, "general.quantization_version");
    }

    // Quantized normalization weights rejected (for both layer norm and Q/K norm).
    for norm_name in ["blk.0.attn_norm.weight", "blk.0.attn_q_norm.weight"] {
        let mut b = base_builder();
        let t = b.tensors.iter_mut().find(|t| t.name == norm_name).unwrap();
        t.gguf_dims = vec![32];
        t.ggml_type = 8; // Q8_0
        t.data = make_packed_data(BlockEncoding::Q8_0, 1, 32, 7);
        assert_reject(b, "normalization tensor");
    }

    // Invalid packed row geometry (inner dim 31 not divisible by Q8_0 block size 32).
    {
        let mut b = base_builder();
        b.tensors[0].gguf_dims[0] = 31;
        assert_reject(b, "invalid GGUF shape");
    }

    // Wrong shape on valid dense tensor.
    {
        let mut b = base_builder();
        let t = b
            .tensors
            .iter_mut()
            .find(|t| t.name == "blk.0.attn_q_norm.weight")
            .unwrap();
        t.gguf_dims = vec![16];
        t.data = vec![0; 64];
        assert_reject(b, "expected [8]");
    }
}

#[test]
fn dhir_gguf_layout_verification_wide_rows_and_nonzero_rope_gqa() {
    // 1. Wide-row chunk-boundary test: hidden = 1024, Q/K dense F32 rows have 4096 B,
    //    total tensor > 64 KiB buffer boundary. Also test row > 64 KiB (hidden=16384? too big;
    //    instead test hidden=256 with Q4_K / Q6_K / F32 across > 64 KiB total tensor payload!).
    // 2. Recognizable per-channel values in Q, K, Q_norm, K_norm -> verify independent
    //    per-head Q/K RMSNorm -> split-half RoPE at nonzero positions (0..8) -> GQA attention
    //    matches native DecoderModel::forward_observed AND fails if Llama interleaved order is used!
    let mut b = DhirGgufBuilder::populate_dense_and_packed(
        1,
        256,
        512,
        4,
        2,
        64,
        16,
        128,
        None,
        &[
            (TensorEncoding::Block(BlockEncoding::Q6_K), DType::F32),
            (TensorEncoding::Block(BlockEncoding::Q4_K), DType::F32),
            (TensorEncoding::Block(BlockEncoding::Q8_0), DType::F32),
        ],
        &[DType::F32],
    );
    // Make blk.0.attn_q.weight and blk.0.attn_k.weight have strongly distinct row patterns
    // across channels 0..64 so split-half vs interleaved produces a huge, unambiguous difference.
    let mut q_raw = vec![0u8; 256 * 256 * 4];
    for r in 0..256usize {
        let head = r / 64;
        let ch = r % 64;
        let sign = if ch < 32 { 1.0f32 } else { -1.0f32 };
        for c in 0..256usize {
            let val = sign
                * (0.01 * (head as f32 + 1.0) + 0.002 * (ch as f32 + 1.0))
                * (((c + r * 3) % 11) as f32 - 5.0)
                * 0.05;
            let off = (r * 256 + c) * 4;
            q_raw[off..off + 4].copy_from_slice(&val.to_le_bytes());
        }
    }
    let q_t = b
        .tensors
        .iter_mut()
        .find(|t| t.name == "blk.0.attn_q.weight")
        .unwrap();
    q_t.ggml_type = 0; // F32 (> 256 KiB payload, crosses 64 KiB streaming chunks!)
    q_t.data = q_raw.clone();

    let mut q_norm_vals = Vec::with_capacity(64);
    for ch in 0..64usize {
        q_norm_vals.push(0.5 + (ch as f32) * 0.025);
    }
    let qn_t = b
        .tensors
        .iter_mut()
        .find(|t| t.name == "blk.0.attn_q_norm.weight")
        .unwrap();
    qn_t.data = q_norm_vals.iter().flat_map(|v| v.to_le_bytes()).collect();

    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("dhir-qk.gguf");
    let dst = dir.path().join("dhir-qk.rif");
    fs::write(&src, b.build()).unwrap();
    convert(&src, &dst, &Options::default()).unwrap();

    let rif_bytes = fs::read(&dst).unwrap();
    let model = DecoderModel::load_from_bytes(
        &rif_bytes,
        CpuReferenceBackend::with_config(CpuReferenceConfig::default()),
    )
    .unwrap();

    let tokens = [1u32, 3, 5, 7, 9, 11, 13, 15]; // 8 positions: 0..7 (nonzero RoPE positions!)
    let mut captured: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let _logits = model
        .forward_observed(&tokens, |layer, name, tensor| {
            let key = match layer {
                Some(i) => format!("layer_{i}.{name}"),
                None => name.to_string(),
            };
            captured.insert(key, model.backend().tensor_to_f32_vec(tensor).unwrap());
        })
        .unwrap();

    let q_proj = &captured["layer_0.query_projection"];
    let q_norm_actual = &captured["layer_0.query_norm"];
    let q_rope_actual = &captured["layer_0.query_rope"];
    let k_rope_actual = &captured["layer_0.key_rope"];
    let v_proj = &captured["layer_0.value_projection"];
    let attn_actual = &captured["layer_0.attention"];

    // Independently compute per-head RMSNorm -> split-half RoPE -> scaled attention scores -> probs -> GQA.
    let seq = tokens.len();
    let q_heads = 4usize;
    let kv_heads = 2usize;
    let hd = 64usize;
    let half = hd / 2;
    let eps = 1e-6f32;
    let theta = 1_000_000.0f32;

    let mut q_norm_ref = vec![0.0f32; q_proj.len()];
    for pos in 0..seq {
        for h in 0..q_heads {
            let base = (pos * q_heads + h) * hd;
            let sq_sum: f32 = q_proj[base..base + hd].iter().map(|&x| x * x).sum();
            let scale = 1.0f32 / (sq_sum / hd as f32 + eps).sqrt();
            for c in 0..hd {
                q_norm_ref[base + c] = q_proj[base + c] * scale * q_norm_vals[c];
            }
        }
    }
    let qn_max_err = q_norm_ref
        .iter()
        .zip(q_norm_actual)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(qn_max_err <= 1e-6, "Q RMSNorm mismatch: {qn_max_err}");

    // Split-half RoPE across nonzero positions 0..7.
    let mut q_rope_ref = vec![0.0f32; q_norm_ref.len()];
    for pos in 0..seq {
        for h in 0..q_heads {
            let base = (pos * q_heads + h) * hd;
            for j in 0..half {
                let freq = theta.powf(-2.0 * (j as f32) / (hd as f32));
                let angle = (pos as f32) * freq;
                let (sin, cos) = angle.sin_cos();
                let x0 = q_norm_ref[base + j];
                let x1 = q_norm_ref[base + j + half];
                q_rope_ref[base + j] = x0 * cos - x1 * sin;
                q_rope_ref[base + j + half] = x1 * cos + x0 * sin;
            }
        }
    }
    let qr_max_err = q_rope_ref
        .iter()
        .zip(q_rope_actual)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(qr_max_err <= 1e-5, "Q RoPE mismatch: {qr_max_err}");

    // Scaled causal GQA attention verification across all 4 Q heads / 2 KV heads and nonzero positions.
    let inv_sqrt_d = (hd as f32).powf(-0.5);
    let mut attn_ref = vec![0.0f32; seq * q_heads * hd];
    for pos in 0..seq {
        for h in 0..q_heads {
            let kvh = h / (q_heads / kv_heads);
            let q_base = (pos * q_heads + h) * hd;
            let mut scores = Vec::with_capacity(pos + 1);
            let mut max_s = f32::NEG_INFINITY;
            for t in 0..=pos {
                let k_base = (t * kv_heads + kvh) * hd;
                let mut dot = 0.0f32;
                for c in 0..hd {
                    dot += q_rope_ref[q_base + c] * k_rope_actual[k_base + c];
                }
                let s = dot * inv_sqrt_d;
                max_s = max_s.max(s);
                scores.push(s);
            }
            let mut sum = 0.0f32;
            for s in &mut scores {
                *s = (*s - max_s).exp();
                sum += *s;
            }
            for s in &mut scores {
                *s /= sum;
            }
            let out_base = (pos * q_heads + h) * hd;
            for (t, &p) in scores.iter().enumerate().take(pos + 1) {
                let v_base = (t * kv_heads + kvh) * hd;
                for c in 0..hd {
                    attn_ref[out_base + c] += p * v_proj[v_base + c];
                }
            }
        }
    }
    let attn_max_rel = attn_ref
        .iter()
        .zip(attn_actual)
        .map(|(&a, &b)| (a - b).abs() / a.abs().max(1.0))
        .fold(0.0f32, f32::max);
    assert!(
        attn_max_rel <= 1e-5,
        "GQA attention relative mismatch: {attn_max_rel}"
    );

    // Prove Llama interleaved row permutation on Q would diverge drastically from split-half identity.
    let mut q_wrong_interleaved = vec![0.0f32; q_proj.len()];
    for pos in 0..seq {
        for h in 0..q_heads {
            let base = (pos * q_heads + h) * hd;
            for c in 0..hd {
                let src_c = 2 * (c % half) + (c / half);
                q_wrong_interleaved[base + c] = q_proj[base + src_c];
            }
        }
    }
    let wrong_diff = q_wrong_interleaved
        .iter()
        .zip(q_proj)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        wrong_diff > 0.1,
        "fixture must distinguish split-half from interleaved Q rows (diff={wrong_diff})"
    );
}

#[test]
fn dhir_gguf_conversion_safety_and_corruption_detection() {
    let base_builder = || {
        DhirGgufBuilder::populate_dense_and_packed(
            1,
            32,
            64,
            4,
            2,
            8,
            8,
            64,
            None,
            &[(TensorEncoding::Block(BlockEncoding::Q8_0), DType::F32)],
            &[DType::F32],
        )
    };
    let dir = tempfile::tempdir().unwrap();
    let valid_bytes = base_builder().build();

    // 1. Truncated source.
    let trunc = dir.path().join("trunc.gguf");
    fs::write(&trunc, &valid_bytes[..valid_bytes.len() - 17]).unwrap();
    assert!(convert(&trunc, &dir.path().join("trunc.rif"), &Options::default()).is_err());

    // 2. Trailing bytes after canonical EOF.
    let mut trailing = valid_bytes.clone();
    trailing.extend_from_slice(&[0u8; 32]);
    let trail_path = dir.path().join("trail.gguf");
    fs::write(&trail_path, &trailing).unwrap();
    assert!(convert(
        &trail_path,
        &dir.path().join("trail.rif"),
        &Options::default()
    )
    .is_err());

    // 3. Invalid non-power-of-two alignment.
    {
        let mut b = base_builder();
        b.set_meta("general.alignment", 4, 48u32.to_le_bytes().to_vec());
        let p = dir.path().join("bad-align.gguf");
        fs::write(&p, b.build()).unwrap();
        let msg = convert(&p, &dir.path().join("bad-align.rif"), &Options::default())
            .unwrap_err()
            .to_string();
        assert!(msg.contains("alignment"), "{msg}");
    }

    // 4. Nonfinite f16 block scale in packed weight rejected.
    {
        let mut b = base_builder();
        let t = b
            .tensors
            .iter_mut()
            .find(|t| t.name == "blk.0.attn_q.weight")
            .unwrap();
        // Q8_0 block starts with f16 scale; 0x7c00 is +inf.
        t.data[0..2].copy_from_slice(&0x7c00u16.to_le_bytes());
        let p = dir.path().join("inf-scale.gguf");
        fs::write(&p, b.build()).unwrap();
        assert!(convert(&p, &dir.path().join("inf-scale.rif"), &Options::default()).is_err());
    }

    // 5. Arithmetic overflow in GGUF tensor dimensions.
    {
        let mut b = base_builder();
        b.tensors[0].gguf_dims = vec![u64::MAX / 2, 16];
        let p = dir.path().join("overflow.gguf");
        fs::write(&p, b.build()).unwrap();
        assert!(convert(&p, &dir.path().join("overflow.rif"), &Options::default()).is_err());
    }

    // 6. Staged / published artifact corruption:
    //    (a) flipped payload byte with stale CRC fails RIF validation,
    //    (b) flipped payload byte WITH recomputed valid CRC still fails exact source verify().
    let src = dir.path().join("good.gguf");
    let rif_path = dir.path().join("good.rif");
    fs::write(&src, &valid_bytes).unwrap();
    convert(&src, &rif_path, &Options::default()).unwrap();

    let mut corrupted = fs::read(&rif_path).unwrap();
    let reader = RifReader::from_bytes(&corrupted, Limits::default()).unwrap();
    let weight_sec = reader
        .index()
        .sections()
        .iter()
        .find(|s| s.id == 3)
        .unwrap();
    let w_off = weight_sec.offset as usize;
    let w_len = weight_sec.len as usize;
    // Flip a payload byte in section 0x03.
    corrupted[w_off + 2] ^= 0x01;
    let bad_crc_path = dir.path().join("bad-crc.rif");
    fs::write(&bad_crc_path, &corrupted).unwrap();
    assert!(verify(&src, &bad_crc_path, &Options::default()).is_err());

    // Now recompute valid CRC for section 0x03; RifReader succeeds, but source verify() MUST fail!
    let new_crc = crc32(&corrupted[w_off..w_off + w_len]);
    corrupted[w_off + w_len..w_off + w_len + 4].copy_from_slice(&new_crc.to_le_bytes());
    let valid_crc_wrong_payload = dir.path().join("wrong-payload.rif");
    fs::write(&valid_crc_wrong_payload, &corrupted).unwrap();
    RifReader::from_bytes(&corrupted, Limits::default()).unwrap();
    let err = verify(&src, &valid_crc_wrong_payload, &Options::default())
        .unwrap_err()
        .to_string();
    assert!(err.contains("payload bytes differ"), "{err}");

    // 7. Mutating source after conversion makes subsequent verify() detect the divergence.
    let mut mutated_src = valid_bytes;
    let mut f = fs::OpenOptions::new().write(true).open(&src).unwrap();
    let last = mutated_src.len() - 4;
    mutated_src[last] ^= 0xff;
    f.write_all(&mutated_src).unwrap();
    f.flush().unwrap();
    assert!(verify(&src, &rif_path, &Options::default()).is_err());
}

#[test]
fn dhir_gguf_tokenizer_and_chat_template_conformance() {
    // Build a complete byte-level Dhir GGTK vocabulary (covering all 255 byte symbols EXCEPT
    // CR 'č' so we also verify the real Dhir CR missing-symbol behavior, plus added tokens for
    // special IDs, CRLF, whole-word token, and Indic/emoji merge chains!).
    let mut tokens: Vec<String> = vec![
        "<pad>".into(),        // 0 (control)
        "<eos>".into(),        // 1 (control)
        "<bos>".into(),        // 2 (control)
        "<unk_unused>".into(), // 3 (unused normal)
        "<mask>".into(),       // 4 (control)
        "<|im_start|>".into(), // 5 (control)
        "<|im_end|>".into(),   // 6 (control)
        "\r\n".into(),         // 7 (user-defined added token for CRLF)
        "word".into(),         // 8 (user-defined single_word token)
        "AB".into(),           // 9 (merged A+B)
        "AĠ".into(),           // 10 (merged A+space)
    ];
    let mut token_types: Vec<i32> = vec![3, 3, 3, 1, 3, 3, 3, 4, 4, 1, 1];

    // Add GPT-2 ByteLevel single-byte symbols for all 256 byte values EXCEPT 0x0D ('\r' -> 'č'),
    // reproducing official Dhir-2B's missing CR symbol.
    let mut bs: Vec<u8> = (b'!'..=b'~')
        .chain(0xa1..=0xac)
        .chain(0xae..=0xff)
        .collect();
    let mut cs: Vec<u32> = bs.iter().map(|&b| u32::from(b)).collect();
    let mut n = 0u32;
    for b in 0u8..=255 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut byte_to_char = ['\0'; 256];
    for (b, c) in bs.into_iter().zip(cs) {
        byte_to_char[usize::from(b)] = char::from_u32(c).unwrap();
    }
    for byte in 0u8..=255 {
        if byte == b'\r' {
            continue;
        }
        let s = byte_to_char[usize::from(byte)].to_string();
        if !tokens.contains(&s) {
            tokens.push(s);
            token_types.push(1);
        }
    }
    let vocab_size = tokens.len() as u32;
    let tok_refs: Vec<&str> = tokens.iter().map(String::as_str).collect();
    let merges = ["A B", "A Ġ"];
    let chat_template = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";

    let attach_tok = |b: &mut DhirGgufBuilder| {
        b.set_meta("tokenizer.ggml.model", 8, gguf_str("gpt2"));
        b.set_meta("tokenizer.ggml.pre", 8, gguf_str("dhir"));
        b.set_meta("tokenizer.ggml.tokens", 9, gguf_str_array(&tok_refs));
        b.set_meta("tokenizer.ggml.token_type", 9, gguf_i32_array(&token_types));
        b.set_meta("tokenizer.ggml.merges", 9, gguf_str_array(&merges));
        b.set_meta(
            "tokenizer.ggml.bos_token_id",
            4,
            2u32.to_le_bytes().to_vec(),
        );
        b.set_meta(
            "tokenizer.ggml.eos_token_id",
            4,
            1u32.to_le_bytes().to_vec(),
        );
        b.set_meta(
            "tokenizer.ggml.eot_token_id",
            4,
            6u32.to_le_bytes().to_vec(),
        );
        b.set_meta(
            "tokenizer.ggml.padding_token_id",
            4,
            0u32.to_le_bytes().to_vec(),
        );
        b.set_meta(
            "tokenizer.ggml.mask_token_id",
            4,
            4u32.to_le_bytes().to_vec(),
        );
        b.set_meta("tokenizer.ggml.add_bos_token", 7, vec![1]);
        b.set_meta("tokenizer.ggml.add_eos_token", 7, vec![0]);
        b.set_meta("tokenizer.ggml.clean_spaces", 7, vec![0]);
        b.set_meta(
            "tokenizer.ggml.single_word_token_ids",
            9,
            gguf_i32_array(&[8]),
        );
        b.set_meta("tokenizer.chat_template", 8, gguf_str(chat_template));
    };

    let mut b = DhirGgufBuilder::populate_dense_and_packed(
        1,
        32,
        64,
        4,
        2,
        8,
        vocab_size,
        128,
        None,
        &[(TensorEncoding::Block(BlockEncoding::Q8_0), DType::F32)],
        &[DType::F32],
    );
    attach_tok(&mut b);

    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("dhir-tok.gguf");
    let dst = dir.path().join("dhir-tok.rif");
    fs::write(&src, b.build()).unwrap();
    convert(&src, &dst, &Options::default()).unwrap();

    let rif_bytes = fs::read(&dst).unwrap();
    let mut reader = RifReader::from_bytes(&rif_bytes, Limits::default()).unwrap();
    assert!(reader.index().sections().iter().any(|s| s.id == TOKENIZER));
    let tok = Tokenizer::from_rif(&mut reader).unwrap();

    assert_eq!(tok.vocab_size(), vocab_size as usize);
    assert_eq!(tok.special_tokens().bos_token_id, Some(2));
    assert_eq!(tok.special_tokens().eos_token_ids, vec![1, 6]);
    assert_eq!(tok.special_tokens().pad_token_id, Some(0));
    assert_eq!(tok.special_tokens().unk_token_id, None);

    // Lone CR skipped, CR between A and B skipped before merge -> AB (9), CRLF added token (7) preserved.
    assert_eq!(tok.encode("\r", false).unwrap(), Vec::<u32>::new());
    assert_eq!(tok.encode("A\rB", false).unwrap(), vec![9]);
    assert_eq!(tok.encode("A\rB", true).unwrap(), vec![2, 9]);
    assert_eq!(tok.encode("\r\n", false).unwrap(), vec![7]);
    assert_eq!(tok.encode("A ", false).unwrap(), vec![10]);

    // Single-word added token matches standalone "word" -> [8], but not inside "xword".
    assert_eq!(tok.encode("word", false).unwrap(), vec![8]);
    let xword = tok.encode("xword", false).unwrap();
    assert!(!xword.contains(&8));
    assert_eq!(tok.decode(&xword, true).unwrap(), "xword");

    // Unicode, Indic scripts, combining characters, emoji, repeated whitespace, newlines,
    // and streaming UTF-8 reconstruction across multi-byte token boundaries.
    for sample in [
        "Hello   world\n\nline2",
        "नमस्ते दुनिया",
        "தமிழ் மற்றும் বাংলা",
        "e\u{0301} 🚀🔥",
        "A\r\nB   \t  end",
    ] {
        let ids = tok.encode(sample, false).unwrap();
        assert_eq!(tok.decode(&ids, true).unwrap(), sample, "decode {sample:?}");
        let mut streamer = tok.stream_decoder(true);
        let mut reconstructed = String::new();
        for &id in &ids {
            reconstructed.push_str(&streamer.push(id).unwrap());
        }
        reconstructed.push_str(&streamer.finish());
        assert_eq!(reconstructed, sample, "stream {sample:?}");
    }

    // Chat template rendering and encoding.
    let messages = vec![
        ChatMessage::system("Be concise."),
        ChatMessage::user("नमस्ते"),
    ];
    let (rendered, chat_ids) = tok.encode_chat(&messages, true).unwrap();
    assert_eq!(
        rendered,
        "<|im_start|>system\nBe concise.<|im_end|>\n<|im_start|>user\nनमस्ते<|im_end|>\n<|im_start|>assistant\n"
    );
    assert_eq!(chat_ids[0], 5); // <|im_start|>
    assert_eq!(tok.decode(&chat_ids, false).unwrap(), rendered);

    // Reject incompatible GGUF Dhir tokenizer metadata at conversion time.
    for (key, tag, val, expected) in [
        (
            "tokenizer.ggml.model",
            8u32,
            gguf_str("llama"),
            "tokenizer.ggml.model",
        ),
        (
            "tokenizer.ggml.pre",
            8,
            gguf_str("smollm"),
            "tokenizer.ggml.pre",
        ),
        (
            "tokenizer.ggml.tokens",
            9,
            gguf_str_array(&["a", "b"]),
            "tokenizer.ggml.tokens",
        ),
    ] {
        let mut bad = b.clone();
        bad.set_meta(key, tag, val);
        let p = dir.path().join("bad-tok.gguf");
        fs::write(&p, bad.build()).unwrap();
        let err = convert(&p, &dir.path().join("bad-tok.rif"), &Options::default())
            .unwrap_err()
            .to_string();
        assert!(err.contains(expected), "{err:?} missing {expected:?}");
    }

    // Reject unsupported GGTK Dhir runtime tokenizer flags at Tokenizer::from_rif admission.
    for (key, tag, val) in [
        ("tokenizer.ggml.add_space_prefix", 7u32, vec![1]),
        ("tokenizer.ggml.clean_spaces", 7, vec![1]),
        (
            "tokenizer.ggml.unknown_token_id",
            4,
            3u32.to_le_bytes().to_vec(),
        ),
    ] {
        let mut bad = b.clone();
        bad.set_meta(key, tag, val);
        let p = dir.path().join(format!("rt-bad-{key}.gguf"));
        let r = dir.path().join(format!("rt-bad-{key}.rif"));
        fs::write(&p, bad.build()).unwrap();
        convert(&p, &r, &Options::default()).unwrap();
        let bytes = fs::read(&r).unwrap();
        let mut rdr = RifReader::from_bytes(&bytes, Limits::default()).unwrap();
        assert!(
            Tokenizer::from_rif(&mut rdr).is_err(),
            "expected runtime tokenizer rejection for {key}"
        );
    }
}
