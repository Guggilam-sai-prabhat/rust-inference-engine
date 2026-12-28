//! Runtime Milestone 5D.2 conformance tests: native execution of GGUF-converted
//! dense Dhir RIF 1.1 artifacts across scalar reference, ExactFp32Simd,
//! multithreading, grouped projections, head-major KV cache, tiled attention,
//! KV rollback/isolation/budgets, and end-to-end streaming generation.
#![forbid(unsafe_code)]

use engine_backend::{Backend, BlockEncoding, KvCache, KvCacheConfig, SequenceId};
use engine_backend_cpu::{
    CpuAttentionAlgorithm, CpuBackend, CpuBackendConfig, CpuExecutionMode, CpuKvCacheLayout,
    CpuReferenceBackend, CpuReferenceConfig,
};
use engine_format::checkpoint::{convert, Options};
use engine_format::reference::decode_block;
use engine_format::{
    write, BlockFieldType, DType, Limits, RifReader, SectionInput, TensorEncoding, TensorInput,
    TensorSource,
};
use engine_models::{
    generate, generate_streaming, DecoderModel, GenerationConfig, GenerationExecutionMode,
    PromptInput,
};
use engine_sampler::{SamplingConfig, StopConfig};
use engine_tokenizer::{ChatMessage, Tokenizer};
use std::collections::BTreeMap;
use std::fs;

fn gguf_str(value: &str) -> Vec<u8> {
    let mut out = (value.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(value.as_bytes());
    out
}

fn gguf_str_array(values: &[&str]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&8u32.to_le_bytes());
    out.extend_from_slice(&(values.len() as u64).to_le_bytes());
    for v in values {
        out.extend_from_slice(&gguf_str(v));
    }
    out
}

fn gguf_i32_array(values: &[i32]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&5u32.to_le_bytes());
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
        (TensorEncoding::Block(BlockEncoding::Q5_0), _) => 6,
        (TensorEncoding::Block(BlockEncoding::Q8_0), _) => 8,
        (TensorEncoding::Block(BlockEncoding::Q4_K), _) => 12,
        (TensorEncoding::Block(BlockEncoding::Q6_K), _) => 14,
        other => panic!("unsupported test encoding {other:?}"),
    }
}

fn make_norm_f32(len: usize, seed: u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(len * 4);
    for i in 0..len {
        let v = 0.8 + (((i.wrapping_mul(13) + seed as usize * 7) % 61) as f32) * 0.007;
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn make_packed(enc: BlockEncoding, rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    let spec = enc.spec();
    assert_eq!(cols % spec.elements, 0);
    let blocks_per_row = cols / spec.elements;
    let mut out = vec![0u8; rows * blocks_per_row * spec.bytes];
    const SCALES: &[u16] = &[0x0800, 0x8800, 0x0c00, 0x8c00, 0x1000, 0x9000];
    for r in 0..rows {
        for b in 0..blocks_per_row {
            let idx = r * blocks_per_row + b;
            let slice = &mut out[idx * spec.bytes..(idx + 1) * spec.bytes];
            let mut st = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add((r as u64).wrapping_mul(1442695040888963407))
                .wrapping_add((b as u64).wrapping_mul(2685821657736338717))
                .wrapping_add(u64::from(enc.id()));
            for byte in slice.iter_mut() {
                st ^= st >> 12;
                st ^= st << 25;
                st ^= st >> 27;
                *byte = (st.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 56) as u8;
            }
            for field in spec.fields {
                if field.field_type == BlockFieldType::F16 {
                    let s = SCALES[(r + b + seed as usize + field.offset) % SCALES.len()];
                    slice[field.offset..field.offset + 2].copy_from_slice(&s.to_le_bytes());
                }
            }
        }
    }
    out
}

/// Build a 2-layer mixed-quantized Dhir GGUF (matching Dhir-2B's Q4_K/Q6_K/F32
/// recipe plus Q8_0/Q5_0/Q4_0 coverage and full ByteLevel Dhir tokenizer) and
/// convert it through the native RIF 1.1 converter.
fn build_converted_dhir_rif(tied: bool, q_norm_scale_override: Option<f32>) -> Vec<u8> {
    let layers = 2u32;
    let hidden = 256u32;
    let inter = 512u32;
    let q_heads = 4u32;
    let kv_heads = 2u32;
    let head_dim = 64u32;
    let context = 512u32;

    // Build byte-level vocabulary with special tokens (0..=6) + 255 byte symbols (skip CR).
    let mut tokens: Vec<String> = vec![
        "<pad>".into(),
        "<eos>".into(),
        "<bos>".into(),
        "<unused>".into(),
        "<mask>".into(),
        "<|im_start|>".into(),
        "<|im_end|>".into(),
    ];
    let mut token_types = vec![3i32, 3, 3, 1, 3, 3, 3];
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
    let mut map = ['\0'; 256];
    for (b, c) in bs.into_iter().zip(cs) {
        map[usize::from(b)] = char::from_u32(c).unwrap();
    }
    for b in 0u8..=255 {
        if b == b'\r' {
            continue;
        }
        let s = map[usize::from(b)].to_string();
        if !tokens.contains(&s) {
            tokens.push(s);
            token_types.push(1);
        }
    }
    let vocab = tokens.len() as u32;
    let tok_refs: Vec<&str> = tokens.iter().map(String::as_str).collect();
    let chat_tmpl = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";

    let mut metadata: Vec<(String, u32, Vec<u8>)> = vec![
        ("general.architecture".into(), 8, gguf_str("dhir")),
        (
            "general.quantization_version".into(),
            4,
            2u32.to_le_bytes().to_vec(),
        ),
        ("dhir.block_count".into(), 4, layers.to_le_bytes().to_vec()),
        (
            "dhir.context_length".into(),
            4,
            context.to_le_bytes().to_vec(),
        ),
        (
            "dhir.embedding_length".into(),
            4,
            hidden.to_le_bytes().to_vec(),
        ),
        (
            "dhir.feed_forward_length".into(),
            4,
            inter.to_le_bytes().to_vec(),
        ),
        (
            "dhir.attention.head_count".into(),
            4,
            q_heads.to_le_bytes().to_vec(),
        ),
        (
            "dhir.attention.head_count_kv".into(),
            4,
            kv_heads.to_le_bytes().to_vec(),
        ),
        (
            "dhir.attention.key_length".into(),
            4,
            head_dim.to_le_bytes().to_vec(),
        ),
        (
            "dhir.attention.value_length".into(),
            4,
            head_dim.to_le_bytes().to_vec(),
        ),
        (
            "dhir.rope.freq_base".into(),
            6,
            1_000_000.0f32.to_le_bytes().to_vec(),
        ),
        (
            "dhir.attention.layer_norm_rms_epsilon".into(),
            6,
            1e-6f32.to_le_bytes().to_vec(),
        ),
        ("tokenizer.ggml.model".into(), 8, gguf_str("gpt2")),
        ("tokenizer.ggml.pre".into(), 8, gguf_str("dhir")),
        ("tokenizer.ggml.tokens".into(), 9, gguf_str_array(&tok_refs)),
        (
            "tokenizer.ggml.token_type".into(),
            9,
            gguf_i32_array(&token_types),
        ),
        ("tokenizer.ggml.merges".into(), 9, gguf_str_array(&[])),
        (
            "tokenizer.ggml.bos_token_id".into(),
            4,
            2u32.to_le_bytes().to_vec(),
        ),
        (
            "tokenizer.ggml.eos_token_id".into(),
            4,
            1u32.to_le_bytes().to_vec(),
        ),
        (
            "tokenizer.ggml.eot_token_id".into(),
            4,
            6u32.to_le_bytes().to_vec(),
        ),
        (
            "tokenizer.ggml.padding_token_id".into(),
            4,
            0u32.to_le_bytes().to_vec(),
        ),
        ("tokenizer.ggml.add_bos_token".into(), 7, vec![1]),
        ("tokenizer.ggml.add_eos_token".into(), 7, vec![0]),
        ("tokenizer.ggml.clean_spaces".into(), 7, vec![0]),
        ("tokenizer.chat_template".into(), 8, gguf_str(chat_tmpl)),
    ];
    let _ = &mut metadata;

    let h = u64::from(hidden);
    let i = u64::from(inter);
    let q = u64::from(q_heads * head_dim);
    let k = u64::from(kv_heads * head_dim);
    let d = u64::from(head_dim);
    let v = u64::from(vocab);

    let mut tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
    tensors.push((
        "token_embd.weight".into(),
        vec![h, v],
        ggml_type_for(TensorEncoding::Block(BlockEncoding::Q6_K), DType::F32),
        make_packed(BlockEncoding::Q6_K, v as usize, h as usize, 1),
    ));
    if !tied {
        tensors.push((
            "output.weight".into(),
            vec![h, v],
            ggml_type_for(TensorEncoding::Block(BlockEncoding::Q8_0), DType::F32),
            make_packed(BlockEncoding::Q8_0, v as usize, h as usize, 77),
        ));
    }
    tensors.push((
        "output_norm.weight".into(),
        vec![h],
        0,
        make_norm_f32(h as usize, 2),
    ));

    let layer_specs = [
        (
            BlockEncoding::Q4_K,
            BlockEncoding::Q4_K,
            BlockEncoding::Q6_K,
            BlockEncoding::Q4_K,
            BlockEncoding::Q4_K,
            BlockEncoding::Q4_K,
            BlockEncoding::Q6_K,
        ),
        (
            BlockEncoding::Q8_0,
            BlockEncoding::Q5_0,
            BlockEncoding::Q4_0,
            BlockEncoding::Q8_0,
            BlockEncoding::Q4_K,
            BlockEncoding::Q8_0,
            BlockEncoding::Q4_K,
        ),
    ];
    for (layer, &(eq, ek, ev, eo, eg, eu, ed)) in layer_specs.iter().enumerate() {
        let base = (layer as u64 + 1) * 100;
        tensors.push((
            format!("blk.{layer}.attn_norm.weight"),
            vec![h],
            0,
            make_norm_f32(h as usize, base + 1),
        ));
        tensors.push((
            format!("blk.{layer}.attn_q.weight"),
            vec![h, q],
            ggml_type_for(TensorEncoding::Block(eq), DType::F32),
            make_packed(eq, q as usize, h as usize, base + 2),
        ));
        tensors.push((
            format!("blk.{layer}.attn_k.weight"),
            vec![h, k],
            ggml_type_for(TensorEncoding::Block(ek), DType::F32),
            make_packed(ek, k as usize, h as usize, base + 3),
        ));
        tensors.push((
            format!("blk.{layer}.attn_v.weight"),
            vec![h, k],
            ggml_type_for(TensorEncoding::Block(ev), DType::F32),
            make_packed(ev, k as usize, h as usize, base + 4),
        ));
        let qn_data = match q_norm_scale_override {
            Some(scale) => vec![scale; d as usize]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
            None => make_norm_f32(d as usize, base + 5),
        };
        tensors.push((
            format!("blk.{layer}.attn_q_norm.weight"),
            vec![d],
            0,
            qn_data,
        ));
        tensors.push((
            format!("blk.{layer}.attn_k_norm.weight"),
            vec![d],
            0,
            make_norm_f32(d as usize, base + 6),
        ));
        tensors.push((
            format!("blk.{layer}.attn_output.weight"),
            vec![q, h],
            ggml_type_for(TensorEncoding::Block(eo), DType::F32),
            make_packed(eo, h as usize, q as usize, base + 7),
        ));
        tensors.push((
            format!("blk.{layer}.ffn_norm.weight"),
            vec![h],
            0,
            make_norm_f32(h as usize, base + 8),
        ));
        tensors.push((
            format!("blk.{layer}.ffn_gate.weight"),
            vec![h, i],
            ggml_type_for(TensorEncoding::Block(eg), DType::F32),
            make_packed(eg, i as usize, h as usize, base + 9),
        ));
        tensors.push((
            format!("blk.{layer}.ffn_up.weight"),
            vec![h, i],
            ggml_type_for(TensorEncoding::Block(eu), DType::F32),
            make_packed(eu, i as usize, h as usize, base + 10),
        ));
        tensors.push((
            format!("blk.{layer}.ffn_down.weight"),
            vec![i, h],
            ggml_type_for(TensorEncoding::Block(ed), DType::F32),
            make_packed(ed, h as usize, i as usize, base + 11),
        ));
    }

    let align = |size: usize| size.next_multiple_of(32);
    let mut gguf = b"GGUF\x03\0\0\0".to_vec();
    gguf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    gguf.extend_from_slice(&(metadata.len() as u64).to_le_bytes());
    for (k, tag, val) in &metadata {
        gguf.extend_from_slice(&gguf_str(k));
        gguf.extend_from_slice(&tag.to_le_bytes());
        gguf.extend_from_slice(val);
    }
    let mut weights = Vec::new();
    for (name, dims, ty, data) in &tensors {
        gguf.extend_from_slice(&gguf_str(name));
        gguf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for dim in dims {
            gguf.extend_from_slice(&dim.to_le_bytes());
        }
        gguf.extend_from_slice(&ty.to_le_bytes());
        gguf.extend_from_slice(&(weights.len() as u64).to_le_bytes());
        weights.extend_from_slice(data);
        weights.resize(align(weights.len()), 0);
    }
    gguf.resize(align(gguf.len()), 0);
    gguf.extend_from_slice(&weights);

    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("dhir.gguf");
    let dst = dir.path().join("dhir.rif");
    fs::write(&src, &gguf).unwrap();
    convert(&src, &dst, &Options::default()).unwrap();
    fs::read(&dst).unwrap()
}

fn dequantize_rif_to_f32(rif_bytes: &[u8]) -> Vec<u8> {
    let mut reader = RifReader::from_bytes(rif_bytes, Limits::default()).unwrap();
    let metadata = reader.index().metadata().clone();
    let opt_ids: Vec<u32> = reader
        .index()
        .sections()
        .iter()
        .filter(|s| s.id >= 0x10)
        .map(|s| s.id)
        .collect();
    let mut extra = Vec::new();
    for id in opt_ids {
        let mut buf = Vec::new();
        reader.copy_section(id, &mut buf).unwrap();
        extra.push((id, buf));
    }
    let mut owned_payloads: BTreeMap<u32, Vec<u8>> = BTreeMap::new();
    let mut specs = Vec::new();
    for t in reader.index().tensors() {
        let enc = t.storage_encoding().unwrap();
        if t.shared_with.is_none() {
            let raw = reader.tensor_bytes(t.id).unwrap();
            let decoded = match enc {
                TensorEncoding::Raw => raw.to_vec(),
                TensorEncoding::Block(blk) => {
                    let bspec = blk.spec();
                    let n_blocks = raw.len() / bspec.bytes;
                    let mut out = Vec::with_capacity(n_blocks * bspec.elements * 4);
                    let mut tmp = vec![0.0f32; bspec.elements];
                    for b in 0..n_blocks {
                        decode_block(blk, &raw[b * bspec.bytes..(b + 1) * bspec.bytes], &mut tmp)
                            .unwrap();
                        for v in &tmp {
                            out.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                    out
                }
            };
            owned_payloads.insert(t.id, decoded);
        }
        let dtype = match enc {
            TensorEncoding::Raw => t.dtype,
            TensorEncoding::Block(_) => DType::F32,
        };
        specs.push((t.id, t.name.clone(), dtype, t.shape.clone(), t.shared_with));
    }
    let mut slices: Vec<(u32, &[u8])> = owned_payloads
        .iter()
        .map(|(&id, v)| (id, v.as_slice()))
        .collect();
    let mut slice_map: BTreeMap<u32, usize> = BTreeMap::new();
    for (idx, &(id, _)) in slices.iter().enumerate() {
        slice_map.insert(id, idx);
    }
    let mut out_bytes = Vec::new();
    // Build TensorInput list borrowing directly from owned_payloads.
    let mut readers: Vec<Option<&[u8]>> = specs
        .iter()
        .map(|(id, _, _, _, shared)| shared.is_none().then(|| owned_payloads[id].as_slice()))
        .collect();
    let mut t_inputs: Vec<TensorInput<'_>> = specs
        .iter()
        .zip(readers.iter_mut())
        .map(|((id, name, dtype, shape, shared), rdr)| TensorInput {
            id: *id,
            name,
            dtype: *dtype,
            shape,
            encoding: TensorEncoding::Raw,
            source: match (shared, rdr) {
                (Some(owner), _) => TensorSource::Shared(*owner),
                (None, Some(slice)) => TensorSource::Data(slice),
                _ => unreachable!(),
            },
        })
        .collect();
    let mut sec_slices: Vec<(u32, &[u8])> =
        extra.iter().map(|(id, b)| (*id, b.as_slice())).collect();
    let mut s_inputs: Vec<SectionInput<'_>> = sec_slices
        .iter_mut()
        .map(|(id, s)| SectionInput {
            id: *id,
            len: s.len() as u64,
            source: s,
        })
        .collect();
    let _ = (&mut slices, &slice_map);
    write(
        &mut out_bytes,
        &metadata,
        &mut t_inputs,
        &mut s_inputs,
        Limits::default(),
    )
    .unwrap();
    out_bytes
}

fn max_abs_and_cos(a: &[f32], b: &[f32]) -> (f64, f64) {
    assert_eq!(a.len(), b.len());
    let mut max_abs = 0.0f64;
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        let fx = f64::from(x);
        let fy = f64::from(y);
        max_abs = max_abs.max((fx - fy).abs());
        dot += fx * fy;
        na += fx * fx;
        nb += fy * fy;
    }
    let cos = if na > 0.0 && nb > 0.0 {
        dot / (na.sqrt() * nb.sqrt())
    } else {
        1.0
    };
    (max_abs, cos)
}

#[test]
fn dhir_gguf_packed_matches_independently_decoded_fp32_reference_bit_for_bit() {
    for tied in [true, false] {
        let quant_rif = build_converted_dhir_rif(tied, None);
        let dense_rif = dequantize_rif_to_f32(&quant_rif);

        let q_model = DecoderModel::load_from_bytes(
            &quant_rif,
            CpuReferenceBackend::with_config(CpuReferenceConfig::default()),
        )
        .unwrap();
        let d_model = DecoderModel::load_from_bytes(
            &dense_rif,
            CpuReferenceBackend::with_config(CpuReferenceConfig::default()),
        )
        .unwrap();

        assert_eq!(
            q_model.token_embedding().ptr_eq(q_model.output_weight()),
            tied
        );
        assert_eq!(q_model.unique_owner_count(), if tied { 24 } else { 25 });
        assert!(q_model.quantized_weight_bytes() > 0);
        assert!(q_model.unique_weight_bytes() < d_model.unique_weight_bytes());

        let prompt = [2u32, 10, 20, 30, 40, 50, 60, 70];
        let q_uncached = q_model.forward_logits(&prompt).unwrap();
        let d_uncached = d_model.forward_logits(&prompt).unwrap();
        assert!(
            q_uncached
                .iter()
                .zip(&d_uncached)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "uncached packed vs independently decoded FP32 must match bit-for-bit (tied={tied})"
        );

        // Cached prefill + incremental decode matches both uncached AND dense FP32 bit-for-bit.
        let mut q_cache = q_model
            .create_kv_cache(Some(32), KvCacheConfig::default())
            .unwrap();
        let mut d_cache = d_model
            .create_kv_cache(Some(32), KvCacheConfig::default())
            .unwrap();
        let q_pre = q_model.prefill(&prompt[..5], &mut q_cache).unwrap();
        let d_pre = d_model.prefill(&prompt[..5], &mut d_cache).unwrap();
        assert!(q_pre
            .iter()
            .zip(&d_pre)
            .all(|(a, b)| a.to_bits() == b.to_bits()));

        let mut last_q = q_pre;
        for &tok in &prompt[5..] {
            last_q = q_model.decode_token(tok, &mut q_cache).unwrap();
            let last_d = d_model.decode_token(tok, &mut d_cache).unwrap();
            assert!(last_q
                .iter()
                .zip(&last_d)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
        }
        let vocab = q_model.config().vocab_size;
        let uncached_last = &q_uncached[(prompt.len() - 1) * vocab..];
        assert!(last_q
            .iter()
            .zip(uncached_last)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
    }
}

#[test]
fn dhir_gguf_qk_rmsnorm_actively_governs_forward_outputs() {
    let rif_default = build_converted_dhir_rif(true, None);
    let rif_scaled = build_converted_dhir_rif(true, Some(3.5));

    let m1 = DecoderModel::load_from_bytes(
        &rif_default,
        CpuReferenceBackend::with_config(CpuReferenceConfig::default()),
    )
    .unwrap();
    let m2 = DecoderModel::load_from_bytes(
        &rif_scaled,
        CpuReferenceBackend::with_config(CpuReferenceConfig::default()),
    )
    .unwrap();

    let prompt = [2u32, 15, 25, 35, 45, 55];
    let mut obs1 = BTreeMap::new();
    let mut obs2 = BTreeMap::new();
    let l1 = m1
        .forward_observed(&prompt, |layer, name, t| {
            let k = layer.map_or_else(|| name.to_string(), |i| format!("layer_{i}.{name}"));
            obs1.insert(k, m1.backend().tensor_to_f32_vec(t).unwrap());
        })
        .unwrap();
    let l2 = m2
        .forward_observed(&prompt, |layer, name, t| {
            let k = layer.map_or_else(|| name.to_string(), |i| format!("layer_{i}.{name}"));
            obs2.insert(k, m2.backend().tensor_to_f32_vec(t).unwrap());
        })
        .unwrap();
    // Layer 0 Q projection is identical before Q norm, but query_norm, query_rope, attention, and logits differ!
    assert_eq!(
        obs1["layer_0.query_projection"],
        obs2["layer_0.query_projection"]
    );
    assert_ne!(obs1["layer_0.query_norm"], obs2["layer_0.query_norm"]);
    assert_ne!(obs1["layer_0.query_rope"], obs2["layer_0.query_rope"]);
    assert_ne!(
        m1.backend().tensor_to_f32_vec(&l1).unwrap(),
        m2.backend().tensor_to_f32_vec(&l2).unwrap()
    );
}

#[test]
fn dhir_gguf_simd_threads_and_grouped_projections_parity() {
    let rif = build_converted_dhir_rif(true, None);
    let prompt: Vec<u32> = (0..24).map(|i| 2 + (i * 7) % 200).collect();

    let scalar = DecoderModel::load_from_bytes(
        &rif,
        CpuReferenceBackend::with_config(CpuReferenceConfig::default()),
    )
    .unwrap();
    let scalar_logits = scalar.forward_logits(&prompt).unwrap();

    // Compare 1T, 2T, 4T, 8T, split(prefill=4, decode=2), and grouped=off against 1T and ScalarReference.
    let mut baseline_1t_pre = None;
    let mut baseline_1t_dec = None;
    for (threads, pre_t, dec_t, grouped) in [
        (1usize, None, None, true),
        (2, None, None, true),
        (4, None, None, true),
        (8, None, None, true),
        (4, Some(4), Some(2), true),
        (4, None, None, false),
    ] {
        let mut cfg = CpuBackendConfig::default()
            .with_mode(CpuExecutionMode::Optimized)
            .with_threads(threads)
            .with_grouped_projections(grouped);
        if let Some(pt) = pre_t {
            cfg = cfg.with_prefill_threads(pt);
        }
        if let Some(dt) = dec_t {
            cfg = cfg.with_decode_threads(dt);
        }
        let model = DecoderModel::load_from_bytes(&rif, CpuBackend::with_config(cfg)).unwrap();
        let mut cache = model
            .create_kv_cache(Some(64), KvCacheConfig::default())
            .unwrap();
        let pre = model.prefill(&prompt[..20], &mut cache).unwrap();
        let mut dec = Vec::new();
        for &tok in &prompt[20..] {
            dec = model.decode_token(tok, &mut cache).unwrap();
        }
        let krep = model.backend().kernel_report();
        assert_eq!(krep.transformed_weight_bytes, 0);
        assert!(model.token_embedding().ptr_eq(model.output_weight()));

        let vocab = model.config().vocab_size;
        let sc_last = &scalar_logits[(prompt.len() - 1) * vocab..];
        let (max_abs, cos) = max_abs_and_cos(&dec, sc_last);
        assert!(
            max_abs <= 1e-4 && cos >= 0.999_999,
            "threads={threads} grouped={grouped}: max_abs={max_abs}, cos={cos}"
        );

        match (&baseline_1t_pre, &baseline_1t_dec) {
            (None, None) => {
                baseline_1t_pre = Some(pre);
                baseline_1t_dec = Some(dec);
            }
            (Some(b_pre), Some(b_dec)) => {
                assert!(
                    pre.iter()
                        .zip(b_pre)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "prefill must be bit-exact across threads={threads} grouped={grouped}"
                );
                assert!(
                    dec.iter()
                        .zip(b_dec)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "decode must be bit-exact across threads={threads} grouped={grouped}"
                );
            }
            _ => unreachable!(),
        }
    }
}

#[test]
fn dhir_gguf_kv_layouts_tiled_attention_and_causal_masking() {
    let rif = build_converted_dhir_rif(true, None);
    // Prompt length 140 activates Auto -> SimdTiled prefill (>= 128)!
    let prompt: Vec<u32> = (0..144).map(|i| 2 + (i * 11) % 220).collect();

    let scalar_model = DecoderModel::load_from_bytes(
        &rif,
        CpuReferenceBackend::with_config(CpuReferenceConfig::default()),
    )
    .unwrap();
    let uncached_last = scalar_model.forward_last_logits(&prompt).unwrap();

    for (layout, algo, tile) in [
        (
            CpuKvCacheLayout::TokenMajor,
            CpuAttentionAlgorithm::ScalarBaseline,
            32,
        ),
        (
            CpuKvCacheLayout::TokenMajor,
            CpuAttentionAlgorithm::SimdStandard,
            32,
        ),
        (
            CpuKvCacheLayout::HeadMajor,
            CpuAttentionAlgorithm::SimdStandard,
            32,
        ),
        (
            CpuKvCacheLayout::HeadMajor,
            CpuAttentionAlgorithm::SimdTiled,
            16,
        ),
        (
            CpuKvCacheLayout::HeadMajor,
            CpuAttentionAlgorithm::SimdTiled,
            32,
        ),
        (
            CpuKvCacheLayout::HeadMajor,
            CpuAttentionAlgorithm::SimdTiled,
            64,
        ),
        (CpuKvCacheLayout::HeadMajor, CpuAttentionAlgorithm::Auto, 32),
    ] {
        let cfg = CpuBackendConfig::default()
            .with_mode(CpuExecutionMode::Optimized)
            .with_threads(4)
            .with_kv_cache_layout(layout)
            .with_attention_algorithm(algo)
            .with_attention_tile_size(tile);
        let model = DecoderModel::load_from_bytes(&rif, CpuBackend::with_config(cfg)).unwrap();
        let mut cache = model
            .create_kv_cache(Some(256), KvCacheConfig::default())
            .unwrap();
        let _ = model.prefill(&prompt[..140], &mut cache).unwrap();
        let mut last = Vec::new();
        for &tok in &prompt[140..] {
            last = model.decode_token(tok, &mut cache).unwrap();
        }
        let (max_abs, cos) = max_abs_and_cos(&last, &uncached_last);
        assert!(
            max_abs <= 1e-4 && cos >= 0.999_999,
            "layout={layout:?} algo={algo:?} tile={tile}: max_abs={max_abs}, cos={cos}"
        );
        if algo == CpuAttentionAlgorithm::SimdTiled {
            assert_eq!(
                model.backend().kernel_report().peak_attention_scratch_bytes,
                0
            );
        }
        // Verify exact logical FP32 KV cache sizing: 2 layers * 2 * kv_heads(2) * head_dim(64) * 4 = 2048 B/tok.
        let stats = cache.memory_stats();
        assert_eq!(stats.seq_len, prompt.len());
        assert_eq!(stats.utilized_bytes, (prompt.len() as u64) * 2048);
        assert_eq!(stats.allocated_bytes, (stats.capacity_tokens as u64) * 2048);
    }

    // Causal masking check: modifying token at position 139 must not change logits at position 50.
    let mut prompt_alt = prompt.clone();
    prompt_alt[139] = (prompt_alt[139] + 17) % 220 + 2;
    let m_tiled = DecoderModel::load_from_bytes(
        &rif,
        CpuBackend::with_config(
            CpuBackendConfig::default()
                .with_mode(CpuExecutionMode::Optimized)
                .with_threads(4)
                .with_kv_cache_layout(CpuKvCacheLayout::HeadMajor)
                .with_attention_algorithm(CpuAttentionAlgorithm::SimdTiled)
                .with_attention_tile_size(32),
        ),
    )
    .unwrap();
    let l_a = m_tiled.forward_logits(&prompt[..140]).unwrap();
    let l_b = m_tiled.forward_logits(&prompt_alt[..140]).unwrap();
    let vocab = m_tiled.config().vocab_size;
    assert_eq!(l_a[50 * vocab..51 * vocab], l_b[50 * vocab..51 * vocab]);
}

#[test]
fn dhir_gguf_kv_reset_isolation_budget_and_rollback() {
    let rif = build_converted_dhir_rif(true, None);
    let model = DecoderModel::load_from_bytes(
        &rif,
        CpuBackend::with_config(
            CpuBackendConfig::default()
                .with_mode(CpuExecutionMode::Optimized)
                .with_threads(4),
        ),
    )
    .unwrap();

    let p1 = [2u32, 11, 22, 33, 44];
    let p2 = [2u32, 99, 88, 77, 66, 55];

    // 1. Reset & reuse yields bit-exact identical logits.
    let mut cache = model
        .create_kv_cache(Some(32), KvCacheConfig::default())
        .unwrap();
    let run1 = model.prefill(&p1, &mut cache).unwrap();
    let dec1 = model.decode_token(55, &mut cache).unwrap();
    cache.reset();
    assert_eq!(cache.seq_len(), 0);
    let run2 = model.prefill(&p1, &mut cache).unwrap();
    let dec2 = model.decode_token(55, &mut cache).unwrap();
    assert!(run1
        .iter()
        .zip(&run2)
        .all(|(a, b)| a.to_bits() == b.to_bits()));
    assert!(dec1
        .iter()
        .zip(&dec2)
        .all(|(a, b)| a.to_bits() == b.to_bits()));

    // 2. Sequence isolation between two independent SequenceId caches.
    let default_budget = KvCacheConfig::default().max_memory_bytes;
    let mut seq_a = model
        .create_kv_cache(
            Some(32),
            KvCacheConfig::for_sequence(SequenceId(1), default_budget),
        )
        .unwrap();
    let mut seq_b = model
        .create_kv_cache(
            Some(32),
            KvCacheConfig::for_sequence(SequenceId(2), default_budget),
        )
        .unwrap();
    let a0 = model.prefill(&p1, &mut seq_a).unwrap();
    let _b0 = model.prefill(&p2, &mut seq_b).unwrap();
    let a1 = model.decode_token(55, &mut seq_a).unwrap();
    assert!(a0
        .iter()
        .zip(&run1)
        .all(|(a, b)| a.to_bits() == b.to_bits()));
    assert!(a1
        .iter()
        .zip(&dec1)
        .all(|(a, b)| a.to_bits() == b.to_bits()));

    // 3. Context capacity enforcement and memory budget enforcement.
    let mut tiny_ctx = model
        .create_kv_cache(Some(4), KvCacheConfig::default())
        .unwrap();
    assert!(model.prefill(&p1, &mut tiny_ctx).is_err());
    assert_eq!(tiny_ctx.seq_len(), 0);

    // 2048 B/token -> 4096 B budget allows only 2 tokens; 5 tokens must fail cleanly.
    let tight_budget = model.create_kv_cache(
        Some(32),
        KvCacheConfig::with_budget(4096).with_initial_capacity(2),
    );
    if let Ok(mut c) = tight_budget {
        assert!(model.prefill(&p1, &mut c).is_err());
        assert_eq!(c.seq_len(), 0);
    }

    // 4. Atomic rollback on injected out-of-bounds token error preserves prior state.
    let mut rb_cache = model
        .create_kv_cache(Some(32), KvCacheConfig::default())
        .unwrap();
    let _ = model.prefill(&p1, &mut rb_cache).unwrap();
    assert_eq!(rb_cache.seq_len(), p1.len());
    assert!(model.decode_token(999_999, &mut rb_cache).is_err());
    assert_eq!(rb_cache.seq_len(), p1.len());
    let dec_after_rb = model.decode_token(55, &mut rb_cache).unwrap();
    assert!(dec_after_rb
        .iter()
        .zip(&dec1)
        .all(|(a, b)| a.to_bits() == b.to_bits()));
}

#[test]
fn dhir_gguf_end_to_end_generation_streaming_and_chat() {
    let rif = build_converted_dhir_rif(true, None);
    let mut reader = RifReader::from_bytes(&rif, Limits::default()).unwrap();
    let tokenizer = Tokenizer::from_rif(&mut reader).unwrap();
    let opt_model = DecoderModel::load_from_reader(
        reader,
        CpuBackend::with_config(
            CpuBackendConfig::default()
                .with_mode(CpuExecutionMode::Optimized)
                .with_threads(4),
        ),
    )
    .unwrap();
    let scalar_model = DecoderModel::load_from_bytes(
        &rif,
        CpuReferenceBackend::with_config(CpuReferenceConfig::default()),
    )
    .unwrap();

    // 1. Greedy cached vs uncached & scalar vs SIMD token agreement.
    let greedy_cfg = |mode| GenerationConfig {
        sampling: SamplingConfig::greedy(),
        stop: StopConfig {
            max_new_tokens: 12,
            eos_token_ids: vec![],
            stop_sequences: vec![],
            max_context_len: Some(64),
        },
        skip_special_tokens: true,
        execution_mode: mode,
        kv_cache: None,
    };
    let prompt = PromptInput::Raw {
        prompt: "Hello Dhir!".into(),
        force_bos: None,
    };
    let opt_cached = generate(
        &opt_model,
        &tokenizer,
        &prompt,
        &greedy_cfg(GenerationExecutionMode::Cached),
    )
    .unwrap();
    let opt_uncached = generate(
        &opt_model,
        &tokenizer,
        &prompt,
        &greedy_cfg(GenerationExecutionMode::UncachedReference),
    )
    .unwrap();
    let sc_cached = generate(
        &scalar_model,
        &tokenizer,
        &prompt,
        &greedy_cfg(GenerationExecutionMode::Cached),
    )
    .unwrap();
    assert_eq!(opt_cached.generated_tokens, opt_uncached.generated_tokens);
    assert_eq!(opt_cached.generated_tokens, sc_cached.generated_tokens);

    // 2. Streaming vs non-streaming exact match + deterministic seeded stochastic sampling.
    let stoch_cfg = GenerationConfig {
        sampling: SamplingConfig {
            temperature: 0.7,
            top_k: Some(40),
            top_p: 0.9,
            repetition_penalty: 1.05,
            seed: 123,
        },
        stop: StopConfig {
            max_new_tokens: 16,
            eos_token_ids: tokenizer.special_tokens().eos_token_ids.clone(),
            stop_sequences: vec![],
            max_context_len: Some(64),
        },
        skip_special_tokens: true,
        execution_mode: GenerationExecutionMode::Cached,
        kv_cache: None,
    };
    let non_stream = generate(&opt_model, &tokenizer, &prompt, &stoch_cfg).unwrap();
    let mut streamed = String::new();
    let stream_res = generate_streaming(&opt_model, &tokenizer, &prompt, &stoch_cfg, |chunk| {
        streamed.push_str(chunk);
        Ok(())
    })
    .unwrap();
    assert_eq!(non_stream.generated_tokens, stream_res.generated_tokens);
    assert_eq!(non_stream.generated_text, stream_res.generated_text);
    assert_eq!(streamed, stream_res.generated_text);

    // 3. Chat template generation works end-to-end through the imported GGTK chat template.
    let chat_prompt = PromptInput::Chat {
        messages: vec![ChatMessage::user("Hi")],
        add_generation_prompt: true,
    };
    let chat_res = generate(
        &opt_model,
        &tokenizer,
        &chat_prompt,
        &greedy_cfg(GenerationExecutionMode::Cached),
    )
    .unwrap();
    assert_eq!(chat_res.generated_tokens.len(), 12);
    assert!(chat_res.prompt_tokens.contains(&5)); // <|im_start|>
}
