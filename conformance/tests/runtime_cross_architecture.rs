//! Runtime Milestone 5D.4 conformance suite: Qwen2 cross-architecture numerical
//! parity against an independent FP64 reference (Q/K/V biases, bias-free O/MLP,
//! GQA, dense & packed encodings, scalar vs SIMD, cached vs uncached, thread
//! determinism) plus cross-architecture tokenizer qualification (pure-Rust NFC,
//! padded vocabularies, GGTK qwen2/olmo, chat templates, UTF-8 streaming).
#![forbid(unsafe_code)]

use engine_backend::{Backend, BlockEncoding, KvCache, KvCacheConfig};
use engine_backend_cpu::{
    CpuBackend, CpuBackendConfig, CpuExecutionMode, CpuReferenceBackend, ThreadCount,
};
use engine_format::{
    write, DType, Limits, ModelMetadata, Provenance, RifReader, SectionInput, TensorEncoding,
    TensorInput, TensorSource, CHAT_TEMPLATES, GENERATION_DEFAULTS, TOKENIZER,
};
use engine_models::DecoderModel;
use engine_tensor::{bf16_bits_to_f32, decode_block_validated, f16_bits_to_f32, BlockFieldType};
use engine_tokenizer::{nfc::normalize_nfc, ChatMessage, Tokenizer, TokenizerProfile};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;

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
        other => panic!("unsupported dense dtype {other}"),
    }
}

fn decode_dense_to_f64(dtype: DType, bytes: &[u8]) -> Vec<f64> {
    match dtype {
        DType::F32 => bytes
            .chunks_exact(4)
            .map(|c| f64::from(f32::from_le_bytes([c[0], c[1], c[2], c[3]])))
            .collect(),
        DType::BF16 => bytes
            .chunks_exact(2)
            .map(|c| f64::from(bf16_bits_to_f32(u16::from_le_bytes([c[0], c[1]]))))
            .collect(),
        DType::F16 => bytes
            .chunks_exact(2)
            .map(|c| f64::from(f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]]))))
            .collect(),
        other => panic!("unsupported dense dtype {other}"),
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

fn decode_packed_to_f64(enc: BlockEncoding, shape: &[usize], bytes: &[u8]) -> Vec<f64> {
    let spec = enc.spec();
    let numel: usize = shape.iter().product();
    let mut out = Vec::with_capacity(numel);
    let mut block_buf = vec![0.0f32; spec.elements];
    for blk in bytes.chunks_exact(spec.bytes) {
        decode_block_validated(enc, blk, &mut block_buf);
        for &v in &block_buf {
            out.push(f64::from(v));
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
                .wrapping_add(13);
            x ^= x >> 33;
            x = x.wrapping_mul(0xff51afd7ed558ccd);
            x ^= x >> 33;
            (((x >> 40) as f32) / ((1u64 << 24) as f32) - 0.5) * 2.0 * scale
        })
        .collect()
}

/// Independent FP64 mathematical reference for Qwen2 causal decoder (Q/K/V biases,
/// bias-free O & SwiGLU MLP, split-half RoPE, GQA, pre-norm RMSNorm).
#[allow(clippy::too_many_arguments)]
fn independent_fp64_qwen2_forward(
    weights: &BTreeMap<String, Vec<f64>>,
    tokens: &[u32],
    layers: usize,
    hidden: usize,
    inter: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    vocab: usize,
    eps: f64,
    theta: f64,
) -> Vec<f64> {
    let seq_len = tokens.len();
    let q_w = q_heads * head_dim;
    let kv_w = kv_heads * head_dim;
    let gqa_ratio = q_heads / kv_heads;

    let rms_norm = |x: &[f64], w: &[f64], cols: usize| -> Vec<f64> {
        let mut out = vec![0.0f64; x.len()];
        for (row_in, row_out) in x.chunks_exact(cols).zip(out.chunks_exact_mut(cols)) {
            let ms = row_in.iter().map(|&v| v * v).sum::<f64>() / cols as f64;
            let inv = 1.0 / (ms + eps).sqrt();
            for ((o, &xi), &wi) in row_out.iter_mut().zip(row_in).zip(w) {
                *o = xi * inv * wi;
            }
        }
        out
    };

    let linear =
        |x: &[f64], w: &[f64], b: Option<&[f64]>, rows: usize, k: usize, n: usize| -> Vec<f64> {
            let mut out = vec![0.0f64; rows * n];
            for r in 0..rows {
                for c in 0..n {
                    let mut acc = 0.0f64;
                    for i in 0..k {
                        acc += x[r * k + i] * w[c * k + i];
                    }
                    if let Some(bias) = b {
                        acc += bias[c];
                    }
                    out[r * n + c] = acc;
                }
            }
            out
        };

    let rope = |x: &mut [f64], heads: usize| {
        let half = head_dim / 2;
        for pos in 0..seq_len {
            for h in 0..heads {
                let base = (pos * heads + h) * head_dim;
                for i in 0..half {
                    let freq = 1.0 / theta.powf((2 * i) as f64 / head_dim as f64);
                    let angle = pos as f64 * freq;
                    let (sin_a, cos_a) = angle.sin_cos();
                    let x0 = x[base + i];
                    let x1 = x[base + half + i];
                    x[base + i] = x0 * cos_a - x1 * sin_a;
                    x[base + half + i] = x0 * sin_a + x1 * cos_a;
                }
            }
        }
    };

    let emb = &weights["token_embedding.weight"];
    let mut h = vec![0.0f64; seq_len * hidden];
    for (t, &tid) in tokens.iter().enumerate() {
        let src = &emb[tid as usize * hidden..(tid as usize + 1) * hidden];
        h[t * hidden..(t + 1) * hidden].copy_from_slice(src);
    }

    for l in 0..layers {
        let normed = rms_norm(
            &h,
            &weights[&format!("layers.{l}.attention_norm.weight")],
            hidden,
        );
        let mut q = linear(
            &normed,
            &weights[&format!("layers.{l}.attention.query.weight")],
            Some(&weights[&format!("layers.{l}.attention.query.bias")]),
            seq_len,
            hidden,
            q_w,
        );
        let mut k = linear(
            &normed,
            &weights[&format!("layers.{l}.attention.key.weight")],
            Some(&weights[&format!("layers.{l}.attention.key.bias")]),
            seq_len,
            hidden,
            kv_w,
        );
        let v = linear(
            &normed,
            &weights[&format!("layers.{l}.attention.value.weight")],
            Some(&weights[&format!("layers.{l}.attention.value.bias")]),
            seq_len,
            hidden,
            kv_w,
        );
        rope(&mut q, q_heads);
        rope(&mut k, kv_heads);

        let scale = (head_dim as f64).powf(-0.5);
        let mut attn = vec![0.0f64; seq_len * q_w];
        for t in 0..seq_len {
            for qh in 0..q_heads {
                let kvh = qh / gqa_ratio;
                let q_off = (t * q_heads + qh) * head_dim;
                let mut scores = vec![0.0f64; t + 1];
                let mut max_s = f64::NEG_INFINITY;
                for (s, slot) in scores.iter_mut().enumerate().take(t + 1) {
                    let k_off = (s * kv_heads + kvh) * head_dim;
                    let mut dot = 0.0f64;
                    for d in 0..head_dim {
                        dot += q[q_off + d] * k[k_off + d];
                    }
                    let sc = dot * scale;
                    *slot = sc;
                    if sc > max_s {
                        max_s = sc;
                    }
                }
                let mut sum_e = 0.0f64;
                for sc in &mut scores {
                    *sc = (*sc - max_s).exp();
                    sum_e += *sc;
                }
                let out_off = (t * q_heads + qh) * head_dim;
                for (s, &score) in scores.iter().enumerate().take(t + 1) {
                    let w = score / sum_e;
                    let v_off = (s * kv_heads + kvh) * head_dim;
                    for d in 0..head_dim {
                        attn[out_off + d] += w * v[v_off + d];
                    }
                }
            }
        }
        let attn_out = linear(
            &attn,
            &weights[&format!("layers.{l}.attention.output.weight")],
            None,
            seq_len,
            q_w,
            hidden,
        );
        for (hi, ao) in h.iter_mut().zip(&attn_out) {
            *hi += ao;
        }

        let ffn_in = rms_norm(&h, &weights[&format!("layers.{l}.ffn_norm.weight")], hidden);
        let gate = linear(
            &ffn_in,
            &weights[&format!("layers.{l}.ffn.gate.weight")],
            None,
            seq_len,
            hidden,
            inter,
        );
        let up = linear(
            &ffn_in,
            &weights[&format!("layers.{l}.ffn.up.weight")],
            None,
            seq_len,
            hidden,
            inter,
        );
        let gated: Vec<f64> = gate
            .iter()
            .zip(&up)
            .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
            .collect();
        let down = linear(
            &gated,
            &weights[&format!("layers.{l}.ffn.down.weight")],
            None,
            seq_len,
            inter,
            hidden,
        );
        for (hi, d) in h.iter_mut().zip(&down) {
            *hi += d;
        }
    }

    let final_norm = rms_norm(&h, &weights["output_norm.weight"], hidden);
    linear(
        &final_norm,
        &weights["output.weight"],
        None,
        seq_len,
        hidden,
        vocab,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_qwen2_rif(
    layers: usize,
    vocab: usize,
    hidden: usize,
    inter: usize,
    q_heads: usize,
    kv_heads: usize,
    tied: bool,
    weight_dtype: DType,
    weight_enc: TensorEncoding,
    bias_dtype: DType,
) -> (Vec<u8>, BTreeMap<String, Vec<f64>>) {
    let head_dim = hidden / q_heads;
    let q_w = q_heads * head_dim;
    let kv_w = kv_heads * head_dim;
    let Value::Object(cfg) = json!({
        "vocab_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "layer_count": layers,
        "max_position_embeddings": 128,
        "attention": {
            "causal": true,
            "query_heads": q_heads,
            "kv_heads": kv_heads,
            "head_dim": head_dim,
            "bias": false,
            "qkv_bias": true,
            "dropout": 0.0,
            "qk_norm": "none"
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
    let mut ref_weights = BTreeMap::new();
    let mut seed = 1000u64;

    let mut add_mat = |name: String, shape: Vec<usize>, force_dense: bool, dt: DType| {
        seed += 1;
        let enc = if force_dense {
            TensorEncoding::Raw
        } else {
            weight_enc
        };
        let (store_dt, bytes, f64_vals) = match enc {
            TensorEncoding::Raw => {
                let count: usize = shape.iter().product();
                let vals = if shape.len() == 1 && name.ends_with("_norm.weight") {
                    vec![1.0f32; count]
                } else {
                    det_vec(count, seed, 0.35)
                };
                let b = encode_dense(dt, &vals);
                let dec = decode_dense_to_f64(dt, &b);
                (dt, b, dec)
            }
            TensorEncoding::Block(be) => {
                let b = encode_packed(be, &shape, seed);
                let dec = decode_packed_to_f64(be, &shape, &b);
                (DType::F32, b, dec)
            }
        };
        ref_weights.insert(name.clone(), f64_vals);
        entries.push((
            name,
            shape.into_iter().map(|d| d as u64).collect(),
            store_dt,
            enc,
            Some(bytes),
        ));
    };

    add_mat(
        "token_embedding.weight".into(),
        vec![vocab, hidden],
        false,
        weight_dtype,
    );
    if !tied {
        add_mat(
            "output.weight".into(),
            vec![vocab, hidden],
            false,
            weight_dtype,
        );
    }
    add_mat("output_norm.weight".into(), vec![hidden], true, bias_dtype);
    for l in 0..layers {
        add_mat(
            format!("layers.{l}.attention_norm.weight"),
            vec![hidden],
            true,
            bias_dtype,
        );
        add_mat(
            format!("layers.{l}.ffn_norm.weight"),
            vec![hidden],
            true,
            bias_dtype,
        );
        add_mat(
            format!("layers.{l}.attention.query.weight"),
            vec![q_w, hidden],
            false,
            weight_dtype,
        );
        add_mat(
            format!("layers.{l}.attention.key.weight"),
            vec![kv_w, hidden],
            false,
            weight_dtype,
        );
        add_mat(
            format!("layers.{l}.attention.value.weight"),
            vec![kv_w, hidden],
            false,
            weight_dtype,
        );
        // Non-zero Q/K/V biases so bias omission would produce huge measurable error!
        add_mat(
            format!("layers.{l}.attention.query.bias"),
            vec![q_w],
            true,
            bias_dtype,
        );
        add_mat(
            format!("layers.{l}.attention.key.bias"),
            vec![kv_w],
            true,
            bias_dtype,
        );
        add_mat(
            format!("layers.{l}.attention.value.bias"),
            vec![kv_w],
            true,
            bias_dtype,
        );
        add_mat(
            format!("layers.{l}.attention.output.weight"),
            vec![hidden, q_w],
            false,
            weight_dtype,
        );
        add_mat(
            format!("layers.{l}.ffn.gate.weight"),
            vec![inter, hidden],
            false,
            weight_dtype,
        );
        add_mat(
            format!("layers.{l}.ffn.up.weight"),
            vec![inter, hidden],
            false,
            weight_dtype,
        );
        add_mat(
            format!("layers.{l}.ffn.down.weight"),
            vec![hidden, inter],
            false,
            weight_dtype,
        );
    }
    drop(add_mat);
    if tied {
        ref_weights.insert(
            "output.weight".into(),
            ref_weights["token_embedding.weight"].clone(),
        );
        let emb_dt = match weight_enc {
            TensorEncoding::Raw => weight_dtype,
            TensorEncoding::Block(_) => DType::F32,
        };
        entries.push((
            "output.weight".into(),
            vec![vocab as u64, hidden as u64],
            emb_dt,
            weight_enc,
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
    (out, ref_weights)
}

#[test]
fn qwen2_dense_dtypes_match_independent_fp64_reference_scalar_simd_cached_and_threads() {
    let tokens = [3u32, 11, 2, 19, 7, 14];
    let (layers, vocab, hidden, inter, q_heads, kv_heads, head_dim) = (2, 32, 56, 96, 7, 1, 8);

    for (weight_dt, bias_dt, tied) in [
        (DType::F32, DType::F32, false),
        (DType::BF16, DType::BF16, true),
        (DType::F16, DType::F32, false),
    ] {
        let (rif, ref_w) = build_qwen2_rif(
            layers,
            vocab,
            hidden,
            inter,
            q_heads,
            kv_heads,
            tied,
            weight_dt,
            TensorEncoding::Raw,
            bias_dt,
        );
        let ref_logits = independent_fp64_qwen2_forward(
            &ref_w,
            &tokens,
            layers,
            hidden,
            inter,
            q_heads,
            kv_heads,
            head_dim,
            vocab,
            1e-6,
            1_000_000.0,
        );

        let scalar_model = DecoderModel::load_from_bytes(&rif, CpuReferenceBackend::new()).unwrap();
        let scalar_t = scalar_model.forward(&tokens).unwrap();
        let scalar_logits = scalar_model.backend().tensor_to_f32_vec(&scalar_t).unwrap();

        let max_err_scalar = scalar_logits
            .iter()
            .zip(&ref_logits)
            .map(|(&a, &b)| (f64::from(a) - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_err_scalar < 5e-5,
            "Qwen2 {weight_dt:?} scalar vs FP64 ref max_err={max_err_scalar}"
        );

        // SIMD 1T, 2T, 4T + ungrouped projections + cached prefill/decode parity
        let mut baseline_simd: Option<Vec<f32>> = None;
        for (threads, grouped) in [(1, true), (2, true), (4, true), (2, false)] {
            let cfg = CpuBackendConfig {
                grouped_projections: grouped,
                ..CpuBackendConfig::default()
            }
            .with_mode(CpuExecutionMode::Optimized)
            .with_thread_count(ThreadCount::Fixed(threads));
            let model = DecoderModel::load_from_bytes(&rif, CpuBackend::with_config(cfg)).unwrap();
            let simd_t = model.forward(&tokens).unwrap();
            let simd_logits = model.backend().tensor_to_f32_vec(&simd_t).unwrap();

            let max_err_simd = simd_logits
                .iter()
                .zip(&ref_logits)
                .map(|(&a, &b)| (f64::from(a) - b).abs())
                .fold(0.0f64, f64::max);
            assert!(
                max_err_simd < 5e-5,
                "Qwen2 {weight_dt:?} SIMD ({threads}T grouped={grouped}) max_err={max_err_simd}"
            );

            if grouped {
                if let Some(ref base) = baseline_simd {
                    assert_eq!(
                        simd_logits, *base,
                        "Qwen2 SIMD must be bit-exact across thread counts (1T vs {threads}T)"
                    );
                } else {
                    baseline_simd = Some(simd_logits.clone());
                }
            }

            // Cached prefill + incremental decode must match uncached final logits
            let mut cache = model
                .create_kv_cache(Some(32), KvCacheConfig::default())
                .unwrap();
            let _ = model.prefill(&tokens[..3], &mut cache).unwrap();
            let mut cached_last = Vec::new();
            for &tok in &tokens[3..] {
                cached_last = model.decode_token(tok, &mut cache).unwrap();
            }
            assert_eq!(cache.seq_len(), tokens.len());
            let uncached_last = &simd_logits[(tokens.len() - 1) * vocab..];
            let max_cache_diff = cached_last
                .iter()
                .zip(uncached_last)
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_cache_diff < 2e-5,
                "Qwen2 cached vs uncached diff={max_cache_diff}"
            );
        }
    }
}

#[test]
fn qwen2_packed_encodings_match_independent_decoded_reference() {
    let tokens = [1u32, 5, 9, 13];
    // Hidden=256 (multiple of 256 for K-quants), 4 Q heads / 2 KV heads, d=64
    let (layers, vocab, hidden, inter, q_heads, kv_heads, head_dim) = (1, 16, 256, 256, 4, 2, 64);

    for enc in [
        BlockEncoding::Q4_0,
        BlockEncoding::Q5_0,
        BlockEncoding::Q8_0,
        BlockEncoding::Q4_K,
        BlockEncoding::Q6_K,
    ] {
        let (rif, ref_w) = build_qwen2_rif(
            layers,
            vocab,
            hidden,
            inter,
            q_heads,
            kv_heads,
            false,
            DType::F32,
            TensorEncoding::Block(enc),
            DType::F32,
        );
        let ref_logits = independent_fp64_qwen2_forward(
            &ref_w,
            &tokens,
            layers,
            hidden,
            inter,
            q_heads,
            kv_heads,
            head_dim,
            vocab,
            1e-6,
            1_000_000.0,
        );

        let simd_1t = DecoderModel::load_from_bytes(
            &rif,
            CpuBackend::with_config(
                CpuBackendConfig::default()
                    .with_mode(CpuExecutionMode::Optimized)
                    .with_thread_count(ThreadCount::Fixed(1)),
            ),
        )
        .unwrap();
        let simd_4t = DecoderModel::load_from_bytes(
            &rif,
            CpuBackend::with_config(
                CpuBackendConfig::default()
                    .with_mode(CpuExecutionMode::Optimized)
                    .with_thread_count(ThreadCount::Fixed(4)),
            ),
        )
        .unwrap();

        let l1 = simd_1t
            .backend()
            .tensor_to_f32_vec(&simd_1t.forward(&tokens).unwrap())
            .unwrap();
        let l4 = simd_4t
            .backend()
            .tensor_to_f32_vec(&simd_4t.forward(&tokens).unwrap())
            .unwrap();

        assert_eq!(l1, l4, "Qwen2 {enc:?} 1T vs 4T must be bit-exact");
        let max_err = l1
            .iter()
            .zip(&ref_logits)
            .map(|(&a, &b)| (f64::from(a) - b).abs())
            .fold(0.0f64, f64::max);
        let max_ref_mag = ref_logits.iter().map(|v| v.abs()).fold(1.0f64, f64::max);
        let rel_err = max_err / max_ref_mag;
        assert!(
            max_err < 5e-4 && rel_err < 1e-5,
            "Qwen2 {enc:?} vs FP64 ref max_err={max_err}, rel_err={rel_err}"
        );
    }
}

fn build_hfas(files: &[(&str, &[u8])]) -> Vec<u8> {
    let mut sorted: Vec<(&str, &[u8])> = files.to_vec();
    sorted.sort_by_key(|(name, _)| *name);
    let mut out = Vec::new();
    out.extend_from_slice(b"HFAS");
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&(sorted.len() as u16).to_le_bytes());
    for (name, data) in sorted {
        out.extend_from_slice(&(name.len() as u16).to_le_bytes());
        out.extend_from_slice(&(data.len() as u64).to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(data);
    }
    out
}

enum GgtkTestVal<'a> {
    Str(&'a str),
    U32(u32),
    Bool(bool),
    StrArr(&'a [&'a str]),
    I32Arr(&'a [i32]),
}

fn build_ggtk(entries: &[(&str, GgtkTestVal<'_>)]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGTK");
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(entries.len() as u64).to_le_bytes());
    for (k, v) in entries {
        out.extend_from_slice(&(k.len() as u64).to_le_bytes());
        out.extend_from_slice(k.as_bytes());
        match v {
            GgtkTestVal::Str(s) => {
                out.extend_from_slice(&8u32.to_le_bytes());
                out.extend_from_slice(&(s.len() as u64).to_le_bytes());
                out.extend_from_slice(s.as_bytes());
            }
            GgtkTestVal::U32(n) => {
                out.extend_from_slice(&4u32.to_le_bytes());
                out.extend_from_slice(&n.to_le_bytes());
            }
            GgtkTestVal::Bool(b) => {
                out.extend_from_slice(&7u32.to_le_bytes());
                out.push(u8::from(*b));
            }
            GgtkTestVal::StrArr(arr) => {
                out.extend_from_slice(&9u32.to_le_bytes());
                out.extend_from_slice(&8u32.to_le_bytes());
                out.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                for s in *arr {
                    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
                    out.extend_from_slice(s.as_bytes());
                }
            }
            GgtkTestVal::I32Arr(arr) => {
                out.extend_from_slice(&9u32.to_le_bytes());
                out.extend_from_slice(&5u32.to_le_bytes());
                out.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                for &n in *arr {
                    out.extend_from_slice(&n.to_le_bytes());
                }
            }
        }
    }
    out
}

fn byte_level_256_vocab() -> Vec<String> {
    let mut bs: Vec<u8> = (b'!'..=b'~')
        .chain(0xA1u8..=0xACu8)
        .chain(0xAEu8..=0xFFu8)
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
    let mut table = vec![String::new(); 256];
    for (b, c) in bs.into_iter().zip(cs) {
        table[b as usize] = char::from_u32(c).unwrap().to_string();
    }
    table
}

#[test]
fn cross_architecture_tokenizer_nfc_padded_vocab_and_ggtk_profiles() {
    // 1. Direct NFC normalization verification across Latin, Hangul, Indic, combining marks
    assert_eq!(normalize_nfc("cafe\u{0301}"), "caf\u{00E9}");
    assert_eq!(normalize_nfc("A\u{030A}"), "\u{00C5}");
    assert_eq!(normalize_nfc("\u{1100}\u{1161}\u{11A8}"), "\u{AC01}");
    assert_eq!(normalize_nfc("\u{0928}\u{093C}"), "\u{0929}");

    // 2. Build a padded Qwen2V1 RIF with active_vocab=260, model_vocab=272, NFC normalizer,
    //    superset generation_config EOS, and Qwen2.5-style chat template.
    let base_256 = byte_level_256_vocab();
    let mut vocab_map = Map::new();
    for (i, tok) in base_256.iter().enumerate() {
        vocab_map.insert(tok.clone(), json!(i));
    }
    // Add a merged UTF-8 token for precomposed "é" (0xC3 0xA9) at id 256
    let e_acute_tok = format!("{}{}", base_256[0xC3], base_256[0xA9]);
    vocab_map.insert(e_acute_tok.clone(), json!(256));
    let merges = vec![json!(format!("{} {}", base_256[0xC3], base_256[0xA9]))];
    let added = json!([
        {"id": 257, "content": "<|endoftext|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 258, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 259, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    ]);
    let tok_json = serde_json::to_vec(&json!({
        "version": "1.0",
        "added_tokens": added,
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"}, "behavior": "Isolated", "invert": false},
                {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}
            ]
        },
        "post_processor": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
        "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": false,
            "byte_fallback": false,
            "vocab": vocab_map,
            "merges": merges
        }
    }))
    .unwrap();
    let tok_cfg = serde_json::to_vec(&json!({
        "add_bos_token": false,
        "bos_token": null,
        "eos_token": "<|im_end|>",
        "pad_token": "<|endoftext|>",
        "chat_template": "{%- for message in messages %}{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}{%- endfor %}{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}"
    }))
    .unwrap();
    let gen_cfg = serde_json::to_vec(&json!({
        "bos_token_id": 257,
        "pad_token_id": 257,
        "eos_token_id": [259, 257]
    }))
    .unwrap();

    let hfas = build_hfas(&[
        ("tokenizer.json", &tok_json),
        ("tokenizer_config.json", &tok_cfg),
    ]);
    let (mut _rif_no_tok, _) = build_qwen2_rif(
        1,
        272,
        8,
        16,
        2,
        2,
        false,
        DType::F32,
        TensorEncoding::Raw,
        DType::F32,
    );
    // Re-pack with tokenizer & generation_defaults sections and hugging_face_config eos=259
    let base_reader = RifReader::from_bytes(&_rif_no_tok, Limits::default()).unwrap();
    let mut cfg = base_reader.index().metadata().configuration.clone();
    cfg.insert(
        "hugging_face_config".into(),
        json!({"bos_token_id": 257, "eos_token_id": 259}),
    );
    let metadata = ModelMetadata {
        architecture: "org.rif.qwen2".into(),
        configuration_version: 1,
        configuration: cfg,
        provenance: Provenance::default(),
    };
    type RawTensorRecord = (u32, String, DType, Vec<u64>, TensorEncoding, Vec<u8>);
    let raw_tensors: Vec<RawTensorRecord> = base_reader
        .index()
        .tensors()
        .iter()
        .map(|t| {
            (
                t.id,
                t.name.clone(),
                t.dtype,
                t.shape.clone(),
                t.storage_encoding().unwrap(),
                base_reader.tensor_bytes(t.id).unwrap().to_vec(),
            )
        })
        .collect();
    let mut raw_slices: Vec<&[u8]> = raw_tensors.iter().map(|t| t.5.as_slice()).collect();
    let mut inputs: Vec<TensorInput<'_>> = raw_tensors
        .iter()
        .zip(raw_slices.iter_mut())
        .map(|((id, name, dt, shape, enc, _), slice)| TensorInput {
            id: *id,
            name: name.as_str(),
            dtype: *dt,
            shape: shape.as_slice(),
            encoding: *enc,
            source: TensorSource::Data(slice),
        })
        .collect();
    let mut hfas_slice = hfas.as_slice();
    let mut gen_slice = gen_cfg.as_slice();
    let mut sections = [
        SectionInput {
            id: TOKENIZER,
            len: hfas.len() as u64,
            source: &mut hfas_slice,
        },
        SectionInput {
            id: GENERATION_DEFAULTS,
            len: gen_cfg.len() as u64,
            source: &mut gen_slice,
        },
    ];
    let mut rif_with_tok = Vec::new();
    write(
        &mut rif_with_tok,
        &metadata,
        &mut inputs,
        &mut sections,
        Limits::default(),
    )
    .unwrap();

    let mut reader = RifReader::from_bytes(&rif_with_tok, Limits::default()).unwrap();
    let tok = Tokenizer::from_rif(&mut reader).unwrap();
    assert_eq!(tok.vocab_size(), 272);
    assert_eq!(tok.active_vocab_size(), 260);
    assert_eq!(tok.special_tokens().eos_token_ids, vec![259, 257]);
    // NFC parity: NFD "e\u{0301}" MUST encode identically to NFC "é" -> [256]
    assert_eq!(tok.encode("e\u{0301}", false).unwrap(), vec![256]);
    assert_eq!(tok.encode("\u{00E9}", false).unwrap(), vec![256]);
    // Added token + NFC combined
    assert_eq!(
        tok.encode("e\u{0301}<|im_end|>e\u{0301}", false).unwrap(),
        vec![256, 259, 256]
    );
    // Chat template rendering & encoding
    let (rendered, chat_ids) = tok
        .encode_chat(&[ChatMessage::user("e\u{0301}")], true)
        .unwrap();
    assert_eq!(
        rendered,
        "<|im_start|>user\ne\u{0301}<|im_end|>\n<|im_start|>assistant\n"
    );
    assert!(chat_ids.contains(&258) && chat_ids.contains(&259) && chat_ids.contains(&256));
    // Streaming UTF-8 reconstruction across multi-byte emoji
    let emoji_ids = tok.encode("Hi 🚀 नमस्ते", false).unwrap();
    let mut sd = tok.stream_decoder(true);
    let mut streamed = String::new();
    for &id in &emoji_ids {
        streamed.push_str(&sd.push(id).unwrap());
    }
    streamed.push_str(&sd.finish());
    assert_eq!(streamed, "Hi 🚀 नमस्ते");

    // 3. GGTK pre="qwen2" and pre="olmo" both apply NFC and match expected tokens
    let mut ggtk_tokens: Vec<String> = base_256.clone();
    ggtk_tokens.push(e_acute_tok); // 256
    ggtk_tokens.push("<|endoftext|>".into()); // 257
    ggtk_tokens.push("<|im_start|>".into()); // 258
    ggtk_tokens.push("<|im_end|>".into()); // 259
    for pad in 260..272 {
        ggtk_tokens.push(format!("[PAD{pad}]"));
    }
    let ggtk_tok_refs: Vec<&str> = ggtk_tokens.iter().map(String::as_str).collect();
    let mut ggtk_types = vec![1i32; 272];
    ggtk_types[257] = 3;
    ggtk_types[258] = 3;
    ggtk_types[259] = 3;
    for t in &mut ggtk_types[260..272] {
        *t = 5;
    }
    let merge_str = format!("{} {}", base_256[0xC3], base_256[0xA9]);
    let merge_arr = [merge_str.as_str()];
    for pre in ["qwen2", "olmo"] {
        let ggtk = build_ggtk(&[
            ("tokenizer.ggml.model", GgtkTestVal::Str("gpt2")),
            ("tokenizer.ggml.pre", GgtkTestVal::Str(pre)),
            ("tokenizer.ggml.tokens", GgtkTestVal::StrArr(&ggtk_tok_refs)),
            ("tokenizer.ggml.merges", GgtkTestVal::StrArr(&merge_arr)),
            (
                "tokenizer.ggml.token_type",
                GgtkTestVal::I32Arr(&ggtk_types),
            ),
            ("tokenizer.ggml.eos_token_id", GgtkTestVal::U32(259)),
            ("tokenizer.ggml.add_bos_token", GgtkTestVal::Bool(false)),
        ]);
        let empty_chat = build_hfas(&[]);
        let mut ggtk_slices: Vec<&[u8]> = raw_tensors.iter().map(|t| t.5.as_slice()).collect();
        let mut ggtk_inputs: Vec<TensorInput<'_>> = raw_tensors
            .iter()
            .zip(ggtk_slices.iter_mut())
            .map(|((id, name, dt, shape, enc, _), slice)| TensorInput {
                id: *id,
                name: name.as_str(),
                dtype: *dt,
                shape: shape.as_slice(),
                encoding: *enc,
                source: TensorSource::Data(slice),
            })
            .collect();
        let mut ggtk_slice = ggtk.as_slice();
        let mut chat_slice = empty_chat.as_slice();
        let mut ggtk_sections = [
            SectionInput {
                id: TOKENIZER,
                len: ggtk.len() as u64,
                source: &mut ggtk_slice,
            },
            SectionInput {
                id: CHAT_TEMPLATES,
                len: empty_chat.len() as u64,
                source: &mut chat_slice,
            },
        ];
        let mut rif_ggtk = Vec::new();
        write(
            &mut rif_ggtk,
            &metadata,
            &mut ggtk_inputs,
            &mut ggtk_sections,
            Limits::default(),
        )
        .unwrap();
        let mut r = RifReader::from_bytes(&rif_ggtk, Limits::default()).unwrap();
        let t = Tokenizer::from_rif(&mut r).unwrap();
        assert_eq!(
            t.profile(),
            &TokenizerProfile::GgtkGpt2Bpe {
                pre_type: pre.to_string()
            }
        );
        assert_eq!(t.encode("e\u{0301}", false).unwrap(), vec![256]);
        assert_eq!(t.encode("\u{00E9}", false).unwrap(), vec![256]);
    }
}

/// Regression test for Runtime 5D.4 thread-determinism hardening:
/// When wide vocabulary matrices (`N >= 131_072`) split a multi-token prefill
/// into `m_strip` chunks leaving a remainder strip of `ms == 1` (e.g., `m = 7`
/// with `m_strip = 3` -> `3 + 3 + 1`), `1T` and `4T` quantized `matmul` must
/// stay 100% bit-exact rather than diverting `ms == 1` onto `quant_matvec`.
#[test]
fn quantized_matmul_m_strip_remainder_one_is_bit_exact_across_thread_counts() {
    use engine_backend_cpu::CpuTensor;

    // For N = 151_936 and 4T, `est_max_worker_n = 75_968` and
    // `m_strip = 262_144 / 75_968 = 3`, so `m = 7` produces strips (3, 3, 1).
    let (m, n) = (7usize, 151_936usize);
    for (enc, k) in [
        (BlockEncoding::Q8_0, 32usize),
        (BlockEncoding::Q5_0, 32usize),
        (BlockEncoding::Q4_K, 256usize),
        (BlockEncoding::Q6_K, 256usize),
    ] {
        let raw = encode_packed(enc, &[n, k], 0x5d40_0001 ^ u64::from(enc.id()));
        let x_vals: Vec<f32> = (0..m * k)
            .map(|i| (((i * 19 + 7) % 41) as f32 - 20.0) * 0.05)
            .collect();
        let x = CpuTensor::from_vec(vec![m, k], x_vals).unwrap();

        let b1 = CpuBackend::with_config(
            CpuBackendConfig::default()
                .with_mode(CpuExecutionMode::Optimized)
                .with_thread_count(ThreadCount::Fixed(1)),
        );
        let b4 = CpuBackend::with_config(
            CpuBackendConfig::default()
                .with_mode(CpuExecutionMode::Optimized)
                .with_thread_count(ThreadCount::Fixed(4)),
        );
        let w1 = b1
            .upload_quantized_weight(enc, vec![n, k], raw.clone())
            .unwrap();
        let w4 = b4.upload_quantized_weight(enc, vec![n, k], raw).unwrap();

        let y1 = b1.tensor_to_f32_vec(&b1.matmul(&x, &w1).unwrap()).unwrap();
        let y4 = b4.tensor_to_f32_vec(&b4.matmul(&x, &w4).unwrap()).unwrap();
        assert_eq!(y1.len(), y4.len(), "{}: output length mismatch", enc.name());
        let diffs = y1
            .iter()
            .zip(&y4)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(
            diffs,
            0,
            "{}: 1T vs 4T matmul (m={m}, n={n}, k={k}) had {diffs} non-bit-exact outputs",
            enc.name()
        );
    }
}
