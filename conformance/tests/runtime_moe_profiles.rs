//! Runtime Milestone 5D.4 conformance suite: OLMoE sparse MoE execution profile
//! verification against an independent FP64 reference (full-projection Q/K
//! RMSNorm before head reshape & RoPE, unnormalized top-k weights, larger
//! expert topologies, mixed dense/packed encodings, grouped vs per-token
//! prefill, cached vs uncached parity, and thread-count determinism).
#![forbid(unsafe_code)]

use engine_backend::{Backend, BlockEncoding, KvCache, KvCacheConfig};
use engine_backend_cpu::{
    CpuBackend, CpuBackendConfig, CpuExecutionMode, CpuReferenceBackend, ThreadCount,
};
use engine_format::{
    write, DType, Limits, ModelMetadata, Provenance, TensorEncoding, TensorInput, TensorSource,
};
use engine_models::{DecoderModel, QkNormKind};
use engine_tensor::{bf16_bits_to_f32, decode_block_validated, BlockFieldType};
use serde_json::{json, Map};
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
                .wrapping_add(17);
            x ^= x >> 33;
            x = x.wrapping_mul(0xff51afd7ed558ccd);
            x ^= x >> 33;
            (((x >> 40) as f32) / ((1u64 << 24) as f32) - 0.5) * 2.0 * scale
        })
        .collect()
}

/// Independent FP64 mathematical reference for OLMoE:
/// - Full-projection Q/K RMSNorm (`[q_width]` / `[kv_width]`) BEFORE head reshape & RoPE
/// - Softmax-then-top-k routing with configurable `normalize_topk_weights` (false default for OLMoE)
type LayerRoutes = Vec<Vec<(usize, f64)>>;
type TensorEntry = (String, Vec<u64>, DType, TensorEncoding, Vec<u8>);

#[allow(clippy::too_many_arguments)]
fn independent_fp64_olmoe_forward(
    weights: &BTreeMap<String, Vec<f64>>,
    tokens: &[u32],
    layers: usize,
    hidden: usize,
    exp_inter: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    experts: usize,
    top_k: usize,
    normalize_topk: bool,
    vocab: usize,
    eps: f64,
    theta: f64,
) -> (Vec<f64>, Vec<LayerRoutes>) {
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

    let linear = |x: &[f64], w: &[f64], rows: usize, k: usize, n: usize| -> Vec<f64> {
        let mut out = vec![0.0f64; rows * n];
        for r in 0..rows {
            for c in 0..n {
                let mut acc = 0.0f64;
                for i in 0..k {
                    acc += x[r * k + i] * w[c * k + i];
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
        h[t * hidden..(t + 1) * hidden]
            .copy_from_slice(&emb[tid as usize * hidden..(tid as usize + 1) * hidden]);
    }

    let mut all_routes = Vec::with_capacity(layers);

    for l in 0..layers {
        let normed = rms_norm(
            &h,
            &weights[&format!("layers.{l}.attention_norm.weight")],
            hidden,
        );
        let q_proj = linear(
            &normed,
            &weights[&format!("layers.{l}.attention.query.weight")],
            seq_len,
            hidden,
            q_w,
        );
        let k_proj = linear(
            &normed,
            &weights[&format!("layers.{l}.attention.key.weight")],
            seq_len,
            hidden,
            kv_w,
        );
        let v = linear(
            &normed,
            &weights[&format!("layers.{l}.attention.value.weight")],
            seq_len,
            hidden,
            kv_w,
        );
        // Full-projection RMSNorm across the ENTIRE q_w / kv_w vector per token BEFORE head reshape!
        let mut q = rms_norm(
            &q_proj,
            &weights[&format!("layers.{l}.attention.query_norm.weight")],
            q_w,
        );
        let mut k = rms_norm(
            &k_proj,
            &weights[&format!("layers.{l}.attention.key_norm.weight")],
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
            seq_len,
            q_w,
            hidden,
        );
        for (hi, ao) in h.iter_mut().zip(&attn_out) {
            *hi += ao;
        }

        let ffn_in = rms_norm(&h, &weights[&format!("layers.{l}.ffn_norm.weight")], hidden);
        let r_logits = linear(
            &ffn_in,
            &weights[&format!("layers.{l}.moe.router.weight")],
            seq_len,
            hidden,
            experts,
        );

        let mut layer_routes = Vec::with_capacity(seq_len);
        let mut moe_out = vec![0.0f64; seq_len * hidden];
        for t in 0..seq_len {
            let row = &r_logits[t * experts..(t + 1) * experts];
            let max_v = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = row.iter().map(|&x| (x - max_v).exp()).collect();
            let sum_e: f64 = exps.iter().sum();
            let mut ranked: Vec<(usize, f64)> = exps
                .iter()
                .enumerate()
                .map(|(i, &e)| (i, e / sum_e))
                .collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            ranked.truncate(top_k);
            if normalize_topk {
                let s: f64 = ranked.iter().map(|&(_, w)| w).sum();
                for (_, w) in &mut ranked {
                    *w /= s;
                }
            }
            let x_tok = &ffn_in[t * hidden..(t + 1) * hidden];
            for &(eid, weight) in &ranked {
                let gate = linear(
                    x_tok,
                    &weights[&format!("layers.{l}.moe.experts.{eid}.gate.weight")],
                    1,
                    hidden,
                    exp_inter,
                );
                let up = linear(
                    x_tok,
                    &weights[&format!("layers.{l}.moe.experts.{eid}.up.weight")],
                    1,
                    hidden,
                    exp_inter,
                );
                let gated: Vec<f64> = gate
                    .iter()
                    .zip(&up)
                    .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                    .collect();
                let down = linear(
                    &gated,
                    &weights[&format!("layers.{l}.moe.experts.{eid}.down.weight")],
                    1,
                    exp_inter,
                    hidden,
                );
                for d in 0..hidden {
                    moe_out[t * hidden + d] += weight * down[d];
                }
            }
            layer_routes.push(ranked);
        }
        all_routes.push(layer_routes);
        for (hi, mo) in h.iter_mut().zip(&moe_out) {
            *hi += mo;
        }
    }

    let final_norm = rms_norm(&h, &weights["output_norm.weight"], hidden);
    let logits = linear(
        &final_norm,
        &weights["output.weight"],
        seq_len,
        hidden,
        vocab,
    );
    (logits, all_routes)
}

#[allow(clippy::too_many_arguments)]
fn build_olmoe_rif(
    layers: usize,
    vocab: usize,
    hidden: usize,
    exp_inter: usize,
    q_heads: usize,
    kv_heads: usize,
    experts: usize,
    top_k: usize,
    normalize_topk: bool,
    dense_dtype: DType,
    mixed_packed: bool,
) -> (Vec<u8>, BTreeMap<String, Vec<f64>>) {
    let head_dim = hidden / q_heads;
    let q_w = q_heads * head_dim;
    let kv_w = kv_heads * head_dim;

    let mut cfg = Map::new();
    cfg.insert("vocab_size".into(), json!(vocab));
    cfg.insert("hidden_size".into(), json!(hidden));
    cfg.insert("layer_count".into(), json!(layers));
    cfg.insert("max_position_embeddings".into(), json!(128));
    cfg.insert("tied_embeddings".into(), json!(false));
    cfg.insert(
        "attention".into(),
        json!({
            "causal": true,
            "query_heads": q_heads,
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
            "expert_count": experts,
            "experts_per_token": top_k,
            "expert_intermediate_size": exp_inter,
            "routing": {
                "function": "softmax",
                "selection": "top_k_after_scoring",
                "normalize_topk_weights": normalize_topk,
                "scale": 1.0,
                "router_bias": false
            },
            "expert_mlp": {"kind": "gated", "activation": "silu", "bias": false},
            "shared_experts": null
        }),
    );

    let mut entries: Vec<TensorEntry> = Vec::new();
    let mut ref_w = BTreeMap::new();
    let mut seed = 5000u64;

    let mut add = |name: String, shape: Vec<usize>, enc: TensorEncoding| {
        seed += 1;
        let (store_dt, bytes, dec) = match enc {
            TensorEncoding::Raw => {
                let count: usize = shape.iter().product();
                let vals = if shape.len() == 1 {
                    // Use non-uniform norm weights so full-projection vs per-head Q/K norm is unmistakable!
                    det_vec(count, seed, 0.5)
                        .into_iter()
                        .map(|x| 1.0 + x)
                        .collect()
                } else {
                    det_vec(count, seed, 0.35)
                };
                let b = encode_dense(dense_dtype, &vals);
                let d = decode_dense_to_f64(dense_dtype, &b);
                (dense_dtype, b, d)
            }
            TensorEncoding::Block(be) => {
                let b = encode_packed(be, &shape, seed);
                let d = decode_packed_to_f64(be, &shape, &b);
                (DType::F32, b, d)
            }
        };
        ref_w.insert(name.clone(), dec);
        entries.push((
            name,
            shape.into_iter().map(|d| d as u64).collect(),
            store_dt,
            enc,
            bytes,
        ));
    };

    let attn_enc = if mixed_packed {
        TensorEncoding::Block(BlockEncoding::Q4_K)
    } else {
        TensorEncoding::Raw
    };
    let v_enc = if mixed_packed {
        TensorEncoding::Block(BlockEncoding::Q6_K)
    } else {
        TensorEncoding::Raw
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

    add(
        "token_embedding.weight".into(),
        vec![vocab, hidden],
        emb_enc,
    );
    add("output.weight".into(), vec![vocab, hidden], out_enc);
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
            attn_enc,
        );
        add(
            format!("layers.{l}.attention.key.weight"),
            vec![kv_w, hidden],
            attn_enc,
        );
        add(
            format!("layers.{l}.attention.value.weight"),
            vec![kv_w, hidden],
            v_enc,
        );
        add(
            format!("layers.{l}.attention.output.weight"),
            vec![hidden, q_w],
            attn_enc,
        );
        add(
            format!("layers.{l}.attention.query_norm.weight"),
            vec![q_w],
            TensorEncoding::Raw,
        );
        add(
            format!("layers.{l}.attention.key_norm.weight"),
            vec![kv_w],
            TensorEncoding::Raw,
        );
        add(
            format!("layers.{l}.moe.router.weight"),
            vec![experts, hidden],
            TensorEncoding::Raw,
        );
        for e in 0..experts {
            let gu_enc = if mixed_packed {
                TensorEncoding::Block(BlockEncoding::Q4_K)
            } else {
                TensorEncoding::Raw
            };
            let dn_enc = if mixed_packed {
                TensorEncoding::Block(BlockEncoding::Q6_K)
            } else {
                TensorEncoding::Raw
            };
            add(
                format!("layers.{l}.moe.experts.{e}.gate.weight"),
                vec![exp_inter, hidden],
                gu_enc,
            );
            add(
                format!("layers.{l}.moe.experts.{e}.up.weight"),
                vec![exp_inter, hidden],
                gu_enc,
            );
            add(
                format!("layers.{l}.moe.experts.{e}.down.weight"),
                vec![hidden, exp_inter],
                dn_enc,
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
    (out, ref_w)
}

#[test]
fn olmoe_full_projection_qk_norm_and_unnormalized_topk_match_fp64_reference() {
    let tokens = [2u32, 7, 1, 13, 5];
    let (layers, vocab, hidden, exp_inter, q_heads, kv_heads, head_dim, experts, top_k) =
        (2, 24, 32, 24, 4, 4, 8, 8, 3);

    for (dtype, normalize_topk) in [
        (DType::F32, false),
        (DType::BF16, false),
        (DType::F32, true),
    ] {
        let (rif, ref_w) = build_olmoe_rif(
            layers,
            vocab,
            hidden,
            exp_inter,
            q_heads,
            kv_heads,
            experts,
            top_k,
            normalize_topk,
            dtype,
            false,
        );
        let (ref_logits, ref_routes) = independent_fp64_olmoe_forward(
            &ref_w,
            &tokens,
            layers,
            hidden,
            exp_inter,
            q_heads,
            kv_heads,
            head_dim,
            experts,
            top_k,
            normalize_topk,
            vocab,
            1e-5,
            10_000.0,
        );

        let scalar = DecoderModel::load_from_bytes(&rif, CpuReferenceBackend::new()).unwrap();
        assert_eq!(
            scalar.config().qk_norm,
            QkNormKind::FullProjectionRmsBeforeRope
        );
        let mut traces = Vec::new();
        let scalar_logits = scalar
            .forward_observed_logits_with_routing(
                &tokens,
                |_, _, _| {},
                |tr| traces.push(tr),
                |_, _, _, _| {},
            )
            .unwrap();
        let max_err_scalar = scalar_logits
            .iter()
            .zip(&ref_logits)
            .map(|(&a, &b)| (f64::from(a) - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_err_scalar < 5e-5,
            "OLMoE {dtype:?} norm={normalize_topk} scalar max_err={max_err_scalar}"
        );

        // Verify routing agreement and unnormalized weight sums (< 1.0 when normalize_topk=false)
        assert_eq!(traces.len(), layers);
        for (l, tr) in traces.iter().enumerate() {
            for t in 0..tokens.len() {
                let ref_ids: Vec<usize> = ref_routes[l][t].iter().map(|&(e, _)| e).collect();
                assert_eq!(tr.selected_experts[t], ref_ids);
                if !normalize_topk {
                    assert!(
                        tr.weight_sums[t] < 0.95 && tr.weight_sums[t] > 0.0,
                        "unnormalized top-3 of 8 weights must sum < 1.0, got {}",
                        tr.weight_sums[t]
                    );
                } else {
                    assert!((tr.weight_sums[t] - 1.0).abs() < 1e-5);
                }
            }
        }

        // Grouped prefill vs per-token reference parity on final position logits
        let per_tok_last = scalar.forward_moe_per_token_last_logits(&tokens).unwrap();
        let scalar_last = &scalar_logits[(tokens.len() - 1) * vocab..];
        let max_grp_diff = scalar_last
            .iter()
            .zip(&per_tok_last)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_grp_diff < 1e-5,
            "OLMoE grouped vs per-token diff={max_grp_diff}"
        );

        // SIMD 1T vs 4T bit-exact + cached vs uncached parity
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
        assert_eq!(l1, l4, "OLMoE SIMD 1T vs 4T must be bit-exact");

        let mut cache = simd_4t
            .create_kv_cache(Some(32), KvCacheConfig::default())
            .unwrap();
        let _ = simd_4t.prefill(&tokens[..3], &mut cache).unwrap();
        let mut last = Vec::new();
        for &tok in &tokens[3..] {
            last = simd_4t.decode_token(tok, &mut cache).unwrap();
        }
        assert_eq!(cache.seq_len(), tokens.len());
        let uncached_last = &l4[(tokens.len() - 1) * vocab..];
        let cache_diff = last
            .iter()
            .zip(uncached_last)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            cache_diff < 2e-5,
            "OLMoE cached vs uncached diff={cache_diff}"
        );
    }
}

#[test]
fn olmoe_16_expert_top4_mixed_q4k_q6k_matches_independent_decoded_reference() {
    let tokens = [0u32, 4, 8, 12];
    // Hidden=256 (multiple of 256 for Q4_K / Q6_K), 4 heads d=64, 16 experts top-4
    let (layers, vocab, hidden, exp_inter, q_heads, kv_heads, head_dim, experts, top_k) =
        (1, 16, 256, 256, 4, 4, 64, 16, 4);

    let (rif, ref_w) = build_olmoe_rif(
        layers,
        vocab,
        hidden,
        exp_inter,
        q_heads,
        kv_heads,
        experts,
        top_k,
        false,
        DType::F32,
        true,
    );
    let (ref_logits, ref_routes) = independent_fp64_olmoe_forward(
        &ref_w, &tokens, layers, hidden, exp_inter, q_heads, kv_heads, head_dim, experts, top_k,
        false, vocab, 1e-5, 10_000.0,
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
    let mut traces = Vec::new();
    let l1 = simd_1t
        .forward_observed_logits_with_routing(
            &tokens,
            |_, _, _| {},
            |tr| traces.push(tr),
            |_, _, _, _| {},
        )
        .unwrap();
    let l4 = simd_4t
        .backend()
        .tensor_to_f32_vec(&simd_4t.forward(&tokens).unwrap())
        .unwrap();

    assert_eq!(l1, l4, "OLMoE Q4_K/Q6_K 1T vs 4T must be bit-exact");
    for t in 0..tokens.len() {
        let expected: Vec<usize> = ref_routes[0][t].iter().map(|&(e, _)| e).collect();
        assert_eq!(traces[0].selected_experts[t], expected);
    }
    let max_err = l1
        .iter()
        .zip(&ref_logits)
        .map(|(&a, &b)| (f64::from(a) - b).abs())
        .fold(0.0f64, f64::max);
    let max_ref_mag = ref_logits.iter().map(|v| v.abs()).fold(1.0f64, f64::max);
    let rel_err = max_err / max_ref_mag;
    assert!(
        max_err < 5e-4 && rel_err < 1e-5,
        "OLMoE 16E/top-4 Q4_K+Q6_K vs FP64 ref max_err={max_err}, rel_err={rel_err}"
    );
}
