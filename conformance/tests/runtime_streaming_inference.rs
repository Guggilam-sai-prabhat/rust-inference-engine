//! Runtime Milestone 5D.2.1 streaming inference qualification tests:
//! bit-exact parity across Resident, Mapped, Streaming (sync, async prefetch,
//! full-tensor, range-embedding + tiled-vocab, operator-group sequential fallback),
//! and Hybrid (StablePinned & LRU) over all 3 dense dtypes, all 10 RIF 1.1 block
//! encodings, tied & untied models, Llama & Dhir architectures, cached & uncached
//! execution, standard & tiled attention, 1T/2T/4T determinism, prefill layer
//! amortization, deterministic prefetch deduplication, fault injection, atomic KV
//! cache rollback, recoverable retry, fatal corruption invalidation, and clean
//! worker shutdown.
#![forbid(unsafe_code)]

use engine_backend::{BlockEncoding, KvCache, KvCacheConfig};
use engine_backend_cpu::{
    CpuAttentionAlgorithm, CpuBackend, CpuBackendConfig, CpuExecutionMode, CpuKvCacheLayout,
    CpuReferenceBackend,
};
use engine_format::{
    write, DType, Error as FormatError, Index, Limits, ModelIdentity, ModelMetadata, Provenance,
    RifReader, SharedBytes, TensorEncoding, TensorInput, TensorSource, WeightSource,
    WeightSourceKind,
};
use engine_models::{DecoderModel, HybridCachePolicy, VocabStreamingMode, WeightResidencyConfig};
use engine_tensor::BlockFieldType;
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::io;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};

fn det_f32(seed: u64, idx: usize) -> f32 {
    let mut x = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add((idx as u64).wrapping_mul(1442695040888963407))
        .wrapping_add(1);
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51afd7ed558ccd);
    x ^= x >> 33;
    let unit = ((x >> 40) as f32) / ((1u64 << 24) as f32);
    (unit - 0.5) * 0.35
}

fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127;
    let frac = bits & 0x007f_ffff;
    if exp < -14 {
        sign
    } else if exp > 15 {
        sign | 0x7c00
    } else {
        let e = ((exp + 15) as u16) << 10;
        let f = (frac >> 13) as u16;
        sign | e | f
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
        other => panic!("unsupported test dtype {other}"),
    }
}

fn encode_valid_packed(enc: BlockEncoding, shape: &[usize], seed: u64) -> Vec<u8> {
    let spec = enc.spec();
    let total_bytes = enc.checked_payload_bytes(shape).unwrap();
    let blocks = total_bytes / spec.bytes;
    let mut out = vec![0u8; total_bytes];
    let mut s = seed ^ u64::from(enc.id());
    let mut next_u8 = || -> u8 {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 56) as u8
    };
    let finite_scale = f32_to_f16_bits(0.012).to_le_bytes();
    for b in 0..blocks {
        let blk = &mut out[b * spec.bytes..(b + 1) * spec.bytes];
        for byte in blk.iter_mut() {
            *byte = next_u8();
        }
        for field in spec.fields {
            if field.field_type == BlockFieldType::F16 {
                for i in 0..field.count {
                    let off = field.offset + i * 2;
                    blk[off..off + 2].copy_from_slice(&finite_scale);
                }
            }
        }
    }
    out
}

/// Build a model covering ALL 3 dense dtypes (`F32`, `F16`, `BF16`) and ALL 10
/// RIF 1.1 block encodings (`Q4_0`..`Q6_K`) across linear & embedding roles.
fn build_all_encodings_model(dhir: bool, tied: bool) -> Vec<u8> {
    let layers = 3usize;
    let vocab = 192usize; // multiple of 64 to exercise multi-tile vocab streaming
    let hidden = 256usize; // multiple of 256 so all K-quants fit!
    let intermediate = 256usize;
    let q_heads = 4usize;
    let kv_heads = 2usize;
    let head_dim = hidden / q_heads;
    let q_width = q_heads * head_dim;
    let kv_width = kv_heads * head_dim;

    // Cycle through all 10 packed encodings + 3 dense dtypes across the 21 layer matrices!
    let matrix_encs: [(DType, TensorEncoding); 13] = [
        (DType::F32, TensorEncoding::Raw),
        (DType::F16, TensorEncoding::Raw),
        (DType::BF16, TensorEncoding::Raw),
        (DType::F32, TensorEncoding::Block(BlockEncoding::Q4_0)),
        (DType::F32, TensorEncoding::Block(BlockEncoding::Q4_1)),
        (DType::F32, TensorEncoding::Block(BlockEncoding::Q5_0)),
        (DType::F32, TensorEncoding::Block(BlockEncoding::Q5_1)),
        (DType::F32, TensorEncoding::Block(BlockEncoding::Q8_0)),
        (DType::F32, TensorEncoding::Block(BlockEncoding::Q2_K)),
        (DType::F32, TensorEncoding::Block(BlockEncoding::Q3_K)),
        (DType::F32, TensorEncoding::Block(BlockEncoding::Q4_K)),
        (DType::F32, TensorEncoding::Block(BlockEncoding::Q5_K)),
        (DType::F32, TensorEncoding::Block(BlockEncoding::Q6_K)),
    ];

    let emb_enc = if dhir {
        (DType::BF16, TensorEncoding::Raw)
    } else {
        (DType::F32, TensorEncoding::Block(BlockEncoding::Q6_K))
    };
    let out_enc = if tied {
        emb_enc
    } else {
        (DType::F32, TensorEncoding::Block(BlockEncoding::Q4_K))
    };

    let mut defs: Vec<(String, Vec<u64>, DType, TensorEncoding, bool)> = vec![
        (
            "token_embedding.weight".into(),
            vec![vocab as u64, hidden as u64],
            emb_enc.0,
            emb_enc.1,
            false,
        ),
        (
            "output.weight".into(),
            vec![vocab as u64, hidden as u64],
            out_enc.0,
            out_enc.1,
            tied,
        ),
        (
            "output_norm.weight".into(),
            vec![hidden as u64],
            DType::F32,
            TensorEncoding::Raw,
            false,
        ),
    ];

    let mut enc_idx = 0usize;
    let mut next_enc = || {
        let pick = matrix_encs[enc_idx % matrix_encs.len()];
        enc_idx += 1;
        pick
    };

    for l in 0..layers {
        let norm_dt = match l % 3 {
            0 => DType::F32,
            1 => DType::F16,
            _ => DType::BF16,
        };
        defs.push((
            format!("layers.{l}.attention_norm.weight"),
            vec![hidden as u64],
            norm_dt,
            TensorEncoding::Raw,
            false,
        ));
        defs.push((
            format!("layers.{l}.ffn_norm.weight"),
            vec![hidden as u64],
            norm_dt,
            TensorEncoding::Raw,
            false,
        ));
        for (suffix, shape) in [
            (
                "attention.query.weight",
                vec![q_width as u64, hidden as u64],
            ),
            ("attention.key.weight", vec![kv_width as u64, hidden as u64]),
            (
                "attention.value.weight",
                vec![kv_width as u64, hidden as u64],
            ),
            (
                "attention.output.weight",
                vec![hidden as u64, q_width as u64],
            ),
            ("ffn.gate.weight", vec![intermediate as u64, hidden as u64]),
            ("ffn.up.weight", vec![intermediate as u64, hidden as u64]),
            ("ffn.down.weight", vec![hidden as u64, intermediate as u64]),
        ] {
            let (dt, enc) = next_enc();
            defs.push((format!("layers.{l}.{suffix}"), shape, dt, enc, false));
        }
        if dhir {
            defs.push((
                format!("layers.{l}.attention.query_norm.weight"),
                vec![head_dim as u64],
                DType::F32,
                TensorEncoding::Raw,
                false,
            ));
            defs.push((
                format!("layers.{l}.attention.key_norm.weight"),
                vec![head_dim as u64],
                DType::BF16,
                TensorEncoding::Raw,
                false,
            ));
        }
    }
    defs.sort_by(|a, b| a.0.cmp(&b.0));

    let emb_id = defs
        .iter()
        .position(|(n, ..)| n == "token_embedding.weight")
        .unwrap() as u32
        + 1;

    let mut payloads = Vec::with_capacity(defs.len());
    for (idx, (_, shape, dtype, enc, is_alias)) in defs.iter().enumerate() {
        if *is_alias {
            payloads.push(Vec::new());
            continue;
        }
        let shape_u: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
        match enc {
            TensorEncoding::Raw => {
                let n: usize = shape_u.iter().product();
                let vals: Vec<f32> = (0..n).map(|k| det_f32(500 + idx as u64, k)).collect();
                payloads.push(encode_dense(*dtype, &vals));
            }
            TensorEncoding::Block(block) => {
                payloads.push(encode_valid_packed(*block, &shape_u, 900 + idx as u64));
            }
        }
    }

    let mut slices: Vec<&[u8]> = payloads.iter().map(Vec::as_slice).collect();
    let mut inputs: Vec<TensorInput<'_>> = defs
        .iter()
        .enumerate()
        .zip(slices.iter_mut())
        .map(
            |((idx, (name, shape, dtype, enc, is_alias)), slice)| TensorInput {
                id: idx as u32 + 1,
                name: name.as_str(),
                dtype: *dtype,
                encoding: *enc,
                shape: shape.as_slice(),
                source: if *is_alias {
                    TensorSource::Shared(emb_id)
                } else {
                    TensorSource::Data(slice)
                },
            },
        )
        .collect();

    let cfg: Map<String, Value> = serde_json::from_value(json!({
        "vocab_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": intermediate,
        "layer_count": layers,
        "max_position_embeddings": 128,
        "attention": {
            "causal": true,
            "query_heads": q_heads,
            "kv_heads": kv_heads,
            "head_dim": head_dim,
            "bias": false,
            "dropout": 0.0,
            "qk_norm": if dhir { "per_head_rms_before_rope" } else { "none" }
        },
        "rope": {
            "theta": 1000000.0,
            "layout": "split_half",
            "type": "default",
            "parameters": null
        },
        "normalization": {
            "kind": "rms",
            "epsilon": 1e-6,
            "placement": "pre_sublayer"
        },
        "mlp": {
            "kind": "gated",
            "activation": "silu",
            "bias": false
        },
        "tied_embeddings": tied
    }))
    .unwrap();

    let metadata = ModelMetadata {
        architecture: if dhir {
            "org.rif.dhir".into()
        } else {
            "org.rif.llama".into()
        },
        configuration_version: if dhir { 1 } else { 2 },
        configuration: cfg,
        provenance: Provenance::default(),
    };
    let mut out = Vec::new();
    write(&mut out, &metadata, &mut inputs, &mut [], Limits::default()).unwrap();
    out
}

fn assert_bit_exact(label: &str, expected: &[f32], actual: &[f32]) {
    assert_eq!(expected.len(), actual.len(), "{label}: length mismatch");
    for (idx, (&a, &b)) in expected.iter().zip(actual.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{label}: mismatch at index {idx}: expected {a} ({:#x}), got {b} ({:#x})",
            a.to_bits(),
            b.to_bits()
        );
    }
}

#[test]
fn all_residency_modes_match_resident_bit_for_bit_across_encodings_architectures_and_threads() {
    let dir = tempfile::tempdir().unwrap();
    for (label, dhir, tied) in [
        ("dhir_tied_bf16_and_10_quants", true, true),
        ("llama_untied_q6k_q4k_and_10_quants", false, false),
    ] {
        let bytes = build_all_encodings_model(dhir, tied);
        let rif_path = dir.path().join(format!("{label}.rif"));
        std::fs::write(&rif_path, &bytes).unwrap();

        let prompt = [1u32, 7, 15, 31, 63, 127, 42, 99];
        let decode_toks = [5u32, 12, 88, 150];

        for (mode_name, backend_fn) in [
            (
                "scalar",
                Box::new(CpuBackend::scalar) as Box<dyn Fn() -> CpuBackend>,
            ),
            (
                "simd_1t_std",
                Box::new(|| {
                    CpuBackend::with_config(
                        CpuBackendConfig::default()
                            .with_mode(CpuExecutionMode::Optimized)
                            .with_threads(1)
                            .with_kv_cache_layout(CpuKvCacheLayout::HeadMajor)
                            .with_attention_algorithm(CpuAttentionAlgorithm::SimdStandard),
                    )
                }),
            ),
            (
                "simd_4t_tiled",
                Box::new(|| {
                    CpuBackend::with_config(
                        CpuBackendConfig::default()
                            .with_mode(CpuExecutionMode::Optimized)
                            .with_threads(4)
                            .with_kv_cache_layout(CpuKvCacheLayout::HeadMajor)
                            .with_attention_algorithm(CpuAttentionAlgorithm::SimdTiled)
                            .with_attention_tile_size(16),
                    )
                }),
            ),
        ] {
            let resident = DecoderModel::load_from_path_with_residency(
                &rif_path,
                Limits::default(),
                Some(dir.path()),
                &WeightResidencyConfig::resident(),
                backend_fn(),
            )
            .unwrap();
            let total_wt = resident.unique_weight_bytes();

            // Reference resident prefill + 4 decode steps + uncached full forward.
            let mut kv_ref = resident
                .create_kv_cache(Some(32), KvCacheConfig::default())
                .unwrap();
            let ref_pre = resident.prefill(&prompt, &mut kv_ref).unwrap();
            let mut ref_dec = Vec::new();
            for &t in &decode_toks {
                ref_dec.push(resident.decode_token(t, &mut kv_ref).unwrap());
            }
            let ref_uncached = resident.forward_last_logits(&prompt).unwrap();

            // Compute exact sub-layer operator budget (< 1 complete layer) and mid budget (< total weights).
            let mid_budget = (total_wt * 55) / 100;
            let op_budget = 320 * 1024; // strictly < largest_layer (567 KiB), >= largest single op + 4 KiB io_buffer

            let configs: Vec<(&str, WeightResidencyConfig)> = vec![
                ("mapped_snapshot", WeightResidencyConfig::mapped()),
                (
                    "stream_sync_full_vocab",
                    WeightResidencyConfig::streaming(mid_budget)
                        .with_prefetch_depth(0)
                        .with_io_buffer_bytes(4096)
                        .with_full_tensor_embedding_and_vocab(),
                ),
                (
                    "stream_sync_range_tiled",
                    WeightResidencyConfig::streaming(mid_budget)
                        .with_prefetch_depth(0)
                        .with_io_buffer_bytes(4096)
                        .with_range_embedding_lookup(true)
                        .with_vocab_streaming_mode(VocabStreamingMode::ForceTiled)
                        .with_vocab_tile_rows(64),
                ),
                (
                    "stream_prefetch_depth1",
                    WeightResidencyConfig::streaming(mid_budget)
                        .with_prefetch_depth(1)
                        .with_io_buffer_bytes(4096),
                ),
                (
                    "stream_operator_group_fallback",
                    WeightResidencyConfig::streaming(op_budget)
                        .with_prefetch_depth(1)
                        .with_io_buffer_bytes(4096)
                        .with_vocab_streaming_mode(VocabStreamingMode::Auto),
                ),
                (
                    "hybrid_stable_pinned",
                    WeightResidencyConfig::hybrid(mid_budget)
                        .with_hybrid_cache_policy(HybridCachePolicy::StablePinned)
                        .with_prefetch_depth(1)
                        .with_io_buffer_bytes(4096),
                ),
                (
                    "hybrid_lru",
                    WeightResidencyConfig::hybrid(mid_budget)
                        .with_hybrid_cache_policy(HybridCachePolicy::Lru)
                        .with_prefetch_depth(0)
                        .with_io_buffer_bytes(4096),
                ),
            ];

            for (cfg_name, rcfg) in configs {
                let model = DecoderModel::load_from_path_with_residency(
                    &rif_path,
                    Limits::default(),
                    Some(dir.path()),
                    &rcfg,
                    backend_fn(),
                )
                .unwrap_or_else(|e| panic!("{label}/{mode_name}/{cfg_name} load failed: {e}"));
                assert_eq!(model.has_shared_output_owner(), tied);

                // Prefill amortization check: multi-token prompt must NOT reload layers per token!
                model.reset_residency_counters();
                let mut kv = model
                    .create_kv_cache(Some(32), KvCacheConfig::default())
                    .unwrap();
                let pre = model.prefill(&prompt, &mut kv).unwrap();
                let pre_stats = model.residency_stats();
                if rcfg.policy != engine_models::WeightResidencyPolicy::Mapped {
                    let max_expected_bytes = pre_stats.total_logical_weight_bytes + 64 * 64;
                    assert!(
                        pre_stats.user_space_bytes_read <= max_expected_bytes,
                        "{label}/{cfg_name}: prefill read {} B > logical model {} B (reloaded per token!)",
                        pre_stats.user_space_bytes_read,
                        pre_stats.total_logical_weight_bytes
                    );
                }

                assert_bit_exact(
                    &format!("{label}/{mode_name}/{cfg_name}/prefill"),
                    &ref_pre,
                    &pre,
                );

                for (step, &t) in decode_toks.iter().enumerate() {
                    let dec = model.decode_token(t, &mut kv).unwrap();
                    assert_bit_exact(
                        &format!("{label}/{mode_name}/{cfg_name}/decode_{step}"),
                        &ref_dec[step],
                        &dec,
                    );
                }

                // Uncached parity & repeated inference check!
                let unc = model.forward_last_logits(&prompt).unwrap();
                assert_bit_exact(
                    &format!("{label}/{mode_name}/{cfg_name}/uncached"),
                    &ref_uncached,
                    &unc,
                );

                // Repeated request after KV reset must stay bit-exact and leak zero leases/reservations!
                kv.reset();
                let pre2 = model.prefill(&prompt, &mut kv).unwrap();
                assert_bit_exact(
                    &format!("{label}/{mode_name}/{cfg_name}/repeat"),
                    &ref_pre,
                    &pre2,
                );

                let final_stats = model.residency_stats();
                assert_eq!(final_stats.active_leased_bytes, 0);
                assert_eq!(final_stats.in_flight_reserved_bytes, 0);
                if let Some(budget) = rcfg.weight_memory_budget {
                    assert!(
                        final_stats.peak_explicitly_resident_bytes <= budget,
                        "{label}/{cfg_name}: peak {} > budget {budget}",
                        final_stats.peak_explicitly_resident_bytes
                    );
                }
            }
        }
    }
}

/// Deterministic fault-injecting & synchronization-gating `WeightSource` for
/// testing KV rollback, prefetch failure propagation, fatal corruption
/// invalidation, and foreground/background read deduplication with zero sleeps.
#[derive(Debug)]
struct ControlledWeightSource {
    inner: Arc<dyn WeightSource>,
    fail_once_owner: Mutex<Option<(u32, bool)>>, // (owner_id, fatal_truncation)
    read_counts: Mutex<HashMap<u32, usize>>,
    gate_owner: Mutex<Option<u32>>,
    gate_entered: Arc<(Mutex<bool>, Condvar)>,
    gate_release: Arc<(Mutex<bool>, Condvar)>,
}

impl ControlledWeightSource {
    fn new(inner: Arc<dyn WeightSource>) -> Arc<Self> {
        Arc::new(Self {
            inner,
            fail_once_owner: Mutex::new(None),
            read_counts: Mutex::new(HashMap::new()),
            gate_owner: Mutex::new(None),
            gate_entered: Arc::new((Mutex::new(false), Condvar::new())),
            gate_release: Arc::new((Mutex::new(false), Condvar::new())),
        })
    }

    fn inject_fail_once(&self, owner_id: u32, fatal_truncation: bool) {
        *self.fail_once_owner.lock().unwrap() = Some((owner_id, fatal_truncation));
    }

    fn set_gate(&self, owner_id: Option<u32>) {
        *self.gate_entered.0.lock().unwrap() = false;
        *self.gate_release.0.lock().unwrap() = false;
        *self.gate_owner.lock().unwrap() = owner_id;
    }

    fn wait_until_gate_entered(&self) {
        let mut g = self.gate_entered.0.lock().unwrap();
        while !*g {
            g = self.gate_entered.1.wait(g).unwrap();
        }
    }

    fn release_gate(&self) {
        let mut g = self.gate_release.0.lock().unwrap();
        *g = true;
        self.gate_release.1.notify_all();
    }

    fn read_count(&self, owner_id: u32) -> usize {
        self.read_counts
            .lock()
            .unwrap()
            .get(&owner_id)
            .copied()
            .unwrap_or(0)
    }

    fn reset_counts(&self) {
        self.read_counts.lock().unwrap().clear();
    }
}

impl WeightSource for ControlledWeightSource {
    fn model_identity(&self) -> &ModelIdentity {
        self.inner.model_identity()
    }
    fn index(&self) -> &Index {
        self.inner.index()
    }
    fn read_tensor_range_into(
        &self,
        tensor_id: u32,
        relative_range: Range<u64>,
        dst: &mut [u8],
    ) -> std::result::Result<(), FormatError> {
        let owner_id = self.inner.resolve_owner(tensor_id)?;
        // Optional deterministic gate for concurrency/dedup tests.
        let should_gate = self
            .gate_owner
            .lock()
            .unwrap()
            .is_some_and(|id| id == owner_id);
        if should_gate {
            {
                let mut entered = self.gate_entered.0.lock().unwrap();
                *entered = true;
                self.gate_entered.1.notify_all();
            }
            let mut rel = self.gate_release.0.lock().unwrap();
            while !*rel {
                rel = self.gate_release.1.wait(rel).unwrap();
            }
        }
        // Optional injected fault on specific owner.
        {
            let mut fail = self.fail_once_owner.lock().unwrap();
            if let Some((target, fatal)) = *fail {
                if target == owner_id {
                    *fail = None;
                    return if fatal {
                        Err(FormatError::Truncated)
                    } else {
                        Err(FormatError::Io(io::Error::new(
                            io::ErrorKind::TimedOut,
                            "injected transient read error",
                        )))
                    };
                }
            }
        }
        *self
            .read_counts
            .lock()
            .unwrap()
            .entry(owner_id)
            .or_insert(0) += 1;
        self.inner
            .read_tensor_range_into(tensor_id, relative_range, dst)
    }
}

#[test]
fn streaming_io_failures_rollback_kv_cache_atomically_and_invalidate_on_corruption() {
    let bytes = build_all_encodings_model(true, true);
    let base: Arc<dyn WeightSource> = Arc::new(
        RifReader::from_owned_bytes(SharedBytes::from_vec(bytes.clone()), Limits::default())
            .unwrap()
            .into_weight_source(WeightSourceKind::OwnedBytes),
    );

    // Reference outputs for exact retry verification.
    let ref_model = DecoderModel::load_from_weight_source(
        Arc::clone(&base),
        &WeightResidencyConfig::resident(),
        CpuReferenceBackend::new(),
    )
    .unwrap();
    let prompt = [1u32, 4, 9, 16, 25, 36];
    let mut ref_kv = ref_model
        .create_kv_cache(Some(32), KvCacheConfig::default())
        .unwrap();
    let ref_pre = ref_model.prefill(&prompt, &mut ref_kv).unwrap();
    let ref_dec = ref_model.decode_token(49, &mut ref_kv).unwrap();

    // Test recoverable I/O failures at EVERY critical boundary in OperatorGroup streaming
    // (before Q/K/V, after attention on attn_o, during Gate/Up, and during output projection)!
    let controlled = ControlledWeightSource::new(Arc::clone(&base));
    let op_budget = 320 * 1024; // strictly < largest_layer (567 KiB), >= largest single op + 4 KiB I/O buffer
    let model = DecoderModel::load_from_weight_source(
        controlled.clone(),
        &WeightResidencyConfig::streaming(op_budget)
            .with_io_buffer_bytes(4096)
            .with_prefetch_depth(0),
        CpuReferenceBackend::new(),
    )
    .unwrap();

    let owner_of = |name: &str| {
        let t = base.index().tensor_by_name(name).unwrap();
        t.shared_with.unwrap_or(t.id)
    };

    // 1. Mid-prefill failure rolls KV cache back to 0 cleanly, then retry succeeds bit-exact!
    let mut kv = model
        .create_kv_cache(Some(32), KvCacheConfig::default())
        .unwrap();
    controlled.inject_fail_once(owner_of("layers.1.attention.query.weight"), false);
    assert!(model.prefill(&prompt, &mut kv).is_err());
    assert_eq!(
        kv.seq_len(),
        0,
        "prefill failure must roll back KV cache to 0"
    );
    assert_eq!(model.residency_stats().in_flight_reserved_bytes, 0);
    assert_eq!(model.residency_stats().active_leased_bytes, 0);
    let pre = model.prefill(&prompt, &mut kv).unwrap();
    assert_bit_exact("prefill_after_rollback", &ref_pre, &pre);
    assert_eq!(kv.seq_len(), prompt.len());

    // 2. Decode failures at each boundary: before Q/K/V, after attention (output proj),
    //    during Gate/Up, and during vocabulary output projection.
    for role in [
        "layers.1.attention.query.weight",
        "layers.1.attention.output.weight",
        "layers.1.ffn.up.weight",
        "output.weight",
    ] {
        controlled.inject_fail_once(owner_of(role), false);
        assert!(
            model.decode_token(49, &mut kv).is_err(),
            "expected decode failure on {role}"
        );
        assert_eq!(
            kv.seq_len(),
            prompt.len(),
            "KV length must roll back cleanly after failure on {role}"
        );
        assert_eq!(model.residency_stats().in_flight_reserved_bytes, 0);
        assert_eq!(model.residency_stats().active_leased_bytes, 0);
    }

    // Retry decode after all four rollbacks must match reference bit-for-bit!
    let dec = model.decode_token(49, &mut kv).unwrap();
    assert_bit_exact("decode_after_all_rollbacks", &ref_dec, &dec);
    assert_eq!(kv.seq_len(), prompt.len() + 1);

    // 3. Prefetch failure propagation + KV rollback (FullLayer streaming with prefetch depth 1).
    let prefetch_ctrl = ControlledWeightSource::new(Arc::clone(&base));
    let pf_budget = (ref_model.unique_weight_bytes() * 75) / 100;
    let pf_model = DecoderModel::load_from_weight_source(
        prefetch_ctrl.clone(),
        &WeightResidencyConfig::streaming(pf_budget)
            .with_io_buffer_bytes(4096)
            .with_prefetch_depth(1),
        CpuReferenceBackend::new(),
    )
    .unwrap();
    let mut pf_kv = pf_model
        .create_kv_cache(Some(32), KvCacheConfig::default())
        .unwrap();
    prefetch_ctrl.inject_fail_once(owner_of("layers.2.ffn.down.weight"), false);
    assert!(pf_model.prefill(&prompt, &mut pf_kv).is_err());
    assert_eq!(pf_kv.seq_len(), 0);
    assert_eq!(pf_model.residency_stats().in_flight_reserved_bytes, 0);
    let pf_pre = pf_model.prefill(&prompt, &mut pf_kv).unwrap();
    assert_bit_exact("prefetch_retry_after_rollback", &ref_pre, &pf_pre);

    // 4. Fatal corruption (Truncation) MUST invalidate the session permanently!
    prefetch_ctrl.inject_fail_once(owner_of("layers.1.attention.key.weight"), true);
    assert!(pf_model.decode_token(49, &mut pf_kv).is_err());
    assert_eq!(pf_kv.seq_len(), prompt.len());
    // Subsequent call must fail immediately because the session is invalidated.
    let err = pf_model.decode_token(49, &mut pf_kv).unwrap_err();
    assert!(
        err.to_string().contains("invalidated"),
        "expected invalidated session error, got: {err}"
    );
}

#[test]
fn deterministic_prefetch_deduplication_and_clean_shutdown() {
    let bytes = build_all_encodings_model(true, true);
    let base: Arc<dyn WeightSource> = Arc::new(
        RifReader::from_owned_bytes(SharedBytes::from_vec(bytes), Limits::default())
            .unwrap()
            .into_weight_source(WeightSourceKind::OwnedBytes),
    );
    let controlled = ControlledWeightSource::new(Arc::clone(&base));
    let budget = (base.model_identity().file_len * 75) / 100;
    let model = DecoderModel::load_from_weight_source(
        controlled.clone(),
        &WeightResidencyConfig::streaming(budget)
            .with_io_buffer_bytes(4096)
            .with_prefetch_depth(1),
        CpuReferenceBackend::new(),
    )
    .unwrap();
    let mgr = Arc::clone(model.residency_manager().unwrap());
    let layer1_owners = mgr.plan().layers[1].unique_owners.clone();
    let target_owner = layer1_owners[0];

    // Hold background prefetch inside `read_tensor_range_into` on `target_owner`
    // while foreground concurrently acquires layer 1: MUST deduplicate (1 read only!).
    controlled.reset_counts();
    controlled.set_gate(Some(target_owner));
    mgr.schedule_prefetch(layer1_owners.clone());
    controlled.wait_until_gate_entered();

    // Release gate on a helper thread once foreground starts waiting, or release right
    // after foreground thread is spawned.
    let release_ctrl = Arc::clone(&controlled);
    let fg_done = Arc::new(AtomicBool::new(false));
    let fg_done_bg = Arc::clone(&fg_done);
    let releaser = std::thread::spawn(move || {
        // Yield briefly to let foreground enter `waiter.wait()` on the in-flight prefetch.
        for _ in 0..32 {
            std::thread::yield_now();
        }
        assert!(!fg_done_bg.load(Ordering::Acquire));
        release_ctrl.release_gate();
    });

    let lease = mgr.acquire_owners(&layer1_owners, model.backend()).unwrap();
    fg_done.store(true, Ordering::Release);
    releaser.join().unwrap();

    assert_eq!(
        controlled.read_count(target_owner),
        1,
        "foreground and background must deduplicate into exactly 1 read"
    );
    assert!(mgr.stats().prefetch_hits >= 1);
    drop(lease);

    // Schedule another gated prefetch and drop the model to verify cancellation &
    // clean worker join without deadlock.
    controlled.set_gate(Some(target_owner));
    mgr.schedule_prefetch(layer1_owners);
    controlled.wait_until_gate_entered();
    let release_on_shutdown = Arc::clone(&controlled);
    let unblocker = std::thread::spawn(move || {
        for _ in 0..16 {
            std::thread::yield_now();
        }
        release_on_shutdown.release_gate();
    });
    drop(mgr);
    drop(model);
    unblocker.join().unwrap();
}
