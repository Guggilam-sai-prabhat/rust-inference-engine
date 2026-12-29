//! Runtime Milestone 5D.3 conformance tests: selective MoE expert weight
//! residency, selected-expert-only storage read verification, tight-budget
//! sequential expert fallback, expert caching (`Streaming`, `StablePinned`,
//! `Lru`, `ExpertAware`), known-next-expert prefetch, budget enforcement,
//! active lease protection, mid-MoE I/O fault injection with atomic KV cache
//! rollback, and clean shutdown.
#![forbid(unsafe_code)]

use engine_backend::{KvCache, KvCacheConfig};
use engine_backend_cpu::{CpuBackend, CpuBackendConfig, CpuExecutionMode, CpuReferenceBackend};
use engine_format::{
    write, DType, Error as FormatError, Index, Limits, ModelIdentity, ModelMetadata, Provenance,
    RifReader, SharedBytes, TensorEncoding, TensorInput, TensorSource, WeightSource,
    WeightSourceKind,
};
use engine_models::{
    DecoderModel, HybridCachePolicy, LayerStreamingGranularity, WeightResidencyConfig,
};
use serde_json::{json, Map};
use std::collections::BTreeMap;
use std::io;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

fn det_bytes(len: usize, seed: u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(len * 4);
    for i in 0..len {
        let mut x = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add((i as u64).wrapping_mul(1442695040888963407))
            .wrapping_add(1);
        x ^= x >> 33;
        x = x.wrapping_mul(0xff51afd7ed558ccd);
        x ^= x >> 33;
        let v = (((x >> 40) as f32) / ((1u64 << 24) as f32) - 0.5) * 0.4;
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn build_synthetic_moe_rif(
    layers: usize,
    vocab: usize,
    hidden: usize,
    experts: usize,
    top_k: usize,
    exp_inter: usize,
) -> Vec<u8> {
    let q_heads = 4usize;
    let kv_heads = 2usize;
    let head_dim = hidden / q_heads;
    let q_w = q_heads * head_dim;
    let kv_w = kv_heads * head_dim;

    let mut config = Map::new();
    config.insert("vocab_size".into(), json!(vocab));
    config.insert("hidden_size".into(), json!(hidden));
    config.insert("layer_count".into(), json!(layers));
    config.insert("max_position_embeddings".into(), json!(64));
    config.insert("tied_embeddings".into(), json!(false));
    config.insert(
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
            "expert_count": experts,
            "experts_per_token": top_k,
            "expert_intermediate_size": exp_inter,
            "routing": {
                "function": "softmax",
                "selection": "top_k_after_scoring",
                "normalize_topk_weights": true,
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

    let mut entries: Vec<(String, Vec<u64>, Vec<u8>)> = Vec::new();
    let mut seed = 10u64;
    let mut push = |name: String, shape: Vec<usize>| {
        seed += 1;
        let count: usize = shape.iter().product();
        let bytes = if shape.len() == 1 {
            vec![1.0f32; count]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect()
        } else {
            det_bytes(count, seed)
        };
        entries.push((name, shape.into_iter().map(|d| d as u64).collect(), bytes));
    };

    push("token_embedding.weight".into(), vec![vocab, hidden]);
    push("output.weight".into(), vec![vocab, hidden]);
    push("output_norm.weight".into(), vec![hidden]);

    for l in 0..layers {
        push(format!("layers.{l}.attention_norm.weight"), vec![hidden]);
        push(
            format!("layers.{l}.attention.query.weight"),
            vec![q_w, hidden],
        );
        push(
            format!("layers.{l}.attention.key.weight"),
            vec![kv_w, hidden],
        );
        push(
            format!("layers.{l}.attention.value.weight"),
            vec![kv_w, hidden],
        );
        push(
            format!("layers.{l}.attention.query_norm.weight"),
            vec![head_dim],
        );
        push(
            format!("layers.{l}.attention.key_norm.weight"),
            vec![head_dim],
        );
        push(
            format!("layers.{l}.attention.output.weight"),
            vec![hidden, q_w],
        );
        push(format!("layers.{l}.ffn_norm.weight"), vec![hidden]);
        push(
            format!("layers.{l}.moe.router.weight"),
            vec![experts, hidden],
        );
        for e in 0..experts {
            push(
                format!("layers.{l}.moe.experts.{e}.gate.weight"),
                vec![exp_inter, hidden],
            );
            push(
                format!("layers.{l}.moe.experts.{e}.up.weight"),
                vec![exp_inter, hidden],
            );
            push(
                format!("layers.{l}.moe.experts.{e}.down.weight"),
                vec![hidden, exp_inter],
            );
        }
    }

    entries.sort_by(|a, b| a.0.cmp(&b.0));
    let mut slices: Vec<&[u8]> = entries.iter().map(|e| e.2.as_slice()).collect();
    let mut inputs: Vec<TensorInput<'_>> = entries
        .iter()
        .enumerate()
        .zip(slices.iter_mut())
        .map(|((i, (name, shape, _)), slice)| TensorInput {
            id: (i + 1) as u32,
            name: name.as_str(),
            dtype: DType::F32,
            encoding: TensorEncoding::Raw,
            shape: shape.as_slice(),
            source: TensorSource::Data(slice),
        })
        .collect();
    let mut out = Vec::new();
    write(&mut out, &metadata, &mut inputs, &mut [], Limits::default()).unwrap();
    out
}

/// Instrumented `WeightSource` recording every read tensor name and optionally
/// injecting a one-shot recoverable I/O failure on a specific owner ID.
#[derive(Debug)]
struct CountingFaultSource {
    inner: Arc<dyn WeightSource>,
    read_counts: Mutex<BTreeMap<String, usize>>,
    fail_owner_once: AtomicU32,
    fail_fatal: AtomicBool,
}

impl CountingFaultSource {
    fn new(rif_bytes: Vec<u8>) -> Arc<Self> {
        let reader =
            RifReader::from_owned_bytes(SharedBytes::from_vec(rif_bytes), Limits::default())
                .unwrap();
        let inner: Arc<dyn WeightSource> =
            Arc::new(reader.into_weight_source(WeightSourceKind::OwnedBytes));
        Arc::new(Self {
            inner,
            read_counts: Mutex::new(BTreeMap::new()),
            fail_owner_once: AtomicU32::new(0),
            fail_fatal: AtomicBool::new(false),
        })
    }

    fn reset_counts(&self) {
        self.read_counts.lock().unwrap().clear();
    }

    fn count_for(&self, name: &str) -> usize {
        self.read_counts
            .lock()
            .unwrap()
            .get(name)
            .copied()
            .unwrap_or(0)
    }

    fn inject_once(&self, owner_id: u32, fatal: bool) {
        self.fail_fatal.store(fatal, Ordering::SeqCst);
        self.fail_owner_once.store(owner_id, Ordering::SeqCst);
    }
}

impl WeightSource for CountingFaultSource {
    fn model_identity(&self) -> &ModelIdentity {
        self.inner.model_identity()
    }

    fn index(&self) -> &Index {
        self.inner.index()
    }

    fn read_tensor_range_into(
        &self,
        tensor_id: u32,
        range: Range<u64>,
        dst: &mut [u8],
    ) -> std::result::Result<(), FormatError> {
        let owner_id = self.inner.resolve_owner(tensor_id)?;
        if self.fail_owner_once.load(Ordering::SeqCst) == owner_id {
            self.fail_owner_once.store(0, Ordering::SeqCst);
            if self.fail_fatal.load(Ordering::SeqCst) {
                return Err(FormatError::Truncated);
            }
            return Err(FormatError::Io(io::Error::new(
                io::ErrorKind::Interrupted,
                "injected transient expert read failure",
            )));
        }
        let name = self.inner.index().tensor(owner_id).unwrap().name.clone();
        *self.read_counts.lock().unwrap().entry(name).or_insert(0) += 1;
        self.inner.read_tensor_range_into(tensor_id, range, dst)
    }
}

#[test]
fn streaming_acquires_only_selected_experts_and_never_reads_unselected() {
    let rif = build_synthetic_moe_rif(2, 64, 64, 6, 2, 96);
    let src = CountingFaultSource::new(rif.clone());

    let res_model = DecoderModel::load_from_bytes(&rif, CpuReferenceBackend::default()).unwrap();
    let expected = res_model.forward_last_logits(&[7]).unwrap();

    // Streaming with prefetch depth 0 AND prefetch depth 1 must BOTH never read unselected experts!
    for prefetch in [0usize, 1] {
        src.reset_counts();
        let cfg = WeightResidencyConfig::streaming(512 * 1024).with_prefetch_depth(prefetch);
        let model = DecoderModel::load_from_weight_source(
            Arc::clone(&src) as Arc<dyn WeightSource>,
            &cfg,
            CpuReferenceBackend::default(),
        )
        .unwrap();

        let mut traces = Vec::new();
        let got = model
            .forward_observed_logits_with_routing(
                &[7],
                |_, _, _| {},
                |tr| traces.push(tr),
                |_, _, _, _| {},
            )
            .unwrap();
        assert_eq!(
            got, expected,
            "streaming (prefetch={prefetch}) must match resident bit-exact"
        );

        // Verify exact selected vs unselected storage reads across BOTH layers!
        for (l, trace) in traces.iter().enumerate().take(2) {
            let selected = &trace.selected_experts[0];
            assert_eq!(selected.len(), 2);
            for e in 0..6 {
                let gate = format!("layers.{l}.moe.experts.{e}.gate.weight");
                let up = format!("layers.{l}.moe.experts.{e}.up.weight");
                let down = format!("layers.{l}.moe.experts.{e}.down.weight");
                if selected.contains(&e) {
                    assert!(
                        src.count_for(&gate) >= 1
                            && src.count_for(&up) >= 1
                            && src.count_for(&down) >= 1,
                        "selected expert ({l},{e}) should have been read"
                    );
                } else {
                    assert_eq!(
                        src.count_for(&gate) + src.count_for(&up) + src.count_for(&down),
                        0,
                        "unselected expert ({l},{e}) MUST NEVER be read (prefetch={prefetch})"
                    );
                }
            }
        }
    }
}

#[test]
fn tight_budget_sequential_expert_fallback_and_cache_policies_stay_within_budget() {
    let rif = build_synthetic_moe_rif(2, 64, 64, 6, 2, 96);
    let backend_ref = CpuBackend::try_with_config(
        CpuBackendConfig::default()
            .with_mode(CpuExecutionMode::Optimized)
            .with_threads(2),
    )
    .unwrap();
    let res_model = DecoderModel::load_from_bytes(&rif, backend_ref).unwrap();
    let prompt = [3u32, 11, 19, 27];
    let mut c_ref = res_model
        .create_kv_cache(Some(32), KvCacheConfig::default())
        .unwrap();
    let pre_ref = res_model.prefill(&prompt, &mut c_ref).unwrap();
    let dec_ref = res_model.decode_token(5, &mut c_ref).unwrap();

    // 1. Ultra-tight OperatorGroup streaming budget (smaller than a single layer & single expert!).
    // Single expert = 3 * 96 * 64 * 4 = 73,728 B; single matrix = 24,576 B; shared stage ~ 60 KiB.
    // Pick budget = 56 KiB (with small 4 KiB io buffer) so OperatorGroup sequential fallback activates!
    let tight_cfg = WeightResidencyConfig::streaming(56 * 1024)
        .with_io_buffer_bytes(4096)
        .with_prefetch_depth(0);
    let tight_backend = CpuBackend::try_with_config(
        CpuBackendConfig::default()
            .with_mode(CpuExecutionMode::Optimized)
            .with_threads(2),
    )
    .unwrap();
    let tight_model = DecoderModel::load_from_owned_bytes_with_residency(
        SharedBytes::from_vec(rif.clone()),
        Limits::default(),
        &tight_cfg,
        tight_backend,
    )
    .unwrap();
    let rstats_init = tight_model.residency_stats();
    assert_eq!(
        rstats_init.layer_granularity,
        LayerStreamingGranularity::OperatorGroup
    );

    let mut c_tight = tight_model
        .create_kv_cache(Some(32), KvCacheConfig::default())
        .unwrap();
    let pre_tight = tight_model.prefill(&prompt, &mut c_tight).unwrap();
    let dec_tight = tight_model.decode_token(5, &mut c_tight).unwrap();
    assert_eq!(
        pre_tight, pre_ref,
        "tight-budget OperatorGroup prefill must be bit-exact"
    );
    assert_eq!(
        dec_tight, dec_ref,
        "tight-budget OperatorGroup decode must be bit-exact"
    );
    let rstats_after = tight_model.residency_stats();
    assert!(
        rstats_after.peak_explicitly_resident_bytes <= rstats_after.configured_budget_bytes,
        "peak {} exceeded budget {}",
        rstats_after.peak_explicitly_resident_bytes,
        rstats_after.configured_budget_bytes
    );

    // 2. Compare Hybrid policies: StablePinned, Lru, ExpertAware (budget = 420 KiB < ~1.0 MiB total).
    for policy in [
        HybridCachePolicy::StablePinned,
        HybridCachePolicy::Lru,
        HybridCachePolicy::ExpertAware,
    ] {
        let hcfg = WeightResidencyConfig::hybrid(420 * 1024)
            .with_hybrid_cache_policy(policy)
            .with_prefetch_depth(1);
        let hbackend = CpuBackend::try_with_config(
            CpuBackendConfig::default()
                .with_mode(CpuExecutionMode::Optimized)
                .with_threads(2),
        )
        .unwrap();
        let hmodel = DecoderModel::load_from_owned_bytes_with_residency(
            SharedBytes::from_vec(rif.clone()),
            Limits::default(),
            &hcfg,
            hbackend,
        )
        .unwrap();
        let mut hc = hmodel
            .create_kv_cache(Some(32), KvCacheConfig::default())
            .unwrap();
        let p = hmodel.prefill(&prompt, &mut hc).unwrap();
        let d1 = hmodel.decode_token(5, &mut hc).unwrap();
        let _ = hmodel.decode_token(5, &mut hc).unwrap();
        assert_eq!(p, pre_ref, "hybrid {policy} prefill mismatch");
        assert_eq!(d1, dec_ref, "hybrid {policy} decode mismatch");

        let st = hmodel.residency_stats();
        assert!(st.peak_explicitly_resident_bytes <= st.configured_budget_bytes);
        if policy == HybridCachePolicy::ExpertAware {
            assert!(
                st.expert_cache_hits > 0,
                "ExpertAware must cache reused experts across tokens"
            );
            assert!(
                st.permanently_resident_bytes > 0,
                "ExpertAware must pin shared weights"
            );
        }
    }

    // 3. Budget below minimum feasible expert matrix fails closed at prepare!
    let impossible = WeightResidencyConfig::streaming(4096);
    assert!(DecoderModel::load_from_owned_bytes_with_residency(
        SharedBytes::from_vec(rif),
        Limits::default(),
        &impossible,
        CpuReferenceBackend::default(),
    )
    .is_err());
}

#[test]
fn mid_moe_expert_io_failure_rolls_back_kv_cache_atomically_and_allows_retry() {
    let rif = build_synthetic_moe_rif(2, 64, 64, 6, 2, 96);
    let src = CountingFaultSource::new(rif.clone());

    let cfg = WeightResidencyConfig::streaming(512 * 1024).with_prefetch_depth(0);
    let model = DecoderModel::load_from_weight_source(
        Arc::clone(&src) as Arc<dyn WeightSource>,
        &cfg,
        CpuReferenceBackend::default(),
    )
    .unwrap();

    // First discover which expert is selected at layer 1 for token 9.
    let mut traces = Vec::new();
    let _ = model
        .forward_observed_logits_with_routing(
            &[1, 2, 9],
            |_, _, _| {},
            |tr| traces.push(tr),
            |_, _, _, _| {},
        )
        .unwrap();
    let chosen_e = traces[1].selected_experts[2][0];
    let target_name = format!("layers.1.moe.experts.{chosen_e}.down.weight");
    let target_owner = src.index().tensor_by_name(&target_name).unwrap().id;

    // Prefill 2 tokens cleanly, then inject a transient I/O failure on layer 1's selected expert
    // (which executes AFTER attention has already appended K/V to layer 0 AND layer 1!).
    let mut cache = model
        .create_kv_cache(Some(32), KvCacheConfig::default())
        .unwrap();
    let _ = model.prefill(&[1, 2], &mut cache).unwrap();
    assert_eq!(cache.seq_len(), 2);

    src.inject_once(target_owner, false);
    let err = model.decode_token(9, &mut cache).unwrap_err();
    assert!(
        err.to_string()
            .contains("injected transient expert read failure"),
        "unexpected error: {err}"
    );
    // KV cache MUST be atomically rolled back to length 2 and no leases leaked!
    assert_eq!(
        cache.seq_len(),
        2,
        "KV cache must roll back atomically after MoE failure"
    );
    assert_eq!(model.residency_stats().active_leased_bytes, 0);
    assert_eq!(model.residency_stats().in_flight_reserved_bytes, 0);

    // Retry the exact same decode step cleanly -> must succeed bit-exact with clean reference!
    let retried = model.decode_token(9, &mut cache).unwrap();
    assert_eq!(cache.seq_len(), 3);

    let clean_model = DecoderModel::load_from_bytes(&rif, CpuReferenceBackend::default()).unwrap();
    let mut clean_cache = clean_model
        .create_kv_cache(Some(32), KvCacheConfig::default())
        .unwrap();
    let _ = clean_model.prefill(&[1, 2], &mut clean_cache).unwrap();
    let expected = clean_model.decode_token(9, &mut clean_cache).unwrap();
    assert_eq!(
        retried, expected,
        "retry after atomic KV rollback must be bit-exact"
    );

    // Fatal corruption error on a selected expert permanently invalidates the residency session!
    cache.reset();
    let _ = model.prefill(&[1, 2], &mut cache).unwrap();
    src.inject_once(target_owner, true);
    assert!(model.decode_token(9, &mut cache).is_err());
    assert_eq!(cache.seq_len(), 2);
    assert!(
        model.decode_token(9, &mut cache).is_err(),
        "fatal storage corruption must invalidate session permanently"
    );
}
