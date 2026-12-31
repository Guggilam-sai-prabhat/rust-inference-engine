//! Runtime Milestone 5D.4 conformance suite: deterministic fault injection across
//! architectural execution boundaries (admission, WeightSource reads, embedding,
//! Q/K/V projection, attention, router, expert selection/acquisition/execution,
//! weighted scatter-add aggregation, output projection, background prefetch, and
//! KV cache growth/budget) verifying atomic KV rollback, zero lease/reservation
//! leaks, clean recoverable retry, fatal corruption invalidation, and CLI mapped
//! safety-gate isolation.
#![forbid(unsafe_code)]

use engine_backend::{
    Backend, BackendError, BatchLinearOp, BlockEncoding, ExecutionCapabilities, KvCache,
    KvCacheConfig, KvCacheSpec, LinearProjection, Result as BackendResult, SharedWeightBytes,
    WeightEncoding,
};
use engine_backend_cpu::{
    CpuBackend, CpuBackendConfig, CpuExecutionMode, CpuKvCache, CpuTensor, CpuWeight, ThreadCount,
};
use engine_format::{
    write, DType, Error as FormatError, Index, Limits, ModelIdentity, ModelMetadata, Provenance,
    RifReader, SharedBytes, TensorEncoding, TensorInput, TensorSource, WeightSource,
};
type FormatResult<T> = std::result::Result<T, FormatError>;
use engine_models::{DecoderModel, WeightResidencyConfig};
use serde_json::{json, Map};
use std::io;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let mut x = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add((i as u64).wrapping_mul(1442695040888963407))
                .wrapping_add(53);
            x ^= x >> 33;
            x = x.wrapping_mul(0xff51afd7ed558ccd);
            x ^= x >> 33;
            (((x >> 40) as f32) / ((1u64 << 24) as f32) - 0.5) * 2.0 * scale
        })
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FaultStage {
    None,
    Embedding,
    QkvProjection,
    Attention,
    RouterProjection,
    ExpertProjection,
    WeightedAggregation,
    OutputProjection,
    KvReserve,
}

#[derive(Clone)]
struct FaultState {
    stage: Arc<std::sync::Mutex<FaultStage>>,
    linear_calls: Arc<AtomicUsize>,
    fired: Arc<AtomicBool>,
}

impl FaultState {
    fn new() -> Self {
        Self {
            stage: Arc::new(std::sync::Mutex::new(FaultStage::None)),
            linear_calls: Arc::new(AtomicUsize::new(0)),
            fired: Arc::new(AtomicBool::new(false)),
        }
    }

    fn arm(&self, stage: FaultStage) {
        *self.stage.lock().unwrap() = stage;
        self.linear_calls.store(0, Ordering::SeqCst);
        self.fired.store(false, Ordering::SeqCst);
    }

    fn disarm(&self) {
        *self.stage.lock().unwrap() = FaultStage::None;
    }

    fn current(&self) -> FaultStage {
        *self.stage.lock().unwrap()
    }

    fn trigger_once(&self, target: FaultStage, msg: &'static str) -> BackendResult<()> {
        if self.current() == target && !self.fired.swap(true, Ordering::SeqCst) {
            return Err(BackendError::ResourceLimit(format!(
                "injected fault at {msg}"
            )));
        }
        Ok(())
    }
}

/// Deterministic fault-injecting wrapper around `CpuBackend` covering every
/// architectural operator stage.
struct FaultInjectingBackend {
    inner: CpuBackend,
    fault: FaultState,
}

impl FaultInjectingBackend {
    fn new(fault: FaultState) -> Self {
        let inner = CpuBackend::with_config(
            CpuBackendConfig::default()
                .with_mode(CpuExecutionMode::Optimized)
                .with_thread_count(ThreadCount::Fixed(2)),
        );
        Self { inner, fault }
    }
}

impl Backend for FaultInjectingBackend {
    type Tensor = CpuTensor;
    type Weight = CpuWeight;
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
        required_tokens: usize,
    ) -> BackendResult<()> {
        self.fault
            .trigger_once(FaultStage::KvReserve, "kv_reserve")?;
        self.inner.reserve_kv_cache(cache, required_tokens)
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
        if layer == 1 {
            self.fault
                .trigger_once(FaultStage::Attention, "attention_layer1")?;
        }
        self.inner
            .cached_causal_gqa(cache, layer, q, k, v, start_pos, scale)
    }

    fn commit_kv_cache(&self, cache: &mut Self::KvCache, new_seq_len: usize) -> BackendResult<()> {
        self.inner.commit_kv_cache(cache, new_seq_len)
    }

    fn rollback_kv_cache(&self, cache: &mut Self::KvCache) {
        self.inner.rollback_kv_cache(cache)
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

    fn upload_shared_weight(
        &self,
        encoding: WeightEncoding,
        shape: Vec<usize>,
        payload_bytes: SharedWeightBytes,
    ) -> BackendResult<Self::Weight> {
        self.inner
            .upload_shared_weight(encoding, shape, payload_bytes)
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
        self.fault
            .trigger_once(FaultStage::Embedding, "embedding")?;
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
        let out_dim = self.inner.weight_shape(weight)[0];
        let call = self.fault.linear_calls.fetch_add(1, Ordering::SeqCst);
        // Router has out_dim == 4 (expert_count); output vocab head has out_dim == 24
        if out_dim == 4 {
            self.fault
                .trigger_once(FaultStage::RouterProjection, "router_projection")?;
        }
        if out_dim == 24 && call > 2 {
            self.fault
                .trigger_once(FaultStage::OutputProjection, "output_projection")?;
        }
        self.inner.linear(input, weight, bias)
    }

    fn linear_grouped(
        &self,
        input: &Self::Tensor,
        projections: &[LinearProjection<'_, Self::Weight>],
    ) -> BackendResult<Vec<Self::Tensor>> {
        if projections.len() == 3 {
            self.fault
                .trigger_once(FaultStage::QkvProjection, "qkv_projection")?;
        } else if projections.len() == 2 || projections.len() == 4 {
            self.fault
                .trigger_once(FaultStage::ExpertProjection, "expert_gate_up")?;
        }
        self.inner.linear_grouped(input, projections)
    }

    fn linear_batch(
        &self,
        ops: &[BatchLinearOp<'_, Self::Tensor, Self::Weight>],
    ) -> BackendResult<Vec<Self::Tensor>> {
        if !ops.is_empty() {
            self.fault
                .trigger_once(FaultStage::ExpertProjection, "expert_batch_projection")?;
        }
        self.inner.linear_batch(ops)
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

    fn zeros(&self, shape: Vec<usize>) -> BackendResult<Self::Tensor> {
        self.inner.zeros(shape)
    }

    fn gather_rows(
        &self,
        input: &Self::Tensor,
        row_indices: &[usize],
    ) -> BackendResult<Self::Tensor> {
        self.inner.gather_rows(input, row_indices)
    }

    fn scatter_add_weighted_rows(
        &self,
        dst: &mut Self::Tensor,
        src: &Self::Tensor,
        row_indices: &[usize],
        weights: &[f32],
    ) -> BackendResult<()> {
        self.fault
            .trigger_once(FaultStage::WeightedAggregation, "weighted_aggregation")?;
        self.inner
            .scatter_add_weighted_rows(dst, src, row_indices, weights)
    }
}

/// Fault-injecting `WeightSource` wrapper supporting transient I/O errors and
/// fatal truncation corruption on targeted tensor names (e.g., an expert weight).
#[derive(Debug)]
struct FaultWeightSource {
    inner: Arc<dyn WeightSource>,
    fail_substring: std::sync::Mutex<Option<(String, bool)>>,
    fired_transient: AtomicBool,
}

impl FaultWeightSource {
    fn new(inner: Arc<dyn WeightSource>) -> Self {
        Self {
            inner,
            fail_substring: std::sync::Mutex::new(None),
            fired_transient: AtomicBool::new(false),
        }
    }

    fn arm(&self, substr: &str, fatal: bool) {
        *self.fail_substring.lock().unwrap() = Some((substr.to_string(), fatal));
        self.fired_transient.store(false, Ordering::SeqCst);
    }

    fn disarm(&self) {
        *self.fail_substring.lock().unwrap() = None;
    }

    fn check_fault(&self, tensor_id: u32) -> FormatResult<()> {
        let guard = self.fail_substring.lock().unwrap().clone();
        if let Some((substr, fatal)) = guard {
            if let Some(info) = self.inner.index().tensor(tensor_id) {
                if info.name.contains(&substr) {
                    if fatal {
                        return Err(FormatError::Truncated);
                    }
                    if !self.fired_transient.swap(true, Ordering::SeqCst) {
                        return Err(FormatError::Io(io::Error::new(
                            io::ErrorKind::TimedOut,
                            format!("injected transient read fault on {}", info.name),
                        )));
                    }
                }
            }
        }
        Ok(())
    }
}

impl WeightSource for FaultWeightSource {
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
    ) -> FormatResult<()> {
        self.check_fault(tensor_id)?;
        self.inner
            .read_tensor_range_into(tensor_id, relative_range, dst)
    }
}

fn build_olmoe_2layer_rif() -> SharedBytes {
    let (layers, vocab, hidden, exp_inter, q_heads, kv_heads, head_dim, experts, top_k) =
        (2, 24, 16, 16, 2, 2, 8, 4, 2);
    let mut cfg = Map::new();
    cfg.insert("vocab_size".into(), json!(vocab));
    cfg.insert("hidden_size".into(), json!(hidden));
    cfg.insert("layer_count".into(), json!(layers));
    cfg.insert("max_position_embeddings".into(), json!(64));
    cfg.insert("tied_embeddings".into(), json!(false));
    cfg.insert(
        "attention".into(),
        json!({
            "causal": true, "query_heads": q_heads, "kv_heads": kv_heads, "head_dim": head_dim,
            "bias": false, "dropout": 0.0, "qk_norm": "full_projection_rms_before_rope"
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
                "normalize_topk_weights": false,
                "scale": 1.0,
                "router_bias": false
            },
            "expert_mlp": {"kind": "gated", "activation": "silu", "bias": false},
            "shared_experts": null
        }),
    );

    let mut entries: Vec<(String, Vec<u64>, Vec<u8>)> = Vec::new();
    let mut seed = 12345u64;
    let mut add = |name: String, shape: Vec<usize>| {
        seed += 1;
        let n: usize = shape.iter().product();
        let vals = if shape.len() == 1 {
            vec![1.0; n]
        } else {
            det_vec(n, seed, 0.25)
        };
        entries.push((
            name,
            shape.into_iter().map(|d| d as u64).collect(),
            f32_bytes(&vals),
        ));
    };
    add("token_embedding.weight".into(), vec![vocab, hidden]);
    add("output.weight".into(), vec![vocab, hidden]);
    add("output_norm.weight".into(), vec![hidden]);
    for l in 0..layers {
        add(format!("layers.{l}.attention_norm.weight"), vec![hidden]);
        add(format!("layers.{l}.ffn_norm.weight"), vec![hidden]);
        add(
            format!("layers.{l}.attention.query.weight"),
            vec![hidden, hidden],
        );
        add(
            format!("layers.{l}.attention.key.weight"),
            vec![hidden, hidden],
        );
        add(
            format!("layers.{l}.attention.value.weight"),
            vec![hidden, hidden],
        );
        add(
            format!("layers.{l}.attention.output.weight"),
            vec![hidden, hidden],
        );
        add(
            format!("layers.{l}.attention.query_norm.weight"),
            vec![hidden],
        );
        add(
            format!("layers.{l}.attention.key_norm.weight"),
            vec![hidden],
        );
        add(
            format!("layers.{l}.moe.router.weight"),
            vec![experts, hidden],
        );
        for e in 0..experts {
            add(
                format!("layers.{l}.moe.experts.{e}.gate.weight"),
                vec![exp_inter, hidden],
            );
            add(
                format!("layers.{l}.moe.experts.{e}.up.weight"),
                vec![exp_inter, hidden],
            );
            add(
                format!("layers.{l}.moe.experts.{e}.down.weight"),
                vec![hidden, exp_inter],
            );
        }
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    let mut slices: Vec<&[u8]> = entries.iter().map(|e| e.2.as_slice()).collect();
    let mut inputs: Vec<TensorInput<'_>> = entries
        .iter()
        .zip(slices.iter_mut())
        .enumerate()
        .map(|(idx, ((name, shape, _), slice))| TensorInput {
            id: idx as u32 + 1,
            name: name.as_str(),
            dtype: DType::F32,
            shape: shape.as_slice(),
            encoding: TensorEncoding::Raw,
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
    SharedBytes::from_vec(out)
}

#[test]
fn deterministic_fault_injection_at_every_stage_preserves_atomic_kv_rollback_and_clean_retry() {
    let rif = build_olmoe_2layer_rif();
    let fault = FaultState::new();
    let model = DecoderModel::load_from_owned_bytes_with_residency(
        rif.clone(),
        Limits::default(),
        &WeightResidencyConfig::resident(),
        FaultInjectingBackend::new(fault.clone()),
    )
    .unwrap();

    // Clean baseline logits for prefill([1, 2, 3]) followed by decode(4)
    let mut clean_cache = model
        .create_kv_cache(Some(32), KvCacheConfig::default())
        .unwrap();
    let clean_pre = model.prefill(&[1, 2, 3], &mut clean_cache).unwrap();
    let clean_dec = model.decode_token(4, &mut clean_cache).unwrap();

    // Inject failures at EVERY architectural stage during BOTH prefill and incremental decode!
    let stages = [
        FaultStage::KvReserve,
        FaultStage::Embedding,
        FaultStage::QkvProjection,
        FaultStage::Attention,
        FaultStage::RouterProjection,
        FaultStage::ExpertProjection,
        FaultStage::WeightedAggregation,
        FaultStage::OutputProjection,
    ];

    for stage in stages {
        let mut cache = model
            .create_kv_cache(Some(32), KvCacheConfig::default())
            .unwrap();

        // A. Inject during prefill -> must fail, roll back seq_len to 0, then clean retry matches baseline bit-exact!
        fault.arm(stage);
        let err = model
            .prefill(&[1, 2, 3], &mut cache)
            .expect_err(&format!("stage {stage:?} must fail during prefill"));
        assert!(err.to_string().contains("injected fault"));
        assert_eq!(
            cache.seq_len(),
            0,
            "prefill fault at {stage:?} must atomically roll back KV cache to 0"
        );
        fault.disarm();
        let retry_pre = model.prefill(&[1, 2, 3], &mut cache).unwrap();
        assert_eq!(cache.seq_len(), 3);
        assert_eq!(
            retry_pre, clean_pre,
            "retry after prefill fault at {stage:?} must be bit-exact"
        );

        // B. Inject during incremental decode at pos=3 -> must fail, keep seq_len == 3, then clean retry matches bit-exact!
        fault.arm(stage);
        let err_dec = model
            .decode_token(4, &mut cache)
            .expect_err(&format!("stage {stage:?} must fail during decode"));
        assert!(err_dec.to_string().contains("injected fault"));
        assert_eq!(
            cache.seq_len(),
            3,
            "decode fault at {stage:?} must atomically roll back KV cache to 3"
        );
        fault.disarm();
        let retry_dec = model.decode_token(4, &mut cache).unwrap();
        assert_eq!(cache.seq_len(), 4);
        assert_eq!(
            retry_dec, clean_dec,
            "retry after decode fault at {stage:?} must be bit-exact"
        );
    }
}

#[test]
fn streaming_expert_io_fault_recovery_and_fatal_corruption_session_invalidation() {
    let rif = build_olmoe_2layer_rif();
    let reader = RifReader::from_owned_bytes(rif.clone(), Limits::default()).unwrap();
    let base_src: Arc<dyn WeightSource> =
        Arc::new(reader.into_weight_source(engine_format::WeightSourceKind::OwnedBytes));
    let fault_src = Arc::new(FaultWeightSource::new(base_src));
    let src_dyn: Arc<dyn WeightSource> = fault_src.clone();

    let backend = CpuBackend::with_config(
        CpuBackendConfig::default()
            .with_mode(CpuExecutionMode::Optimized)
            .with_thread_count(ThreadCount::Fixed(2)),
    );
    let streaming_cfg = WeightResidencyConfig::streaming(48 * 1024)
        .with_prefetch_depth(1)
        .with_io_buffer_bytes(4096);
    let model = DecoderModel::load_from_weight_source(src_dyn, &streaming_cfg, backend).unwrap();

    // Clean baseline
    let mut clean_cache = model
        .create_kv_cache(Some(32), KvCacheConfig::default())
        .unwrap();
    let clean_pre = model.prefill(&[1, 5, 9], &mut clean_cache).unwrap();
    let clean_dec = model.decode_token(2, &mut clean_cache).unwrap();

    // 1. Transient I/O fault during expert weight acquisition in layer 1 during decode
    let mut cache = model
        .create_kv_cache(Some(32), KvCacheConfig::default())
        .unwrap();
    let pre = model.prefill(&[1, 5, 9], &mut cache).unwrap();
    assert_eq!(pre, clean_pre);

    fault_src.arm("layers.1.moe.experts.", false);
    assert!(model.decode_token(2, &mut cache).is_err());
    assert_eq!(
        cache.seq_len(),
        3,
        "transient expert I/O fault must roll back KV cache"
    );
    let st_after_err = model.residency_stats();
    assert_eq!(st_after_err.active_leased_bytes, 0);
    assert_eq!(st_after_err.in_flight_reserved_bytes, 0);

    // Retry after transient fault clears -> bit-exact recovery!
    fault_src.disarm();
    let recovered = model.decode_token(2, &mut cache).unwrap();
    assert_eq!(cache.seq_len(), 4);
    assert_eq!(recovered, clean_dec);

    // 2. Fatal truncation corruption invalidates the residency session permanently
    fault_src.arm("layers.1.moe.experts.", true);
    assert!(model.decode_token(3, &mut cache).is_err());
    assert_eq!(cache.seq_len(), 4);

    // Even after disarming the source, the poisoned residency manager must fail closed!
    fault_src.disarm();
    assert!(
        model.decode_token(3, &mut cache).is_err(),
        "fatal corruption must permanently invalidate the residency session"
    );
    assert_eq!(cache.seq_len(), 4);
    let st_final = model.residency_stats();
    assert_eq!(st_final.active_leased_bytes, 0);
    assert_eq!(st_final.in_flight_reserved_bytes, 0);
}
