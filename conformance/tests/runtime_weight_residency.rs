//! Runtime Milestone 5D.2.1 conformance tests: validated WeightSource contract,
//! range checks, short/interrupted I/O, truncation, source mutation protection,
//! reordered RIF layouts, private-snapshot mapping safety, residency budget
//! boundaries, active-lease eviction protection, alias accounting, hybrid cache
//! retention, and clean worker shutdown.
#![forbid(unsafe_code)]

use engine_backend::{BlockEncoding, KvCacheConfig};
use engine_backend_cpu::{CpuBackend, CpuReferenceBackend};
use engine_format::{
    write, DType, Error as FormatError, Index, Limits, ModelIdentity, ModelMetadata, Provenance,
    RifReader, SharedBytes, TensorEncoding, TensorInput, TensorSource, WeightSource,
    WeightSourceKind,
};
use engine_models::{
    DecoderModel, ExecutionPlan, HybridCachePolicy, LayerStreamingGranularity, VocabStreamingMode,
    WeightResidencyConfig, WeightResidencyManager,
};
use engine_tensor::BlockFieldType;
use serde_json::{json, Map, Value};
use std::io::{self, Cursor, Read, Seek, SeekFrom};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

const V11_MIXED: &[u8] = include_bytes!("../fixtures/rif/v11-mixed.rif");
const V11_REORDERED: &[u8] = include_bytes!("../fixtures/rif/v11-reordered.rif");
const V11_DENSE_REORDERED: &[u8] = include_bytes!("../fixtures/rif/v11-dense-reordered.rif");

fn det_f32(seed: u64, idx: usize) -> f32 {
    let mut x = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add((idx as u64).wrapping_mul(1442695040888963407))
        .wrapping_add(1);
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51afd7ed558ccd);
    x ^= x >> 33;
    let unit = ((x >> 40) as f32) / ((1u64 << 24) as f32);
    (unit - 0.5) * 0.4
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
    let finite_scale = f32_to_f16_bits(0.015).to_le_bytes();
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

/// Build a synthetic multi-layer Dhir or Llama RIF 1.1 artifact with optional
/// reversed physical tensor directory order to verify descriptor-driven planning.
fn build_synthetic_model_rif(
    dhir: bool,
    layers: usize,
    vocab: usize,
    hidden: usize,
    intermediate: usize,
    tied: bool,
    reverse_descriptor_order: bool,
) -> Vec<u8> {
    let q_heads = 4usize;
    let kv_heads = 2usize;
    let head_dim = hidden / q_heads;
    let q_width = q_heads * head_dim;
    let kv_width = kv_heads * head_dim;

    let mut defs: Vec<(String, Vec<u64>, DType, TensorEncoding, bool)> = vec![
        (
            "token_embedding.weight".into(),
            vec![vocab as u64, hidden as u64],
            DType::BF16,
            TensorEncoding::Raw,
            false,
        ),
        (
            "output.weight".into(),
            vec![vocab as u64, hidden as u64],
            DType::BF16,
            TensorEncoding::Raw,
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

    for l in 0..layers {
        defs.push((
            format!("layers.{l}.attention_norm.weight"),
            vec![hidden as u64],
            DType::F32,
            TensorEncoding::Raw,
            false,
        ));
        defs.push((
            format!("layers.{l}.ffn_norm.weight"),
            vec![hidden as u64],
            DType::F32,
            TensorEncoding::Raw,
            false,
        ));
        defs.push((
            format!("layers.{l}.attention.query.weight"),
            vec![q_width as u64, hidden as u64],
            DType::F32,
            TensorEncoding::Block(BlockEncoding::Q8_0),
            false,
        ));
        defs.push((
            format!("layers.{l}.attention.key.weight"),
            vec![kv_width as u64, hidden as u64],
            DType::BF16,
            TensorEncoding::Raw,
            false,
        ));
        defs.push((
            format!("layers.{l}.attention.value.weight"),
            vec![kv_width as u64, hidden as u64],
            DType::F16,
            TensorEncoding::Raw,
            false,
        ));
        defs.push((
            format!("layers.{l}.attention.output.weight"),
            vec![hidden as u64, q_width as u64],
            DType::BF16,
            TensorEncoding::Raw,
            false,
        ));
        defs.push((
            format!("layers.{l}.ffn.gate.weight"),
            vec![intermediate as u64, hidden as u64],
            DType::F32,
            TensorEncoding::Block(BlockEncoding::Q4_0),
            false,
        ));
        defs.push((
            format!("layers.{l}.ffn.up.weight"),
            vec![intermediate as u64, hidden as u64],
            DType::BF16,
            TensorEncoding::Raw,
            false,
        ));
        defs.push((
            format!("layers.{l}.ffn.down.weight"),
            vec![hidden as u64, intermediate as u64],
            DType::F16,
            TensorEncoding::Raw,
            false,
        ));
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

    if reverse_descriptor_order {
        defs.reverse();
    } else {
        defs.sort_by(|a, b| a.0.cmp(&b.0));
    }

    let emb_id = defs
        .iter()
        .position(|(n, ..)| n == "token_embedding.weight")
        .unwrap() as u32
        + 1;

    let mut payloads: Vec<Vec<u8>> = Vec::with_capacity(defs.len());
    for (idx, (_, shape, dtype, enc, is_alias)) in defs.iter().enumerate() {
        if *is_alias {
            payloads.push(Vec::new());
            continue;
        }
        let shape_u: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
        match enc {
            TensorEncoding::Raw => {
                let n: usize = shape_u.iter().product();
                let vals: Vec<f32> = (0..n).map(|k| det_f32(1000 + idx as u64, k)).collect();
                payloads.push(encode_dense(*dtype, &vals));
            }
            TensorEncoding::Block(block) => {
                payloads.push(encode_valid_packed(*block, &shape_u, 2000 + idx as u64));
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
        "max_position_embeddings": 64,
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
            "theta": 10000.0,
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

/// Wrapper stream that injects short reads (<= `max_chunk` bytes), periodic
/// `ErrorKind::Interrupted`, and optional early EOF truncation after opening.
struct FlakyStream {
    inner: Cursor<Vec<u8>>,
    max_chunk: usize,
    interrupt_every: usize,
    calls: usize,
    truncate_after_validation: Arc<AtomicBool>,
    truncation_len: usize,
}

impl Read for FlakyStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.calls += 1;
        if self.interrupt_every > 0 && self.calls % self.interrupt_every == 0 {
            return Err(io::Error::new(io::ErrorKind::Interrupted, "injected EINTR"));
        }
        if self.truncate_after_validation.load(Ordering::Acquire) {
            let pos = self.inner.position() as usize;
            if pos >= self.truncation_len {
                return Ok(0);
            }
            let allowed = (self.truncation_len - pos)
                .min(buf.len())
                .min(self.max_chunk);
            return self.inner.read(&mut buf[..allowed]);
        }
        let n = buf.len().min(self.max_chunk);
        self.inner.read(&mut buf[..n])
    }
}

impl Seek for FlakyStream {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        self.inner.seek(pos)
    }
}

/// Custom `WeightSource` wrapper to verify fail-closed mapped rejection and
/// track exact read calls.
#[derive(Debug)]
struct CountingNonMappedSource {
    inner: Arc<dyn WeightSource>,
    read_calls: AtomicUsize,
}

impl WeightSource for CountingNonMappedSource {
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
        self.read_calls.fetch_add(1, Ordering::Relaxed);
        self.inner
            .read_tensor_range_into(tensor_id, relative_range, dst)
    }
    fn supports_mapped_access(&self) -> bool {
        false
    }
}

#[test]
fn tensor_source_validates_ranges_aliases_reordered_sections_and_mutation() {
    // 1. Reordered RIF 1.1 golden fixtures (weights before tensor directory).
    for fixture in [V11_MIXED, V11_REORDERED, V11_DENSE_REORDERED] {
        let reader =
            RifReader::from_owned_bytes(SharedBytes::from_vec(fixture.to_vec()), Limits::default())
                .unwrap();
        let source = reader.into_weight_source(WeightSourceKind::OwnedBytes);
        let id = source.model_identity();
        assert_eq!(id.file_len, fixture.len() as u64);
        assert!(id.unique_owner_count <= id.tensor_count);

        for info in source.index().tensors() {
            let desc = source.tensor_descriptor(info.id).unwrap();
            let by_name = source.tensor_descriptor_by_name(&info.name).unwrap();
            assert_eq!(desc, by_name);
            let owner = source.resolve_owner(info.id).unwrap();
            assert_eq!(owner, desc.owner_id);
            let full = source.read_tensor(info.id).unwrap();
            assert_eq!(full.len() as u64, desc.payload_len);

            // Alias reads return exact identical bytes to canonical owner.
            if desc.is_alias {
                assert_eq!(full, source.read_tensor(desc.owner_id).unwrap());
            }

            // Copy via bounded 4 KiB transfer buffer matches read_tensor byte-for-byte.
            let mut copied = Vec::new();
            let n = source.copy_tensor_into(info.id, &mut copied, 4096).unwrap();
            assert_eq!(n, desc.payload_len);
            assert_eq!(copied, full);

            // Sub-range access and invalid/overflow range rejection.
            if desc.payload_len >= 4 {
                let sub = source.read_tensor_range(info.id, 1..4).unwrap();
                assert_eq!(sub, full[1..4]);
                assert!(matches!(
                    source.read_tensor_range(info.id, Range { start: 4, end: 1 }),
                    Err(FormatError::Invalid(_))
                ));
                assert!(matches!(
                    source.read_tensor_range(info.id, 0..desc.payload_len + 1),
                    Err(FormatError::Invalid(_))
                ));
                assert!(matches!(
                    source.read_tensor_range(info.id, u64::MAX - 2..u64::MAX),
                    Err(FormatError::Invalid(_) | FormatError::Overflow)
                ));
                let mut wrong_dst = vec![0u8; 2];
                assert!(matches!(
                    source.read_tensor_range_into(info.id, 0..4, &mut wrong_dst),
                    Err(FormatError::Invalid(_))
                ));
            }
        }
        assert!(matches!(
            source.tensor_descriptor(999_999),
            Err(FormatError::TensorNotFound(999_999))
        ));
    }

    // 2. Source-mutation & deletion protection on disk for BOTH private snapshot
    // file source AND mapped private snapshot source.
    let dir = tempfile::tempdir().unwrap();
    let model_path = dir.path().join("source.rif");
    std::fs::write(&model_path, V11_MIXED).unwrap();

    let file_src = RifReader::open_with_limits(&model_path, Limits::default(), Some(dir.path()))
        .unwrap()
        .into_file_weight_source();
    let mapped_src = RifReader::open_with_limits(&model_path, Limits::default(), Some(dir.path()))
        .unwrap()
        .into_mapped_weight_source()
        .unwrap();
    assert!(mapped_src.supports_mapped_access());
    assert_eq!(mapped_src.mapped_virtual_bytes(), V11_MIXED.len() as u64);

    // Mutate and remove the original file on disk.
    std::fs::write(&model_path, b"corrupted").unwrap();
    std::fs::remove_file(&model_path).unwrap();

    // Both validated sources must still return exact original bytes!
    let reference = RifReader::from_bytes(V11_MIXED, Limits::default()).unwrap();
    for info in reference.index().tensors() {
        let expected = reference.tensor_bytes(info.id).unwrap();
        assert_eq!(file_src.read_tensor(info.id).unwrap(), expected);
        assert_eq!(mapped_src.read_tensor(info.id).unwrap(), expected);
        let view = mapped_src.mapped_tensor_view(info.id).unwrap().unwrap();
        let backing: &[u8] = view.backing.as_ref().as_ref();
        assert_eq!(&backing[view.range], expected);
    }
}

#[test]
fn tensor_source_handles_short_reads_interrupted_io_and_detects_truncation() {
    let bytes = build_synthetic_model_rif(true, 2, 32, 64, 128, true, false);
    let truncate_flag = Arc::new(AtomicBool::new(false));
    let flaky = FlakyStream {
        inner: Cursor::new(bytes.clone()),
        max_chunk: 7,
        interrupt_every: 3,
        calls: 0,
        truncate_after_validation: Arc::clone(&truncate_flag),
        truncation_len: bytes.len() / 2,
    };

    // Open via RifReader::from_stream -> private snapshot copies cleanly across
    // 7-byte short reads and EINTR retries!
    let dir = tempfile::tempdir().unwrap();
    let reader = RifReader::from_stream(flaky, Limits::default(), Some(dir.path())).unwrap();
    let snap_src = reader.into_file_weight_source();
    let ref_reader = RifReader::from_bytes(&bytes, Limits::default()).unwrap();
    for info in ref_reader.index().tensors() {
        assert_eq!(
            snap_src.read_tensor(info.id).unwrap(),
            ref_reader.tensor_bytes(info.id).unwrap()
        );
    }

    // Now test truncation directly on a custom WeightSource backed by a truncated stream.
    let truncated_flag = Arc::new(AtomicBool::new(true));
    let base_src: Arc<dyn WeightSource> = Arc::new(
        RifReader::from_owned_bytes(SharedBytes::from_vec(bytes.clone()), Limits::default())
            .unwrap()
            .into_weight_source(WeightSourceKind::Custom),
    );
    // Construct a FlakyStream reader wrapper that fails with Truncated on read.
    #[derive(Debug)]
    struct TruncatingSource {
        base: Arc<dyn WeightSource>,
        truncate: Arc<AtomicBool>,
    }
    impl WeightSource for TruncatingSource {
        fn model_identity(&self) -> &ModelIdentity {
            self.base.model_identity()
        }
        fn index(&self) -> &Index {
            self.base.index()
        }
        fn read_tensor_range_into(
            &self,
            tensor_id: u32,
            relative_range: Range<u64>,
            dst: &mut [u8],
        ) -> std::result::Result<(), FormatError> {
            let full = self.base.read_tensor_range(tensor_id, relative_range)?;
            let mut cursor = FlakyStream {
                inner: Cursor::new(full),
                max_chunk: 5,
                interrupt_every: 2,
                calls: 0,
                truncate_after_validation: Arc::clone(&self.truncate),
                truncation_len: dst.len().saturating_sub(1),
            };
            engine_format::source::read_exact_retrying(&mut cursor, dst)
        }
    }

    let trunc_src = TruncatingSource {
        base: base_src,
        truncate: truncated_flag,
    };
    let emb_id = trunc_src
        .index()
        .tensor_by_name("token_embedding.weight")
        .unwrap()
        .id;
    assert!(matches!(
        trunc_src.read_tensor(emb_id),
        Err(FormatError::Truncated)
    ));
}

#[test]
fn residency_budget_boundaries_aliases_eviction_and_pinned_vs_lru() {
    let bytes = build_synthetic_model_rif(true, 4, 128, 64, 128, true, true);
    let source: Arc<dyn WeightSource> = Arc::new(
        RifReader::from_owned_bytes(SharedBytes::from_vec(bytes.clone()), Limits::default())
            .unwrap()
            .into_weight_source(WeightSourceKind::OwnedBytes),
    );
    let backend = CpuReferenceBackend::new();
    let cfg = engine_models::DecoderConfig::from_index(
        engine_format::runtime::Profile::DhirV1,
        source.index(),
    )
    .unwrap();
    let plan = Arc::new(ExecutionPlan::from_index(source.index(), &cfg).unwrap());
    // Tied embedding and output share the exact same canonical owner.
    assert_eq!(plan.token_embedding, plan.output_weight);
    assert!(plan.total_logical_weight_bytes > plan.total_unique_weight_bytes);

    let full_tensor_cfg = WeightResidencyConfig::streaming(u64::MAX)
        .with_io_buffer_bytes(4096)
        .with_full_tensor_embedding_and_vocab()
        .with_prefetch_depth(0);
    let reqs = plan.budget_requirements(&full_tensor_cfg).unwrap();
    let min_budget = reqs.selected_min_feasible_bytes;

    // 1. One byte below minimum feasible budget MUST be rejected upfront!
    let below_cfg = full_tensor_cfg.clone().with_budget(min_budget - 1);
    assert!(DecoderModel::load_from_weight_source(
        Arc::clone(&source),
        &below_cfg,
        CpuReferenceBackend::new()
    )
    .is_err());

    // 2. Exact minimum feasible budget MUST succeed and stay strictly within budget!
    let exact_cfg = full_tensor_cfg.clone().with_budget(min_budget);
    let exact_model = DecoderModel::load_from_weight_source(
        Arc::clone(&source),
        &exact_cfg,
        CpuReferenceBackend::new(),
    )
    .unwrap();
    let mut kv = exact_model
        .create_kv_cache(Some(16), KvCacheConfig::default())
        .unwrap();
    let _logits = exact_model.prefill(&[1, 2, 3], &mut kv).unwrap();
    let st = exact_model.residency_stats();
    assert!(
        st.peak_explicitly_resident_bytes <= min_budget,
        "peak {} exceeded exact budget {}",
        st.peak_explicitly_resident_bytes,
        min_budget
    );
    assert_eq!(st.in_flight_reserved_bytes, 0);
    assert_eq!(st.active_leased_bytes, 0);

    // 3. Mapped policy fails closed when source does not support safe mapping.
    let non_mapped: Arc<dyn WeightSource> = Arc::new(CountingNonMappedSource {
        inner: Arc::clone(&source),
        read_calls: AtomicUsize::new(0),
    });
    assert!(DecoderModel::load_from_weight_source(
        non_mapped,
        &WeightResidencyConfig::mapped(),
        CpuBackend::new()
    )
    .is_err());

    // 4. Active lease protection & alias non-double-counting on WeightResidencyManager directly.
    let layer0_bytes = plan.layers[0].unique_bytes;
    let tight_lru_budget = layer0_bytes * 2 + 4096;
    let lru_cfg = WeightResidencyConfig::hybrid(tight_lru_budget)
        .with_hybrid_cache_policy(HybridCachePolicy::Lru)
        .with_io_buffer_bytes(4096)
        .with_prefetch_depth(0);
    let mgr =
        WeightResidencyManager::prepare(Arc::clone(&source), Arc::clone(&plan), &backend, &lru_cfg)
            .unwrap();

    // Acquire layer 0 and hold its lease active while acquiring layer 1 and layer 2.
    let lease0 = mgr.acquire_layer(&plan.layers[0], &backend).unwrap();
    let st0 = mgr.stats();
    assert_eq!(st0.active_leased_bytes, layer0_bytes);
    assert_eq!(st0.backend_owned_weight_bytes, layer0_bytes);

    // Acquiring an owner already leased must NOT double-count backend_owned or active_leased!
    let dup_owner = plan.layers[0].attn_q;
    let dup_lease = mgr.acquire_owner(dup_owner, &backend).unwrap();
    assert_eq!(mgr.stats().active_leased_bytes, layer0_bytes);
    assert_eq!(mgr.stats().backend_owned_weight_bytes, layer0_bytes);
    drop(dup_lease);
    assert_eq!(mgr.stats().active_leased_bytes, layer0_bytes);

    // Acquire and drop layer 1 (enters LRU evictable cache).
    let lease1 = mgr.acquire_layer(&plan.layers[1], &backend).unwrap();
    drop(lease1);
    assert!(mgr.stats().evictable_cached_bytes >= plan.layers[1].unique_bytes);

    // Acquire layer 2: MUST evict inactive layer 1 and NEVER evict active lease0!
    let lease2 = mgr.acquire_layer(&plan.layers[2], &backend).unwrap();
    assert!(mgr.is_owner_resident(plan.layers[0].attn_q));
    assert!(mgr.stats().evictions > 0);
    assert!(mgr.stats().peak_explicitly_resident_bytes <= tight_lru_budget);
    drop(lease2);
    drop(lease0);

    // 5. Hybrid StablePinned beats BOTH Pure Streaming and Hybrid LRU on sequential
    // multi-token decoding when budget < total model bytes!
    let mid_budget = (plan.total_unique_weight_bytes * 65) / 100;
    let run_multi_tok = |cfg: WeightResidencyConfig| -> u64 {
        let m = DecoderModel::load_from_weight_source(
            Arc::clone(&source),
            &cfg,
            CpuReferenceBackend::new(),
        )
        .unwrap();
        let mut cache = m
            .create_kv_cache(Some(16), KvCacheConfig::default())
            .unwrap();
        let _ = m.prefill(&[1, 2], &mut cache).unwrap();
        m.reset_residency_counters();
        for tok in [3u32, 4, 5, 6] {
            let _ = m.decode_token(tok, &mut cache).unwrap();
        }
        let s = m.residency_stats();
        assert!(s.peak_explicitly_resident_bytes <= mid_budget);
        s.user_space_bytes_read
    };

    let pure_stream_reads = run_multi_tok(
        WeightResidencyConfig::streaming(mid_budget)
            .with_io_buffer_bytes(4096)
            .with_prefetch_depth(0),
    );
    let lru_reads = run_multi_tok(
        WeightResidencyConfig::hybrid(mid_budget)
            .with_hybrid_cache_policy(HybridCachePolicy::Lru)
            .with_io_buffer_bytes(4096)
            .with_prefetch_depth(0),
    );
    let pinned_reads = run_multi_tok(
        WeightResidencyConfig::hybrid(mid_budget)
            .with_hybrid_cache_policy(HybridCachePolicy::StablePinned)
            .with_io_buffer_bytes(4096)
            .with_prefetch_depth(0),
    );
    assert!(
        pinned_reads < pure_stream_reads,
        "Hybrid StablePinned ({pinned_reads}) must read strictly fewer bytes than pure streaming ({pure_stream_reads})"
    );
    assert!(
        pinned_reads < lru_reads,
        "Hybrid StablePinned ({pinned_reads}) must avoid LRU thrashing ({lru_reads}) on sequential decode"
    );

    // 6. Verify OperatorGroup streaming fallback triggers when budget < 1 full layer.
    let sub_layer_budget = plan.layers[0].gate_up_group_bytes + 4096 + 512;
    assert!(sub_layer_budget < plan.layers[0].unique_bytes);
    let op_cfg = WeightResidencyConfig::streaming(sub_layer_budget)
        .with_io_buffer_bytes(4096)
        .with_vocab_streaming_mode(VocabStreamingMode::Auto)
        .with_prefetch_depth(1); // must automatically fall back to depth 0!
    let op_model = DecoderModel::load_from_weight_source(
        Arc::clone(&source),
        &op_cfg,
        CpuReferenceBackend::new(),
    )
    .unwrap();
    let op_stats = op_model.residency_stats();
    assert_eq!(
        op_stats.layer_granularity,
        LayerStreamingGranularity::OperatorGroup
    );
    assert_eq!(op_stats.effective_prefetch_depth, 0);
}
