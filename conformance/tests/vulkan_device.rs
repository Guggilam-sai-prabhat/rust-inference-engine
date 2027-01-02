//! Vulkan device discovery, selection, capability negotiation, and fail-closed
//! Backend contract conformance tests.
#![forbid(unsafe_code)]

use engine_backend::{Backend, WeightEncoding};
use engine_backend_vk::{
    admit_runtime_features, format_uuid, parse_uuid, select_physical_device, VkApiVersion,
    VkBackend, VkBackendConfig, VkBackendError, VkDeviceContext, VkDeviceKind, VkDeviceSelector,
    VkInstanceContext, VkValidationConfig, MIN_REQUIRED_VULKAN_API,
};
use engine_models::{DecoderModel, WeightResidencyConfig};
use engine_tensor::{BlockEncoding, DType};

// ---- Pure GPU-independent tests (always executed in CPU-only CI) ----

#[test]
fn vulkan_selector_and_uuid_roundtrip_without_hardware() {
    let raw = "ba8da594-142b-4ad3-84a7-2b54e6b34808";
    let parsed = parse_uuid(raw).expect("valid uuid");
    assert_eq!(format_uuid(parsed), raw);
    assert_eq!(
        VkDeviceSelector::parse_str(raw).unwrap(),
        VkDeviceSelector::Uuid(parsed)
    );
    assert_eq!(
        VkDeviceSelector::parse_str("auto").unwrap(),
        VkDeviceSelector::Auto
    );
    assert_eq!(
        VkDeviceSelector::parse_str("0").unwrap(),
        VkDeviceSelector::Index(0)
    );
    assert!(matches!(
        VkDeviceSelector::parse_str("invalid-selector"),
        Err(VkBackendError::InvalidDeviceSelection(_))
    ));
    assert!(matches!(
        select_physical_device(&[], &VkDeviceSelector::Auto, false),
        Err(VkBackendError::NoCompatibleDevice(_))
    ));
}

#[test]
fn vulkan_api_version_comparison_enforces_1_2_baseline() {
    assert!(!VkApiVersion::new(1, 1, 107).meets(MIN_REQUIRED_VULKAN_API));
    assert!(VkApiVersion::new(1, 2, 0).meets(MIN_REQUIRED_VULKAN_API));
    assert!(VkApiVersion::new(1, 2, 133).meets(MIN_REQUIRED_VULKAN_API));
    assert!(VkApiVersion::new(1, 3, 215).meets(MIN_REQUIRED_VULKAN_API));
    assert!(VkApiVersion::new(1, 4, 363).meets(MIN_REQUIRED_VULKAN_API));
}

// ---- Physical GPU qualification tests (explicit opt-in via `-- --ignored`) ----

#[test]
#[ignore = "physical Vulkan GPU qualification test; run explicitly with -- --ignored"]
fn hw_vulkan_init_enumeration_selection_and_fail_closed_backend() {
    let val_cfg = if VkInstanceContext::is_validation_layer_available() {
        VkValidationConfig::enabled_with_sync()
    } else {
        VkValidationConfig::default()
    };
    let instance = VkInstanceContext::new(&val_cfg).expect("physical Vulkan loader required");
    assert!(instance.loader_api_version().meets(MIN_REQUIRED_VULKAN_API));

    let devices = instance
        .enumerate_devices()
        .expect("enumerate physical devices");
    assert!(
        !devices.is_empty(),
        "expected at least one physical Vulkan device"
    );

    let auto_idx = select_physical_device(&devices, &VkDeviceSelector::Auto, false)
        .expect("hardware qualification requires a non-software Vulkan 1.2+ physical GPU");
    let chosen = &devices[auto_idx];
    assert!(
        chosen.kind.is_physical_gpu(),
        "expected physical GPU, got {:?}",
        chosen.kind
    );
    assert!(chosen.api_version.meets(MIN_REQUIRED_VULKAN_API));
    assert!(chosen.capabilities.has_compute_queue);

    // Explicit out-of-range index must fail closed (never silently fall back).
    assert!(matches!(
        select_physical_device(&devices, &VkDeviceSelector::Index(9999), false),
        Err(VkBackendError::InvalidDeviceSelection(_))
    ));

    // Verify feature admission distinguishes hardware support from runtime enabled.
    let cfg = VkBackendConfig::default()
        .with_device(VkDeviceSelector::Index(auto_idx))
        .with_validation(val_cfg.enabled);
    let enabled = admit_runtime_features(chosen, &cfg, val_cfg.enabled, false, false).unwrap();
    assert!(enabled.baseline_vulkan_1_2_compute);
    assert!(!enabled.shader_float16);
    assert!(!enabled.shader_integer_dot_product);
    assert!(chosen.capabilities.engine_implemented.dense_weight_upload);
    assert!(
        chosen
            .capabilities
            .engine_implemented
            .dense_embedding_lookup
    );
    assert!(chosen.capabilities.engine_implemented.dense_matvec);
    assert!(chosen.capabilities.engine_implemented.dense_matmul);
    assert!(chosen.capabilities.engine_implemented.dense_linear_f32);
    assert!(chosen.capabilities.engine_implemented.dense_linear_f16);
    assert!(chosen.capabilities.engine_implemented.dense_linear_bf16);
    assert!(chosen.capabilities.engine_implemented.dense_linear_grouped);
    assert!(chosen.capabilities.engine_implemented.dense_linear_batch);
    assert!(chosen.capabilities.engine_implemented.rms_norm);
    assert!(chosen.capabilities.engine_implemented.rope_split_half);
    assert!(chosen.capabilities.engine_implemented.swiglu);
    assert!(chosen.capabilities.engine_implemented.residual_add);
    assert!(chosen.capabilities.engine_implemented.metadata_reshape);
    assert!(chosen.capabilities.engine_implemented.slice_last_row);
    assert!(chosen.capabilities.engine_implemented.zeros_fill);
    assert!(
        chosen
            .capabilities
            .engine_implemented
            .explicit_host_readback
    );
    assert!(chosen.capabilities.engine_implemented.attention_gqa);
    assert!(chosen.capabilities.engine_implemented.gpu_kv_cache);
    assert!(chosen.capabilities.engine_implemented.full_llm_inference);
    assert!(!chosen.capabilities.engine_implemented.quantized_linear);
    assert!(
        !chosen
            .capabilities
            .engine_implemented
            .moe_routing_and_experts
    );
    assert!(
        !chosen
            .capabilities
            .engine_implemented
            .streaming_weight_residency
    );

    // Create logical device context via explicit index and via UUID (if present).
    let ctx =
        VkDeviceContext::from_instance(&instance, cfg.clone()).expect("create VkDeviceContext");
    assert_eq!(ctx.device_info().index, auto_idx);
    assert!(!ctx.is_device_lost());
    let report = ctx.inspect_report();
    assert_eq!(report.device_name, chosen.name);
    assert!(report.full_llm_inference_available);

    if let Some(uuid) = chosen.device_uuid {
        let ctx_uuid = VkDeviceContext::from_instance(
            &instance,
            VkBackendConfig::default().with_device(VkDeviceSelector::Uuid(uuid)),
        )
        .expect("select by UUID");
        assert_eq!(ctx_uuid.device_info().device_uuid, Some(uuid));
    }

    // Verify hardware-neutral Backend adapter (`VkBackend`) Runtime 6C capabilities:
    // 1. Admits dense F32/F16/BF16 resident models with bounded head_dim <= 256.
    // 2. Keeps packed quantized block encodings, MoE, and streaming/hybrid residency fail-closed.
    // 3. Supports native causal_gqa + GPU KV cache while rejecting non-model / quantized RIF artifacts.
    let backend = VkBackend::try_new(cfg).expect("create VkBackend");
    let caps = backend.capabilities();
    assert_eq!(
        caps.supported_dense_dtypes,
        &[DType::F32, DType::F16, DType::BF16]
    );
    assert!(caps.supported_linear_block_encodings.is_empty());
    assert!(caps.supported_embedding_block_encodings.is_empty());
    assert!(caps.supported_norm_block_encodings.is_empty());
    assert!(!caps.supports_moe);
    assert!(!caps.supports_streaming_residency);
    assert_eq!(caps.max_head_dim, engine_backend_vk::MAX_ATTN_HEAD_DIM);
    assert!(caps.max_context_len > 0);
    assert!(caps.max_kv_cache_bytes > 0);
    assert!(caps.supports_full_model_execution());

    // Dense weight uploads succeed for F32/F16/BF16.
    let w_f32 = backend
        .upload_dense_weight(DType::F32, vec![4, 4], vec![0u8; 64])
        .expect("F32 dense weight upload succeeds");
    assert_eq!(w_f32.logical_byte_len(), 64);
    let w_f16 = backend
        .upload_weight(WeightEncoding::Dense(DType::F16), vec![2, 2], vec![0u8; 8])
        .expect("F16 dense weight upload succeeds");
    assert_eq!(w_f16.logical_byte_len(), 8);
    let w_bf16 = backend
        .upload_weight(WeightEncoding::Dense(DType::BF16), vec![3, 1], vec![0u8; 6])
        .expect("BF16 dense weight upload succeeds");
    assert_eq!(w_bf16.logical_byte_len(), 6);
    assert_eq!(w_bf16.physical_storage_byte_len(), 8);
    drop((w_f32, w_f16, w_bf16));

    // Runtime defense-in-depth: quantized/unsupported encodings & MoE ops remain fail-closed.
    assert!(backend
        .upload_dense_weight(DType::U8, vec![4, 4], vec![0u8; 16])
        .is_err());
    assert!(backend
        .upload_quantized_weight(BlockEncoding::Q8_0, vec![1, 32], vec![0u8; 34])
        .is_err());
    assert!(backend
        .upload_weight(
            WeightEncoding::Block(BlockEncoding::Q8_0),
            vec![1, 32],
            vec![0u8; 34]
        )
        .is_err());
    let dummy_t = backend.zeros(vec![1, 1, 4]).expect("zeros tensor");
    let attn_out = backend
        .causal_gqa(&dummy_t, &dummy_t, &dummy_t, 0.5)
        .expect("Runtime 6C native causal_gqa succeeds");
    assert_eq!(backend.tensor_to_f32_vec(&attn_out).unwrap(), vec![0.0; 4]);
    let dummy_2d = backend.zeros(vec![2, 4]).expect("zeros 2d");
    assert!(backend.gather_rows(&dummy_2d, &[0]).is_err());
    drop((attn_out, dummy_t, dummy_2d));
    backend.synchronize().unwrap();

    // Passing a non-decoder fixture (`org.rif.fixture`) or quantized RIF still fails closed at admission.
    let golden = include_bytes!("../fixtures/rif/v11-dense.rif");
    let load_res = DecoderModel::load_from_owned_bytes_with_residency(
        engine_format::SharedBytes::from_vec(golden.to_vec()),
        engine_format::Limits::default(),
        &WeightResidencyConfig::resident(),
        backend,
    );
    assert!(
        load_res.is_err(),
        "unsupported architecture fixture must still fail closed during admission"
    );

    if val_cfg.enabled {
        ctx.check_validation_errors()
            .expect("zero validation errors during device init & inspection");
    }
}

#[test]
#[ignore = "physical Vulkan GPU qualification test; run explicitly with -- --ignored"]
fn hw_vulkan_enumerates_all_physical_gpus_and_checks_secondary_if_present() {
    let instance = VkInstanceContext::new(&VkValidationConfig::default()).expect("loader");
    let devices = instance.enumerate_devices().expect("enumerate");
    for d in &devices {
        if d.kind == VkDeviceKind::IntegratedGpu && d.meets_compute_baseline() {
            let ctx = VkDeviceContext::from_instance(
                &instance,
                VkBackendConfig::default().with_device(VkDeviceSelector::Index(d.index)),
            )
            .expect("initialize integrated GPU");
            let rep = ctx.inspect_report();
            assert_eq!(rep.device_kind, VkDeviceKind::IntegratedGpu);
            assert!(rep.full_llm_inference_available);
        }
    }
}
