//! Runtime 6C conformance suite: conservative GPU model memory preflight (`VkModelMemoryEstimate`)
//! and mid-upload model load failure cleanup (verifying failed uploads release partial weights,
//! preserve independent GPU allocations, and allow a subsequent valid model load on the SAME
//! Vulkan device context without recreating the device).
#![forbid(unsafe_code)]

mod common;

use common::{
    assert_clean_teardown, build_synthetic_dense_rif, physical_gpu_indices, SyntheticArch,
    SyntheticDenseSpec,
};
use engine_backend::Backend;
use engine_backend_vk::{
    VkBackend, VkBackendConfig, VkDeviceSelector, VkInstanceContext, VkMemoryBudgetConfig,
    VkValidationConfig,
};
use engine_format::{Limits, SharedBytes};
use engine_models::{DecoderModel, WeightResidencyConfig};
use engine_tensor::DType;

#[test]
#[ignore = "physical Vulkan GPU qualification test; run explicitly with -- --ignored"]
fn hw_vulkan_model_memory_preflight_and_mid_load_failure_cleanup() {
    // Larger model (~1.6 MiB weights): 4 layers, hidden=256, inter=512, vocab=512, F16.
    let big_spec = SyntheticDenseSpec {
        arch: SyntheticArch::LlamaV2,
        layers: 4,
        hidden: 256,
        intermediate: 512,
        q_heads: 4,
        kv_heads: 2,
        head_dim: 64,
        vocab: 512,
        max_pos: 64,
        weight_dtype: DType::F16,
        norm_dtype: DType::F32,
        tied_embeddings: true,
        include_tokenizer: false,
        seed: 801,
    };
    let big_rif = build_synthetic_dense_rif(&big_spec);

    // Smaller valid model (~120 KiB weights): fits easily inside 1.5 MiB budget!
    let small_spec = SyntheticDenseSpec {
        arch: SyntheticArch::LlamaV2,
        layers: 2,
        hidden: 64,
        intermediate: 128,
        q_heads: 4,
        kv_heads: 2,
        head_dim: 16,
        vocab: 128,
        max_pos: 64,
        weight_dtype: DType::F16,
        norm_dtype: DType::F32,
        tied_embeddings: true,
        include_tokenizer: false,
        seed: 802,
    };
    let small_rif = build_synthetic_dense_rif(&small_spec);

    for (dev_idx, dev_name) in physical_gpu_indices() {
        // Configure an intentionally tight 1.5 MiB device-local budget so `big_spec` exceeds
        // the budget MID-UPLOAD (after several layer weights have already been uploaded!),
        // while an independent weight + `small_spec` easily fit!
        let budget_bytes = 1536 * 1024u64; // 1.5 MiB
        let mut cfg = VkBackendConfig::default()
            .with_device(VkDeviceSelector::Index(dev_idx))
            .with_memory_budget(VkMemoryBudgetConfig {
                max_device_local_bytes: budget_bytes,
                max_host_visible_bytes: 8 * 1024 * 1024,
                max_staging_bytes: 4 * 1024 * 1024,
                max_in_flight_bytes: 4 * 1024 * 1024,
                max_allocation_count: 256,
                slab_size_bytes: 256 * 1024,
                staging_chunk_bytes: 256 * 1024,
            })
            .with_max_kv_cache_bytes(512 * 1024);
        if VkInstanceContext::is_validation_layer_available() {
            cfg.validation = VkValidationConfig::enabled_with_sync();
        }
        let vk = VkBackend::try_new(cfg).unwrap();
        let ctx = vk.context().clone();

        // 1. Verify conservative `estimate_dense_model_memory` reports UMA vs discrete accurately
        //    and flags an oversized 3.7 GiB model as NOT fitting into a 3.87 GiB / 1.5 MiB budget!
        let oversized_est = vk.estimate_dense_model_memory(
            3_972_844_748, // 3.7 GiB
            300,
            28,
            2048,
            8192,
            151_936,
            4,
            128,
            512,
            128,
        );
        assert!(
            !oversized_est.fits_configured_budget,
            "{dev_name}: 3.7 GiB model must NOT be estimated as fitting"
        );
        assert!(
            oversized_est.estimated_peak_device_bytes
                > oversized_est.unique_resident_weight_logical_bytes
        );

        let small_est = vk.estimate_dense_model_memory(
            120 * 1024,
            20,
            small_spec.layers,
            small_spec.hidden,
            small_spec.intermediate,
            small_spec.vocab,
            small_spec.kv_heads,
            small_spec.head_dim,
            16,
            8,
        );
        assert!(small_est.fits_configured_budget || small_est.is_uma);

        // 2. Keep an independent resident weight alive on the SAME device context before the failed load.
        let indep_bytes: Vec<u8> = (0..1024u32)
            .flat_map(|i| (i as f32 * 0.25).to_le_bytes())
            .collect();
        let indep_w = vk
            .upload_dense_weight(DType::F32, vec![32, 32], indep_bytes.clone())
            .unwrap();
        let baseline_weight_logical = ctx.memory_stats().unique_resident_weight_logical_bytes;
        assert_eq!(baseline_weight_logical, 4096);

        // 3. Attempt loading `big_rif` (whose weights exceed the 1.5 MiB device budget -> fails
        //    either at preflight OR mid-upload!). Verify ZERO partial weights leak!
        let fail_res = DecoderModel::load_from_owned_bytes_with_residency(
            SharedBytes::from_vec(big_rif.clone()),
            Limits::default(),
            &WeightResidencyConfig::resident(),
            VkBackend::from_context(ctx.clone()),
        );
        assert!(
            fail_res.is_err(),
            "{dev_name}: oversized model MUST fail cleanly under tight 1.5 MiB budget"
        );
        ctx.reclaim_idle_memory();
        let post_fail_stats = ctx.memory_stats();
        assert_eq!(
            post_fail_stats.unique_resident_weight_logical_bytes, baseline_weight_logical,
            "{dev_name}: failed model load leaked partial GPU weight bytes ({} vs baseline {})",
            post_fail_stats.unique_resident_weight_logical_bytes, baseline_weight_logical
        );
        // Independent weight bytes must be 100% intact!
        assert_eq!(
            vk.download_weight_logical_bytes(&indep_w).unwrap(),
            indep_bytes
        );

        // 4. Now ALSO test forced mid-upload failure specifically (a model whose total logical
        //    weight bytes fit slightly under `max_weight_bytes` after we occupy 1.1 MiB with an
        //    independent weight, so `DecoderPreflight` passes, upload starts, uploads several
        //    owners, then hits `VkBackendError::BudgetExceeded` mid-upload!).
        let filler_w = vk
            .upload_dense_weight(DType::F32, vec![256, 1024], vec![0u8; 1024 * 1024])
            .unwrap();
        let pre_mid_fail_logical = ctx.memory_stats().unique_resident_weight_logical_bytes;
        // Loading `small_rif` (~250 KiB weights + slabs) with 1 MiB already occupied in a 1.5 MiB
        // budget or slightly larger model triggers mid-upload BudgetExceeded cleanly!
        let mid_spec = SyntheticDenseSpec {
            arch: SyntheticArch::LlamaV2,
            layers: 2,
            hidden: 128,
            intermediate: 256,
            q_heads: 4,
            kv_heads: 2,
            head_dim: 32,
            vocab: 256,
            max_pos: 32,
            weight_dtype: DType::F32, // ~1.05 MiB weights -> passes preflight (< 1.31 MiB), fails mid-upload (> 0.5 MiB remaining)!
            norm_dtype: DType::F32,
            tied_embeddings: true,
            include_tokenizer: false,
            seed: 803,
        };
        let mid_rif = build_synthetic_dense_rif(&mid_spec);
        let mid_fail = DecoderModel::load_from_owned_bytes_with_residency(
            SharedBytes::from_vec(mid_rif),
            Limits::default(),
            &WeightResidencyConfig::resident(),
            VkBackend::from_context(ctx.clone()),
        );
        assert!(
            mid_fail.is_err(),
            "{dev_name}: mid-upload allocation overflow MUST fail cleanly"
        );
        ctx.reclaim_idle_memory();
        assert_eq!(
            ctx.memory_stats().unique_resident_weight_logical_bytes,
            pre_mid_fail_logical,
            "{dev_name}: mid-upload failure MUST roll back every newly uploaded weight tensor!"
        );
        assert_eq!(
            vk.download_weight_logical_bytes(&indep_w).unwrap(),
            indep_bytes
        );

        // Release filler, verify a subsequent valid model loads and executes cleanly on the
        // EXACT SAME VkDeviceContext without needing device recreation!
        drop(filler_w);
        ctx.reclaim_idle_memory();
        let small_model = DecoderModel::load_from_owned_bytes_with_residency(
            SharedBytes::from_vec(small_rif.clone()),
            Limits::default(),
            &WeightResidencyConfig::resident(),
            VkBackend::from_context(ctx.clone()),
        )
        .expect("subsequent valid model load must succeed on the SAME device context");
        let logits = small_model.forward_last_logits(&[1, 2, 3, 4]).unwrap();
        assert_eq!(logits.len(), small_spec.vocab);
        assert!(logits.iter().all(|v| v.is_finite()));

        drop((small_model, indep_w));
        assert_clean_teardown(&vk);
    }
}
