//! Runtime 6C conformance suite: 4-way cached vs uncached parity
//! (`CPU uncached`, `CPU cached`, `GPU uncached`, `GPU cached`) across LlamaV2,
//! DhirV1 (per-head Q/K RMSNorm), and Qwen2V1 (Q/K/V bias), crossing multiple
//! GPU KV cache growth boundaries.
#![forbid(unsafe_code)]

mod common;

use common::{
    assert_clean_teardown, build_synthetic_dense_rif, compare_f32, create_validated_vk_backend,
    physical_gpu_indices, SyntheticArch, SyntheticDenseSpec,
};
use engine_backend::{KvCache, KvCacheConfig};
use engine_backend_cpu::CpuReferenceBackend;
use engine_format::{Limits, SharedBytes};
use engine_models::{DecoderModel, WeightResidencyConfig};
use engine_tensor::DType;

fn argmax(xs: &[f32]) -> usize {
    xs.iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

#[test]
#[ignore = "physical Vulkan GPU qualification test; run explicitly with -- --ignored"]
fn hw_vulkan_four_way_cached_vs_uncached_parity_across_growth_boundaries() {
    let specs: &[(&str, SyntheticDenseSpec)] = &[
        (
            "llama_v2_f16",
            SyntheticDenseSpec {
                arch: SyntheticArch::LlamaV2,
                layers: 2,
                hidden: 96,
                intermediate: 192,
                q_heads: 6,
                kv_heads: 2,
                head_dim: 16,
                vocab: 280,
                max_pos: 64,
                weight_dtype: DType::F16,
                norm_dtype: DType::F32,
                tied_embeddings: true,
                include_tokenizer: false,
                seed: 601,
            },
        ),
        (
            "dhir_v1_qknorm_bf16",
            SyntheticDenseSpec {
                arch: SyntheticArch::DhirV1QkNorm,
                layers: 2,
                hidden: 128,
                intermediate: 256,
                q_heads: 8,
                kv_heads: 2,
                head_dim: 16,
                vocab: 280,
                max_pos: 64,
                weight_dtype: DType::BF16,
                norm_dtype: DType::F32,
                tied_embeddings: true,
                include_tokenizer: false,
                seed: 602,
            },
        ),
        (
            "qwen2_v1_bias_bf16",
            SyntheticDenseSpec {
                arch: SyntheticArch::Qwen2V1Bias,
                layers: 2,
                hidden: 112,
                intermediate: 224,
                q_heads: 7,
                kv_heads: 1,
                head_dim: 16,
                vocab: 280,
                max_pos: 64,
                weight_dtype: DType::BF16,
                norm_dtype: DType::BF16,
                tied_embeddings: true,
                include_tokenizer: false,
                seed: 603,
            },
        ),
    ];

    let prompt: &[u32] = &[2, 10, 21, 35, 48, 63, 77]; // 7 tokens (non-divisible by 4!)

    for (dev_idx, dev_name) in physical_gpu_indices() {
        let vk = create_validated_vk_backend(dev_idx, false);
        let ctx = vk.context().clone();
        drop(vk);

        for (label, spec) in specs {
            let rif_bytes = build_synthetic_dense_rif(spec);
            let cpu_model = DecoderModel::load_from_owned_bytes_with_residency(
                SharedBytes::from_vec(rif_bytes.clone()),
                Limits::default(),
                &WeightResidencyConfig::resident(),
                CpuReferenceBackend::new(),
            )
            .unwrap();
            let vk_model = DecoderModel::load_from_owned_bytes_with_residency(
                SharedBytes::from_vec(rif_bytes),
                Limits::default(),
                &WeightResidencyConfig::resident(),
                engine_backend_vk::VkBackend::from_context(ctx.clone()),
            )
            .unwrap();

            // Force multiple GPU KV cache growths during prefill + 12 decode steps (cap: 4 -> 8 -> 12 -> 16 -> 20).
            let kv_cfg = KvCacheConfig::with_budget(16 * 1024 * 1024)
                .with_initial_capacity(4)
                .with_growth_chunk(4);
            let mut cpu_cache = cpu_model.create_kv_cache(Some(32), kv_cfg).unwrap();
            let mut vk_cache = vk_model.create_kv_cache(Some(32), kv_cfg).unwrap();

            let mut history = prompt.to_vec();

            // Prefill step: compare all 4 paths!
            let cpu_unc = cpu_model.forward_last_logits(&history).unwrap();
            let cpu_cac = cpu_model.prefill(prompt, &mut cpu_cache).unwrap();
            let gpu_unc = vk_model.forward_last_logits(&history).unwrap();
            let gpu_cac = vk_model.prefill(prompt, &mut vk_cache).unwrap();

            assert_eq!(vk_cache.seq_len(), prompt.len());
            assert!(vk_cache.memory_details().growth_count >= 1);

            for (pair, a, b) in [
                ("cpu_unc_vs_gpu_unc", &cpu_unc, &gpu_unc),
                ("cpu_cac_vs_gpu_cac", &cpu_cac, &gpu_cac),
                ("gpu_unc_vs_gpu_cac", &gpu_unc, &gpu_cac),
                ("cpu_unc_vs_gpu_cac", &cpu_unc, &gpu_cac),
            ] {
                let m = compare_f32(a, b);
                assert_eq!(m.non_finite_count, 0);
                assert!(
                    m.max_abs <= 1e-3 && m.cosine_similarity >= 0.99999,
                    "{dev_name} [{label}] prefill {pair}: {m:?}"
                );
                assert_eq!(
                    argmax(a),
                    argmax(b),
                    "{dev_name} [{label}] prefill top1 {pair}"
                );
            }

            let mut next_tok = argmax(&gpu_cac) as u32;
            for step in 0..12 {
                history.push(next_tok);

                let cpu_u = cpu_model.forward_last_logits(&history).unwrap();
                let cpu_c = cpu_model.decode_token(next_tok, &mut cpu_cache).unwrap();
                let gpu_u = vk_model.forward_last_logits(&history).unwrap();

                let pre_rb = vk_model.backend().scope_stats().host_readback_count;
                let gpu_c = vk_model.decode_token(next_tok, &mut vk_cache).unwrap();
                assert_eq!(
                    vk_model.backend().scope_stats().host_readback_count - pre_rb,
                    1,
                    "{dev_name} [{label}] decode step {step} must do exactly 1 logits readback"
                );
                assert_eq!(vk_cache.seq_len(), history.len());

                for (pair, a, b) in [
                    ("cpu_unc_vs_gpu_unc", &cpu_u, &gpu_u),
                    ("cpu_cac_vs_gpu_cac", &cpu_c, &gpu_c),
                    ("gpu_unc_vs_gpu_cac", &gpu_u, &gpu_c),
                    ("cpu_unc_vs_gpu_cac", &cpu_u, &gpu_c),
                ] {
                    let m = compare_f32(a, b);
                    assert_eq!(m.non_finite_count, 0);
                    assert!(
                        m.max_abs <= 1e-3 && m.cosine_similarity >= 0.99999,
                        "{dev_name} [{label}] step {step} {pair}: {m:?}"
                    );
                    assert_eq!(
                        argmax(a),
                        argmax(b),
                        "{dev_name} [{label}] step {step} top1 {pair}"
                    );
                }
                next_tok = argmax(&gpu_c) as u32;
            }

            assert!(
                vk_cache.memory_details().growth_count >= 3,
                "{dev_name} [{label}]: expected >=3 GPU KV cache growth migrations"
            );
            drop((vk_cache, vk_model));
        }

        let check_vk = engine_backend_vk::VkBackend::from_context(ctx);
        assert_clean_teardown(&check_vk);
    }
}
