//! Runtime 6C conformance suite: uncached full dense `DecoderModel<VkBackend>` forward
//! parity across LlamaV2, DhirV1 (per-head Q/K RMSNorm), and Qwen2V1 (Q/K/V biases),
//! F32/F16/BF16/mixed weights, tied & untied embeddings, 14-point layerwise numerical
//! inspection via `forward_observed` + `diagnostic_tensor_to_f32_vec`, and ZERO
//! intermediate activation readbacks during normal execution.
#![forbid(unsafe_code)]

mod common;

use common::{
    assert_clean_teardown, build_synthetic_dense_rif, compare_f32, create_validated_vk_backend,
    physical_gpu_indices, SyntheticArch, SyntheticDenseSpec,
};
use engine_backend_cpu::CpuReferenceBackend;
use engine_format::{Limits, SharedBytes};
use engine_models::{DecoderModel, WeightResidencyConfig};
use engine_tensor::DType;
use std::collections::BTreeMap;

fn argmax(xs: &[f32]) -> usize {
    xs.iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

#[test]
#[ignore = "physical Vulkan GPU qualification test; run explicitly with -- --ignored"]
fn hw_vulkan_synthetic_dense_forward_and_layerwise_parity() {
    let configs: &[(&str, SyntheticDenseSpec)] = &[
        (
            "llama_v2_f32_tied",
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
                weight_dtype: DType::F32,
                norm_dtype: DType::F32,
                tied_embeddings: true,
                include_tokenizer: false,
                seed: 101,
            },
        ),
        (
            "llama_v2_f16_mixed_untied",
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
                tied_embeddings: false,
                include_tokenizer: false,
                seed: 202,
            },
        ),
        (
            "dhir_v1_qknorm_bf16_tied",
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
                seed: 303,
            },
        ),
        (
            "qwen2_v1_qkv_bias_bf16_tied",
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
                seed: 404,
            },
        ),
        (
            "qwen2_v1_qkv_bias_f16_untied",
            SyntheticDenseSpec {
                arch: SyntheticArch::Qwen2V1Bias,
                layers: 2,
                hidden: 128,
                intermediate: 256,
                q_heads: 8,
                kv_heads: 4,
                head_dim: 16,
                vocab: 280,
                max_pos: 64,
                weight_dtype: DType::F16,
                norm_dtype: DType::F16,
                tied_embeddings: false,
                include_tokenizer: false,
                seed: 505,
            },
        ),
    ];

    let tokens: &[u32] = &[2, 17, 45, 111, 200, 19, 88, 7, 260];

    for (dev_idx, dev_name) in physical_gpu_indices() {
        let vk = create_validated_vk_backend(dev_idx, false);
        let ctx = vk.context().clone();
        drop(vk);

        for (label, spec) in configs {
            let rif_bytes = build_synthetic_dense_rif(spec);
            let cpu_model = DecoderModel::load_from_owned_bytes_with_residency(
                SharedBytes::from_vec(rif_bytes.clone()),
                Limits::default(),
                &WeightResidencyConfig::resident(),
                CpuReferenceBackend::new(),
            )
            .expect("load synthetic model on CPU reference");

            let vk_backend = engine_backend_vk::VkBackend::from_context(ctx.clone());
            let vk_model = DecoderModel::load_from_owned_bytes_with_residency(
                SharedBytes::from_vec(rif_bytes),
                Limits::default(),
                &WeightResidencyConfig::resident(),
                vk_backend,
            )
            .expect("load synthetic model on VkBackend");

            // Confirm tied weight sharing (zero duplication in GPU memory!).
            let mem_loaded = vk_model.backend().context().memory_stats();
            assert_eq!(
                mem_loaded.unique_resident_weight_logical_bytes,
                vk_model.unique_weight_bytes(),
                "{dev_name} [{label}]: GPU logical resident weight bytes must match unique RIF owners (tied={})",
                spec.tied_embeddings
            );

            // 1. Ordinary uncached full-sequence logits: ZERO intermediate activation readbacks!
            let pre_scope = vk_model.backend().scope_stats();
            let cpu_full = cpu_model.forward_logits(tokens).unwrap();
            let vk_full = vk_model.forward_logits(tokens).unwrap();
            let post_scope = vk_model.backend().scope_stats();
            assert_eq!(
                post_scope.host_readback_count - pre_scope.host_readback_count,
                1,
                "{dev_name} [{label}]: full uncached forward must do exactly ONE final logits readback"
            );
            assert_eq!(
                post_scope.host_readback_bytes - pre_scope.host_readback_bytes,
                (tokens.len() * spec.vocab * 4) as u64
            );
            assert_eq!(
                vk_model
                    .backend()
                    .last_uncached_attention_status_flags()
                    .unwrap(),
                0
            );
            let m_full = compare_f32(&cpu_full, &vk_full);
            assert_eq!(m_full.non_finite_count, 0);
            assert!(
                m_full.max_abs <= 1e-3 && m_full.cosine_similarity >= 0.99999,
                "{dev_name} [{label}] full logits parity failed: {m_full:?}"
            );
            // Exact top-1 agreement at every position!
            for pos in 0..tokens.len() {
                let s = pos * spec.vocab;
                let e = s + spec.vocab;
                assert_eq!(
                    argmax(&cpu_full[s..e]),
                    argmax(&vk_full[s..e]),
                    "{dev_name} [{label}] top-1 mismatch at pos {pos}"
                );
            }

            // 2. Last-row logits API parity (`forward_last_logits`).
            let pre_rb = vk_model.backend().scope_stats().host_readback_count;
            let cpu_last = cpu_model.forward_last_logits(tokens).unwrap();
            let vk_last = vk_model.forward_last_logits(tokens).unwrap();
            assert_eq!(
                vk_model.backend().scope_stats().host_readback_count - pre_rb,
                1
            );
            let m_last = compare_f32(&cpu_last, &vk_last);
            assert!(
                m_last.max_abs <= 1e-3 && m_last.cosine_similarity >= 0.99999,
                "{dev_name} [{label}] last logits parity failed: {m_last:?}"
            );
            assert_eq!(argmax(&cpu_last), argmax(&vk_last));

            // 3. 14-point layerwise numerical parity using `forward_observed` +
            //    qualification-only `diagnostic_tensor_to_f32_vec` (tracked separately from
            //    ordinary inference readbacks!).
            let mut cpu_points: BTreeMap<String, Vec<f32>> = BTreeMap::new();
            let cpu_obs_t = cpu_model
                .forward_observed(tokens, |layer, stage, t| {
                    let key = match layer {
                        Some(l) => format!("layer_{l}.{stage}"),
                        None => stage.to_string(),
                    };
                    cpu_points.insert(
                        key,
                        engine_backend::Backend::tensor_to_f32_vec(cpu_model.backend(), t).unwrap(),
                    );
                })
                .unwrap();
            let cpu_obs_logits =
                engine_backend::Backend::tensor_to_f32_vec(cpu_model.backend(), &cpu_obs_t)
                    .unwrap();

            let pre_inf_rb = vk_model.backend().scope_stats().host_readback_count;
            let pre_diag_rb = vk_model.backend().scope_stats().diagnostic_readback_count;
            let mut vk_points: BTreeMap<String, Vec<f32>> = BTreeMap::new();
            let vk_obs_t = vk_model
                .forward_observed(tokens, |layer, stage, t| {
                    let key = match layer {
                        Some(l) => format!("layer_{l}.{stage}"),
                        None => stage.to_string(),
                    };
                    vk_points.insert(
                        key,
                        vk_model.backend().diagnostic_tensor_to_f32_vec(t).unwrap(),
                    );
                })
                .unwrap();
            let vk_obs_logits =
                engine_backend::Backend::tensor_to_f32_vec(vk_model.backend(), &vk_obs_t).unwrap();
            let post_obs = vk_model.backend().scope_stats();
            assert_eq!(
                post_obs.host_readback_count - pre_inf_rb,
                1,
                "{dev_name} [{label}]: diagnostic observer must NOT inflate normal inference readback count"
            );
            assert!(
                post_obs.diagnostic_readback_count - pre_diag_rb >= 14,
                "{dev_name} [{label}]: expected >=14 observed layerwise points"
            );
            assert_eq!(cpu_points.len(), vk_points.len());
            for (pt_name, c_vals) in &cpu_points {
                let v_vals = &vk_points[pt_name];
                let m = compare_f32(c_vals, v_vals);
                assert_eq!(
                    m.non_finite_count, 0,
                    "{dev_name} [{label}] point {pt_name}: NaN"
                );
                assert!(
                    m.max_abs <= 1e-3 && m.cosine_similarity >= 0.99999,
                    "{dev_name} [{label}] layerwise point {pt_name} failed: {m:?}"
                );
            }
            let m_obs = compare_f32(&cpu_obs_logits, &vk_obs_logits);
            assert!(m_obs.max_abs <= 1e-3 && m_obs.cosine_similarity >= 0.99999);

            drop(vk_model);
        }

        let check_vk = engine_backend_vk::VkBackend::from_context(ctx);
        assert_clean_teardown(&check_vk);
    }
}
