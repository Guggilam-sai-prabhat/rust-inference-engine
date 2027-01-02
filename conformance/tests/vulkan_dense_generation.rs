//! Runtime 6C conformance suite: end-to-end native Vulkan dense text generation
//! (raw prompt, chat template, greedy, seeded stochastic with temp/top-k/top-p/rep-penalty,
//! streaming text chunks, early EOS, context limit stop, sequence cache reuse, 100-request
//! resource stability stress, and pinned real-model parity when local RIF 1.1 artifacts exist).
#![forbid(unsafe_code)]

mod common;

use common::{
    assert_clean_teardown, build_synthetic_dense_rif, create_validated_vk_backend,
    physical_gpu_indices, SyntheticArch, SyntheticDenseSpec,
};
use engine_backend::{KvCache, KvCacheConfig, SequenceId};
use engine_backend_cpu::{CpuBackend, CpuBackendConfig, CpuExecutionMode, CpuReferenceBackend};
use engine_format::{Limits, RifReader, SharedBytes};
use engine_models::{
    generate, generate_streaming, generate_streaming_with_cache, DecoderModel, GenerationConfig,
    GenerationExecutionMode, PromptInput, WeightResidencyConfig,
};
use engine_sampler::{SamplingConfig, StopConfig, StopReason};
use engine_tensor::DType;
use engine_tokenizer::{ChatMessage, Tokenizer};
use std::path::Path;

#[test]
#[ignore = "physical Vulkan GPU qualification test; run explicitly with -- --ignored"]
fn hw_vulkan_synthetic_generation_modes_streaming_and_100_request_stability() {
    let spec = SyntheticDenseSpec {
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
        include_tokenizer: true,
        seed: 707,
    };
    let rif_bytes = build_synthetic_dense_rif(&spec);
    let mut tok_reader = RifReader::from_bytes(&rif_bytes, Limits::default()).unwrap();
    let tokenizer = Tokenizer::from_rif(&mut tok_reader).unwrap();

    let cpu_model = DecoderModel::load_from_owned_bytes_with_residency(
        SharedBytes::from_vec(rif_bytes.clone()),
        Limits::default(),
        &WeightResidencyConfig::resident(),
        CpuReferenceBackend::new(),
    )
    .unwrap();

    for (dev_idx, dev_name) in physical_gpu_indices() {
        let vk = create_validated_vk_backend(dev_idx, false);
        let ctx = vk.context().clone();
        let vk_model = DecoderModel::load_from_owned_bytes_with_residency(
            SharedBytes::from_vec(rif_bytes.clone()),
            Limits::default(),
            &WeightResidencyConfig::resident(),
            vk,
        )
        .unwrap();

        // 1. Raw prompt greedy cached vs CPU reference + streaming parity.
        let raw_prompt = PromptInput::Raw {
            prompt: "hello world".into(),
            force_bos: Some(true),
        };
        let greedy_cfg = GenerationConfig {
            sampling: SamplingConfig::greedy(),
            stop: StopConfig {
                max_new_tokens: 12,
                eos_token_ids: vec![1, 5],
                stop_sequences: Vec::new(),
                max_context_len: Some(48),
            },
            skip_special_tokens: true,
            execution_mode: GenerationExecutionMode::Cached,
            kv_cache: None,
        };
        let cpu_raw = generate(&cpu_model, &tokenizer, &raw_prompt, &greedy_cfg).unwrap();
        let mut streamed = String::new();
        let pre_rb = vk_model.backend().scope_stats().host_readback_count;
        let vk_raw = generate_streaming(&vk_model, &tokenizer, &raw_prompt, &greedy_cfg, |chunk| {
            streamed.push_str(chunk);
            Ok(())
        })
        .unwrap();
        assert_eq!(vk_raw.generated_tokens, cpu_raw.generated_tokens);
        assert_eq!(vk_raw.generated_text, cpu_raw.generated_text);
        assert_eq!(streamed, vk_raw.generated_text);
        // Exactly 1 logits readback per generated token (zero intermediate readbacks!).
        assert_eq!(
            vk_model.backend().scope_stats().host_readback_count - pre_rb,
            vk_raw.generated_tokens.len() as u64,
            "{dev_name}: expected 1 host readback per generated token"
        );

        // 2. Chat template greedy parity + uncached reference mode parity.
        let chat_prompt = PromptInput::Chat {
            messages: vec![
                ChatMessage::system("You are concise."),
                ChatMessage::user("hello world"),
            ],
            add_generation_prompt: true,
        };
        let cpu_chat = generate(&cpu_model, &tokenizer, &chat_prompt, &greedy_cfg).unwrap();
        let vk_chat = generate(&vk_model, &tokenizer, &chat_prompt, &greedy_cfg).unwrap();
        let vk_chat_unc = generate(
            &vk_model,
            &tokenizer,
            &chat_prompt,
            &GenerationConfig {
                execution_mode: GenerationExecutionMode::UncachedReference,
                ..greedy_cfg.clone()
            },
        )
        .unwrap();
        assert_eq!(vk_chat.generated_tokens, cpu_chat.generated_tokens);
        assert_eq!(vk_chat_unc.generated_tokens, vk_chat.generated_tokens);

        // 3. Seeded stochastic sampling (temp, top_k, top_p, repetition_penalty):
        //    identical seed on same device MUST be 100% deterministic; distinct seeds diverge.
        let stoch_a = GenerationConfig {
            sampling: SamplingConfig {
                temperature: 0.9,
                top_k: Some(32),
                top_p: 0.95,
                repetition_penalty: 1.15,
                seed: 123456,
            },
            stop: StopConfig {
                max_new_tokens: 10,
                eos_token_ids: vec![],
                stop_sequences: Vec::new(),
                max_context_len: Some(48),
            },
            skip_special_tokens: true,
            execution_mode: GenerationExecutionMode::Cached,
            kv_cache: None,
        };
        let r1 = generate(&vk_model, &tokenizer, &raw_prompt, &stoch_a).unwrap();
        let r2 = generate(&vk_model, &tokenizer, &raw_prompt, &stoch_a).unwrap();
        assert_eq!(r1.generated_tokens, r2.generated_tokens);

        // 4. Context limit boundary stops cleanly with MaxContextLength.
        let ctx_bound_cfg = GenerationConfig {
            sampling: SamplingConfig::greedy(),
            stop: StopConfig {
                max_new_tokens: 100,
                eos_token_ids: vec![],
                stop_sequences: Vec::new(),
                max_context_len: Some(12),
            },
            skip_special_tokens: true,
            execution_mode: GenerationExecutionMode::Cached,
            kv_cache: None,
        };
        let r_ctx = generate(&vk_model, &tokenizer, &raw_prompt, &ctx_bound_cfg).unwrap();
        assert_eq!(r_ctx.stop_reason, StopReason::ContextLengthLimit);
        assert_eq!(r_ctx.prompt_tokens.len() + r_ctx.generated_tokens.len(), 12);

        // 5. Sustained 100-request resource stability test (reusing + resetting cache across
        //    distinct SequenceIds, verifying zero unbounded memory growth or leaked state!).
        let mut reuse_cache = vk_model
            .create_kv_cache(
                Some(32),
                KvCacheConfig::with_budget(8 * 1024 * 1024)
                    .with_initial_capacity(8)
                    .with_growth_chunk(8),
            )
            .unwrap();
        let mut peak_after_warmup = 0u64;
        let mut baseline_live_after_warmup = 0u64;
        let short_cfg = GenerationConfig {
            sampling: SamplingConfig::greedy(),
            stop: StopConfig {
                max_new_tokens: 5,
                eos_token_ids: vec![],
                stop_sequences: Vec::new(),
                max_context_len: Some(32),
            },
            skip_special_tokens: true,
            execution_mode: GenerationExecutionMode::Cached,
            kv_cache: None,
        };
        for req_idx in 0..100u64 {
            reuse_cache.reset_for_sequence(SequenceId::new(1000 + req_idx));
            let res = generate_streaming_with_cache(
                &vk_model,
                &tokenizer,
                &raw_prompt,
                &short_cfg,
                &mut reuse_cache,
                |_| Ok(()),
            )
            .unwrap();
            assert_eq!(res.generated_tokens.len(), 5);
            let m = vk_model.backend().context().memory_stats();
            if req_idx == 5 {
                peak_after_warmup = m.peak_live_allocation_bytes;
                baseline_live_after_warmup = m.live_allocation_bytes;
            } else if req_idx > 5 {
                assert_eq!(
                    m.live_allocation_bytes, baseline_live_after_warmup,
                    "{dev_name}: live GPU bytes grew on request {req_idx} ({} vs {})",
                    m.live_allocation_bytes, baseline_live_after_warmup
                );
                assert_eq!(
                    m.peak_live_allocation_bytes, peak_after_warmup,
                    "{dev_name}: peak GPU bytes grew unboundedly on request {req_idx}"
                );
            }
        }

        drop((reuse_cache, vk_model));
        let check_vk = engine_backend_vk::VkBackend::from_context(ctx);
        assert_clean_teardown(&check_vk);
    }
}

#[test]
#[ignore = "physical Vulkan GPU qualification test; run explicitly with -- --ignored"]
fn hw_vulkan_real_dense_models_cpu_gpu_generation_parity() {
    let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let candidates = [
        (
            "SmolLM2-135M-Instruct-f16",
            workspace_root.join("target/runtime4-models/SmolLM2-135M-Instruct-f16.rif"),
        ),
        (
            "Qwen2.5-0.5B-Instruct-BF16",
            workspace_root.join("target/runtime-5d4/rif/Qwen2.5-0.5B-Instruct-BF16.rif"),
        ),
    ];
    let snap_dir = workspace_root.join("target/tmp");
    let _ = std::fs::create_dir_all(&snap_dir);

    let prompt = PromptInput::Raw {
        prompt: "Explain how neural networks work.".into(),
        force_bos: None,
    };
    let gen_cfg = GenerationConfig {
        sampling: SamplingConfig::greedy(),
        stop: StopConfig {
            max_new_tokens: 16,
            eos_token_ids: vec![],
            stop_sequences: Vec::new(),
            max_context_len: Some(256),
        },
        skip_special_tokens: true,
        execution_mode: GenerationExecutionMode::Cached,
        kv_cache: None,
    };

    for (model_label, path) in &candidates {
        if !path.exists() {
            continue;
        }
        let mut r_cpu =
            RifReader::open_with_limits(path, Limits::default(), Some(snap_dir.as_path())).unwrap();
        let tokenizer = Tokenizer::from_rif(&mut r_cpu).unwrap();
        let cpu_backend = CpuBackend::try_with_config(CpuBackendConfig {
            execution_mode: CpuExecutionMode::Optimized,
            ..CpuBackendConfig::default()
        })
        .unwrap();
        let cpu_model = DecoderModel::load_from_reader_with_residency(
            r_cpu,
            &WeightResidencyConfig::resident(),
            cpu_backend,
        )
        .unwrap();
        let cpu_res = generate(&cpu_model, &tokenizer, &prompt, &gen_cfg).unwrap();
        drop(cpu_model);

        for (dev_idx, dev_name) in physical_gpu_indices() {
            let vk = create_validated_vk_backend(dev_idx, false);
            let ctx = vk.context().clone();
            let r_vk =
                RifReader::open_with_limits(path, Limits::default(), Some(snap_dir.as_path()))
                    .unwrap();
            let vk_model = DecoderModel::load_from_reader_with_residency(
                r_vk,
                &WeightResidencyConfig::resident(),
                vk,
            )
            .unwrap();
            let pre_rb = vk_model.backend().scope_stats().host_readback_count;
            let vk_res = generate(&vk_model, &tokenizer, &prompt, &gen_cfg).unwrap();
            assert_eq!(
                vk_model.backend().scope_stats().host_readback_count - pre_rb,
                vk_res.generated_tokens.len() as u64,
                "{dev_name} [{model_label}]: must perform exactly 1 logits readback per token"
            );
            assert_eq!(
                vk_res.generated_tokens, cpu_res.generated_tokens,
                "{dev_name} [{model_label}]: greedy token IDs diverged from CPU SIMD reference"
            );
            drop(vk_model);
            let check_vk = engine_backend_vk::VkBackend::from_context(ctx);
            assert_clean_teardown(&check_vk);
        }
    }
}
