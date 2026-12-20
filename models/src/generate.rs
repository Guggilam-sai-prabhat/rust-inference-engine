//! Hardware-neutral autoregressive generation pipeline supporting cached
//! prefill + incremental decode (default) and an uncached reference mode.

use crate::{DecoderModel, ModelError, Result};
use engine_backend::{
    Backend, BackendError, KvCache, KvCacheConfig, KvCacheError, KvCacheMemoryStats,
};
use engine_sampler::{Sampler, SamplingConfig, StopConfig, StopReason, StopSequenceFilter};
use engine_tokenizer::{ChatMessage, Tokenizer};
use std::time::{Duration, Instant};

/// Input prompt specification for text generation.
#[derive(Debug, Clone)]
pub enum PromptInput {
    /// Raw completion prompt (no chat template applied).
    Raw {
        prompt: String,
        /// `None` uses tokenizer defaults; `Some(true)` forces BOS; `Some(false)` suppresses automatic BOS.
        force_bos: Option<bool>,
    },
    /// Conversational messages formatted with the model's embedded chat template.
    Chat {
        messages: Vec<ChatMessage>,
        add_generation_prompt: bool,
    },
    /// Pre-tokenized prompt IDs (validated against vocab and context limits).
    TokenIds(Vec<u32>),
}

/// Execution mode for autoregressive generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GenerationExecutionMode {
    /// Prompt prefill followed by incremental single-token decode steps backed
    /// by a per-sequence KV cache (Runtime Milestone 3 default).
    #[default]
    Cached,
    /// Re-evaluates the full token prefix on every step without a KV cache.
    /// Preserved as an independent correctness and benchmark reference.
    UncachedReference,
}

/// Complete generation settings combining sampling, stopping, decode, and
/// execution-mode options.
#[derive(Debug, Clone)]
pub struct GenerationConfig {
    pub sampling: SamplingConfig,
    pub stop: StopConfig,
    pub skip_special_tokens: bool,
    pub execution_mode: GenerationExecutionMode,
    /// Optional explicit KV cache policy override for [`GenerationExecutionMode::Cached`].
    /// When `None`, uses the backend's `max_kv_cache_bytes` budget with bounded sizing.
    pub kv_cache: Option<KvCacheConfig>,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            sampling: SamplingConfig::greedy(),
            stop: StopConfig::default(),
            skip_special_tokens: true,
            execution_mode: GenerationExecutionMode::Cached,
            kv_cache: None,
        }
    }
}

/// Breakdown of generation-phase timings (separate from RIF load and weight prepare).
#[derive(Debug, Clone, Copy, Default)]
pub struct GenerationTimings {
    pub prompt_tokenize: Duration,
    /// Prompt prefill latency in cached mode (`None` in uncached mode or when no forward ran).
    pub prefill: Option<Duration>,
    /// Time from generation start until the first token is sampled.
    pub first_token: Option<Duration>,
    /// Aggregate time spent in incremental decode steps (excluding prefill).
    pub decode: Duration,
    /// Number of incremental decode steps executed.
    pub decode_steps: usize,
    /// Total wall time of the generation loop (prefill + sampling + decode + streaming).
    pub generation: Duration,
}

/// Result returned after autoregressive generation terminates.
#[derive(Debug, Clone)]
pub struct GenerationResult {
    pub formatted_prompt: Option<String>,
    pub prompt_tokens: Vec<u32>,
    pub generated_tokens: Vec<u32>,
    pub generated_text: String,
    pub stop_reason: StopReason,
    pub effective_max_context: usize,
    pub execution_mode: GenerationExecutionMode,
    pub kv_cache_stats: Option<KvCacheMemoryStats>,
    pub timings: GenerationTimings,
}

/// Run autoregressive generation and collect the complete generated text.
pub fn generate<B: Backend>(
    model: &DecoderModel<B>,
    tokenizer: &Tokenizer,
    prompt: &PromptInput,
    config: &GenerationConfig,
) -> Result<GenerationResult> {
    generate_streaming(model, tokenizer, prompt, config, |_| Ok(()))
}

/// Run autoregressive generation, invoking `on_chunk` with every newly
/// completed UTF-8-safe, stop-sequence-filtered text chunk as tokens are decoded.
pub fn generate_streaming<B, F>(
    model: &DecoderModel<B>,
    tokenizer: &Tokenizer,
    prompt: &PromptInput,
    config: &GenerationConfig,
    on_chunk: F,
) -> Result<GenerationResult>
where
    B: Backend,
    F: FnMut(&str) -> std::result::Result<(), String>,
{
    let prepared = prepare_generation(model, tokenizer, prompt, config)?;
    match config.execution_mode {
        GenerationExecutionMode::Cached => {
            let max_total = prepared
                .prompt_tokens
                .len()
                .saturating_add(config.stop.max_new_tokens)
                .min(prepared.effective_max_context);
            let max_cached_tokens = max_total
                .saturating_sub(1)
                .max(prepared.prompt_tokens.len());

            let cache_cfg = match config.kv_cache {
                Some(cfg) => cfg,
                None => {
                    let budget = model.backend().capabilities().max_kv_cache_bytes;
                    let spec = model.kv_cache_spec(Some(prepared.effective_max_context))?;
                    let max_budget_tokens = spec
                        .max_tokens_within_budget(budget)
                        .map_err(BackendError::KvCache)?;
                    let initial_cap = if prepared.prompt_tokens.len() > max_budget_tokens {
                        prepared.prompt_tokens.len()
                    } else if max_cached_tokens <= 256 {
                        max_cached_tokens.min(max_budget_tokens)
                    } else {
                        prepared
                            .prompt_tokens
                            .len()
                            .max(256)
                            .min(max_cached_tokens)
                            .min(max_budget_tokens)
                    };
                    KvCacheConfig::with_budget(budget).with_initial_capacity(initial_cap)
                }
            };
            let mut cache =
                model.create_kv_cache(Some(prepared.effective_max_context), cache_cfg)?;
            run_cached_generation(model, tokenizer, config, prepared, &mut cache, on_chunk)
        }
        GenerationExecutionMode::UncachedReference => {
            run_uncached_generation(model, tokenizer, config, prepared, on_chunk)
        }
    }
}

/// Run cached autoregressive generation using a caller-owned, reset (`seq_len == 0`)
/// KV cache instance so callers can reuse allocated cache buffers or manage
/// independent sequence states explicitly.
pub fn generate_streaming_with_cache<B, F>(
    model: &DecoderModel<B>,
    tokenizer: &Tokenizer,
    prompt: &PromptInput,
    config: &GenerationConfig,
    cache: &mut B::KvCache,
    on_chunk: F,
) -> Result<GenerationResult>
where
    B: Backend,
    F: FnMut(&str) -> std::result::Result<(), String>,
{
    if config.execution_mode != GenerationExecutionMode::Cached {
        return Err(ModelError::InvalidInput(
            "generate_streaming_with_cache requires GenerationExecutionMode::Cached".into(),
        ));
    }
    if !cache.is_empty() {
        return Err(BackendError::KvCache(KvCacheError::InvalidPosition {
            expected_pos: 0,
            actual_pos: cache.seq_len(),
        })
        .into());
    }
    let mut prepared = prepare_generation(model, tokenizer, prompt, config)?;
    let cache_max = cache.spec().max_seq_len;
    if let Some(requested) = config.stop.max_context_len {
        if requested > cache_max {
            return Err(BackendError::KvCache(KvCacheError::ContextLimitExceeded {
                requested_tokens: requested,
                max_seq_len: cache_max,
            })
            .into());
        }
    } else {
        prepared.effective_max_context = prepared.effective_max_context.min(cache_max);
    }
    if prepared.prompt_tokens.len() > prepared.effective_max_context {
        return Err(ModelError::InvalidInput(format!(
            "prompt length ({} tokens) exceeds effective context length ({})",
            prepared.prompt_tokens.len(),
            prepared.effective_max_context
        )));
    }
    run_cached_generation(model, tokenizer, config, prepared, cache, on_chunk)
}

struct PreparedGeneration {
    sampler: Sampler,
    effective_max_context: usize,
    formatted_prompt: Option<String>,
    prompt_tokens: Vec<u32>,
    prompt_tokenize: Duration,
}

fn prepare_generation<B: Backend>(
    model: &DecoderModel<B>,
    tokenizer: &Tokenizer,
    prompt: &PromptInput,
    config: &GenerationConfig,
) -> Result<PreparedGeneration> {
    if tokenizer.vocab_size() != model.config().vocab_size {
        return Err(ModelError::InvalidInput(format!(
            "tokenizer vocab_size ({}) does not match model vocab_size ({})",
            tokenizer.vocab_size(),
            model.config().vocab_size
        )));
    }
    config.stop.validate()?;
    let sampler = Sampler::new(config.sampling.clone())?;

    let model_max_ctx = model.effective_max_context();
    let effective_max_context = match config.stop.max_context_len {
        Some(requested) => {
            if requested > model_max_ctx {
                return Err(ModelError::InvalidInput(format!(
                    "requested max_context_len ({requested}) exceeds model/backend limit ({model_max_ctx})"
                )));
            }
            requested
        }
        None => model_max_ctx,
    };

    let t_tok = Instant::now();
    let (formatted_prompt, prompt_tokens) = match prompt {
        PromptInput::Raw { prompt, force_bos } => {
            let ids = tokenizer.encode_prompt(prompt, *force_bos)?;
            (Some(prompt.clone()), ids)
        }
        PromptInput::Chat {
            messages,
            add_generation_prompt,
        } => {
            let (rendered, ids) = tokenizer.encode_chat(messages, *add_generation_prompt)?;
            (Some(rendered), ids)
        }
        PromptInput::TokenIds(ids) => (None, ids.clone()),
    };
    let prompt_tokenize = t_tok.elapsed();

    if prompt_tokens.is_empty() {
        return Err(ModelError::InvalidInput(
            "prompt tokenized to zero tokens; at least one input token is required".into(),
        ));
    }
    for &id in &prompt_tokens {
        if id as usize >= model.config().vocab_size {
            return Err(ModelError::InvalidInput(format!(
                "prompt token id {id} is out of bounds for vocab_size {}",
                model.config().vocab_size
            )));
        }
    }
    if prompt_tokens.len() > effective_max_context {
        return Err(ModelError::InvalidInput(format!(
            "prompt length ({} tokens) exceeds effective context length ({effective_max_context})",
            prompt_tokens.len()
        )));
    }

    Ok(PreparedGeneration {
        sampler,
        effective_max_context,
        formatted_prompt,
        prompt_tokens,
        prompt_tokenize,
    })
}

fn run_cached_generation<B, F>(
    model: &DecoderModel<B>,
    tokenizer: &Tokenizer,
    config: &GenerationConfig,
    mut prepared: PreparedGeneration,
    cache: &mut B::KvCache,
    mut on_chunk: F,
) -> Result<GenerationResult>
where
    B: Backend,
    F: FnMut(&str) -> std::result::Result<(), String>,
{
    let max_new = config.stop.max_new_tokens;
    let effective_max_context = prepared.effective_max_context;
    let max_total = prepared
        .prompt_tokens
        .len()
        .saturating_add(max_new)
        .min(effective_max_context);

    let mut sequence = Vec::with_capacity(max_total);
    sequence.extend_from_slice(&prepared.prompt_tokens);

    let mut generated_tokens =
        Vec::with_capacity(max_total.saturating_sub(prepared.prompt_tokens.len()));
    let mut generated_text = String::new();
    let mut stream_decoder = tokenizer.stream_decoder(config.skip_special_tokens);
    let mut stop_filter = StopSequenceFilter::new(config.stop.stop_sequences.clone());
    let mut stop_reason = StopReason::MaxNewTokens;

    let t_gen = Instant::now();
    let mut prefill = None;
    let mut first_token = None;
    let mut decode = Duration::ZERO;
    let mut decode_steps = 0usize;

    if max_new > 0 {
        if sequence.len() >= effective_max_context {
            stop_reason = StopReason::ContextLengthLimit;
        } else {
            let t_prefill = Instant::now();
            let mut logits = model.prefill(&prepared.prompt_tokens, cache)?;
            prefill = Some(t_prefill.elapsed());

            loop {
                let next_token = prepared.sampler.sample(&logits, &sequence)?;
                if first_token.is_none() {
                    first_token = Some(t_gen.elapsed());
                }

                if config.stop.is_eos(next_token) {
                    stop_reason = StopReason::EosToken(next_token);
                    break;
                }

                sequence.push(next_token);
                generated_tokens.push(next_token);

                let decoded_chunk = stream_decoder.push(next_token)?;
                if !decoded_chunk.is_empty() {
                    let (safe, matched) = stop_filter.push(&decoded_chunk);
                    if !safe.is_empty() {
                        on_chunk(&safe).map_err(ModelError::InvalidInput)?;
                        generated_text.push_str(&safe);
                    }
                    if let Some(seq) = matched {
                        stop_reason = StopReason::StopSequence(seq);
                        break;
                    }
                }

                if generated_tokens.len() >= max_new {
                    stop_reason = StopReason::MaxNewTokens;
                    break;
                }
                if sequence.len() >= effective_max_context {
                    stop_reason = StopReason::ContextLengthLimit;
                    break;
                }

                let t_dec = Instant::now();
                logits = model.decode_token(next_token, cache)?;
                decode += t_dec.elapsed();
                decode_steps += 1;
            }
        }
    }

    flush_stream_tail(
        &mut stop_reason,
        &mut stream_decoder,
        &mut stop_filter,
        &mut generated_text,
        &mut on_chunk,
    )?;

    let generation = t_gen.elapsed();

    Ok(GenerationResult {
        formatted_prompt: prepared.formatted_prompt,
        prompt_tokens: prepared.prompt_tokens,
        generated_tokens,
        generated_text,
        stop_reason,
        effective_max_context,
        execution_mode: GenerationExecutionMode::Cached,
        kv_cache_stats: Some(cache.memory_stats()),
        timings: GenerationTimings {
            prompt_tokenize: prepared.prompt_tokenize,
            prefill,
            first_token,
            decode,
            decode_steps,
            generation,
        },
    })
}

fn run_uncached_generation<B, F>(
    model: &DecoderModel<B>,
    tokenizer: &Tokenizer,
    config: &GenerationConfig,
    mut prepared: PreparedGeneration,
    mut on_chunk: F,
) -> Result<GenerationResult>
where
    B: Backend,
    F: FnMut(&str) -> std::result::Result<(), String>,
{
    let max_new = config.stop.max_new_tokens;
    let effective_max_context = prepared.effective_max_context;
    let max_total = prepared
        .prompt_tokens
        .len()
        .saturating_add(max_new)
        .min(effective_max_context);

    let mut sequence = Vec::with_capacity(max_total);
    sequence.extend_from_slice(&prepared.prompt_tokens);

    let mut generated_tokens =
        Vec::with_capacity(max_total.saturating_sub(prepared.prompt_tokens.len()));
    let mut generated_text = String::new();
    let mut stream_decoder = tokenizer.stream_decoder(config.skip_special_tokens);
    let mut stop_filter = StopSequenceFilter::new(config.stop.stop_sequences.clone());
    let mut stop_reason = StopReason::MaxNewTokens;

    let t_gen = Instant::now();
    let mut first_token = None;

    while generated_tokens.len() < max_new {
        if sequence.len() >= effective_max_context {
            stop_reason = StopReason::ContextLengthLimit;
            break;
        }

        let logits = model.forward_last_logits(&sequence)?;
        let next_token = prepared.sampler.sample(&logits, &sequence)?;
        if first_token.is_none() {
            first_token = Some(t_gen.elapsed());
        }

        if config.stop.is_eos(next_token) {
            stop_reason = StopReason::EosToken(next_token);
            break;
        }

        sequence.push(next_token);
        generated_tokens.push(next_token);

        let decoded_chunk = stream_decoder.push(next_token)?;
        if !decoded_chunk.is_empty() {
            let (safe, matched) = stop_filter.push(&decoded_chunk);
            if !safe.is_empty() {
                on_chunk(&safe).map_err(ModelError::InvalidInput)?;
                generated_text.push_str(&safe);
            }
            if let Some(seq) = matched {
                stop_reason = StopReason::StopSequence(seq);
                break;
            }
        }
    }

    flush_stream_tail(
        &mut stop_reason,
        &mut stream_decoder,
        &mut stop_filter,
        &mut generated_text,
        &mut on_chunk,
    )?;

    let generation = t_gen.elapsed();

    Ok(GenerationResult {
        formatted_prompt: prepared.formatted_prompt,
        prompt_tokens: prepared.prompt_tokens,
        generated_tokens,
        generated_text,
        stop_reason,
        effective_max_context,
        execution_mode: GenerationExecutionMode::UncachedReference,
        kv_cache_stats: None,
        timings: GenerationTimings {
            prompt_tokenize: prepared.prompt_tokenize,
            prefill: None,
            first_token,
            decode: Duration::ZERO,
            decode_steps: 0,
            generation,
        },
    })
}

fn flush_stream_tail<F>(
    stop_reason: &mut StopReason,
    stream_decoder: &mut engine_tokenizer::StreamDecoder<'_>,
    stop_filter: &mut StopSequenceFilter,
    generated_text: &mut String,
    on_chunk: &mut F,
) -> Result<()>
where
    F: FnMut(&str) -> std::result::Result<(), String>,
{
    if !matches!(stop_reason, StopReason::StopSequence(_)) {
        let trailing_utf8 = stream_decoder.finish();
        if !trailing_utf8.is_empty() {
            let (safe, matched) = stop_filter.push(&trailing_utf8);
            if !safe.is_empty() {
                on_chunk(&safe).map_err(ModelError::InvalidInput)?;
                generated_text.push_str(&safe);
            }
            if let Some(seq) = matched {
                *stop_reason = StopReason::StopSequence(seq);
            }
        }
        if !matches!(stop_reason, StopReason::StopSequence(_)) {
            let tail = stop_filter.finish();
            if !tail.is_empty() {
                on_chunk(&tail).map_err(ModelError::InvalidInput)?;
                generated_text.push_str(&tail);
            }
        }
    }
    Ok(())
}
