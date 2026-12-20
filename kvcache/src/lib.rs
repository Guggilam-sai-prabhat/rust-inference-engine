//! Hardware-neutral KV cache specification, memory budgeting, checked sizing,
//! and per-sequence state interface.
//!
//! Concrete storage layouts (CPU buffers, future Vulkan device buffers, or
//! future paged blocks in Milestone 6) remain private to each backend
//! implementation behind `engine_backend::Backend::KvCache`.
#![forbid(unsafe_code)]

use engine_tensor::DType;

/// Default memory budget per KV cache instance (1 GiB).
pub const DEFAULT_MAX_KV_CACHE_BYTES: u64 = 1 << 30;

/// Default minimum token increment when dynamically growing cache capacity.
pub const DEFAULT_GROWTH_CHUNK_TOKENS: usize = 64;

/// Opaque sequence identifier preparing per-sequence KV cache ownership for
/// future concurrent multi-request execution without implementing scheduling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub struct SequenceId(pub u64);

impl SequenceId {
    pub const fn new(id: u64) -> Self {
        Self(id)
    }

    pub const fn raw(self) -> u64 {
        self.0
    }
}

/// Errors returned during KV cache sizing, allocation, validation, or mutation.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum KvCacheError {
    #[error("invalid KV cache specification: {0}")]
    InvalidSpec(String),
    #[error("KV cache arithmetic overflow in {0}")]
    Overflow(&'static str),
    #[error(
        "KV cache memory budget exceeded: {capacity_tokens} token(s) require {requested_bytes} bytes, budget is {budget_bytes} bytes"
    )]
    BudgetExceeded {
        requested_bytes: u64,
        budget_bytes: u64,
        capacity_tokens: usize,
    },
    #[error(
        "KV cache context limit exceeded: requested {requested_tokens} token(s), max_seq_len is {max_seq_len}"
    )]
    ContextLimitExceeded {
        requested_tokens: usize,
        max_seq_len: usize,
    },
    #[error("KV cache layer index {layer} out of bounds for layer_count {layer_count}")]
    InvalidLayer { layer: usize, layer_count: usize },
    #[error("KV cache position mismatch: expected {expected_pos}, got {actual_pos}")]
    InvalidPosition {
        expected_pos: usize,
        actual_pos: usize,
    },
    #[error("KV cache shape mismatch: expected {expected}, got {actual}")]
    ShapeMismatch { expected: String, actual: String },
    #[error("KV cache incompatible with model: {0}")]
    CacheMismatch(String),
    #[error(
        "KV cache inconsistent state at layer {layer}: layer length is {layer_len}, expected {expected_len}"
    )]
    InconsistentState {
        layer: usize,
        layer_len: usize,
        expected_len: usize,
    },
}

pub type Result<T> = std::result::Result<T, KvCacheError>;

/// Hardware-neutral geometry and storage precision for one sequence's KV cache.
///
/// Storage is sized strictly from `kv_heads` (not `query_heads`) so grouped-query
/// attention models store only the actual KV heads per layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvCacheSpec {
    /// Number of transformer decoder layers with independent K/V buffers.
    pub layer_count: usize,
    /// Number of key/value attention heads per layer (GQA KV head count).
    pub kv_heads: usize,
    /// Dimension of each attention head.
    pub head_dim: usize,
    /// Hard upper bound on cached sequence length (enforcing model/effective context).
    pub max_seq_len: usize,
    /// Storage element dtype for cached K and V entries (`DType::F32` in Milestone 3).
    pub dtype: DType,
}

impl KvCacheSpec {
    /// Create a reference FP32 KV cache specification.
    pub const fn f32(
        layer_count: usize,
        kv_heads: usize,
        head_dim: usize,
        max_seq_len: usize,
    ) -> Self {
        Self {
            layer_count,
            kv_heads,
            head_dim,
            max_seq_len,
            dtype: DType::F32,
        }
    }

    /// Validate dimensions, dtype, and checked per-token storage sizing.
    pub fn validate(&self) -> Result<()> {
        if self.layer_count == 0 {
            return Err(KvCacheError::InvalidSpec(
                "layer_count must be positive".into(),
            ));
        }
        if self.kv_heads == 0 {
            return Err(KvCacheError::InvalidSpec(
                "kv_heads must be positive".into(),
            ));
        }
        if self.head_dim == 0 {
            return Err(KvCacheError::InvalidSpec(
                "head_dim must be positive".into(),
            ));
        }
        if self.max_seq_len == 0 {
            return Err(KvCacheError::InvalidSpec(
                "max_seq_len must be positive".into(),
            ));
        }
        if self.dtype != DType::F32 {
            return Err(KvCacheError::InvalidSpec(format!(
                "unsupported KV cache dtype {}; Runtime Milestone 3 requires F32",
                self.dtype
            )));
        }
        let _ = self.kv_width()?;
        let _ = self.bytes_per_token()?;
        Ok(())
    }

    /// Number of scalar elements stored per token per tensor (`kv_heads * head_dim`).
    pub fn kv_width(&self) -> Result<usize> {
        self.kv_heads
            .checked_mul(self.head_dim)
            .ok_or(KvCacheError::Overflow("kv_heads * head_dim"))
    }

    /// Element width in bytes for `self.dtype`.
    pub fn elem_bytes(&self) -> Result<u64> {
        match self.dtype {
            DType::F32 => Ok(4),
            other => Err(KvCacheError::InvalidSpec(format!(
                "unsupported KV cache dtype {other}; Runtime Milestone 3 requires F32"
            ))),
        }
    }

    /// Total bytes per token for one layer (both K and V tensors).
    pub fn bytes_per_token_per_layer(&self) -> Result<u64> {
        let kv_width = u64::try_from(self.kv_width()?)
            .map_err(|_| KvCacheError::Overflow("kv_width to u64"))?;
        let elem = self.elem_bytes()?;
        kv_width
            .checked_mul(elem)
            .and_then(|one_tensor| one_tensor.checked_mul(2))
            .ok_or(KvCacheError::Overflow("bytes_per_token_per_layer"))
    }

    /// Total bytes per token across all decoder layers (both K and V).
    pub fn bytes_per_token(&self) -> Result<u64> {
        let layers = u64::try_from(self.layer_count)
            .map_err(|_| KvCacheError::Overflow("layer_count to u64"))?;
        let per_layer = self.bytes_per_token_per_layer()?;
        layers
            .checked_mul(per_layer)
            .ok_or(KvCacheError::Overflow("bytes_per_token"))
    }

    /// Exact total bytes required to store `tokens` across all layers (K + V).
    pub fn required_bytes(&self, tokens: usize) -> Result<u64> {
        let tokens_u64 =
            u64::try_from(tokens).map_err(|_| KvCacheError::Overflow("tokens to u64"))?;
        let bpt = self.bytes_per_token()?;
        tokens_u64
            .checked_mul(bpt)
            .ok_or(KvCacheError::Overflow("required_bytes"))
    }

    /// Exact bytes required to fill the entire `max_seq_len` context.
    pub fn max_required_bytes(&self) -> Result<u64> {
        self.required_bytes(self.max_seq_len)
    }

    /// Maximum number of tokens that fit within both `budget_bytes` and `self.max_seq_len`.
    pub fn max_tokens_within_budget(&self, budget_bytes: u64) -> Result<usize> {
        self.validate()?;
        let bpt = self.bytes_per_token()?;
        let by_budget = budget_bytes / bpt;
        let capped = usize::try_from(by_budget)
            .unwrap_or(usize::MAX)
            .min(self.max_seq_len);
        Ok(capped)
    }

    /// Validate `config` against this spec and return the effective maximum token
    /// capacity permitted by both `max_seq_len` and `config.max_memory_bytes`.
    pub fn validate_config(&self, config: &KvCacheConfig) -> Result<usize> {
        self.validate()?;
        if config.growth_chunk_tokens == 0 {
            return Err(KvCacheError::InvalidSpec(
                "growth_chunk_tokens must be positive".into(),
            ));
        }
        let max_capacity_tokens = self.max_tokens_within_budget(config.max_memory_bytes)?;
        if max_capacity_tokens == 0 {
            return Err(KvCacheError::BudgetExceeded {
                requested_bytes: self.bytes_per_token()?,
                budget_bytes: config.max_memory_bytes,
                capacity_tokens: 1,
            });
        }
        if config.initial_capacity_tokens > self.max_seq_len {
            return Err(KvCacheError::ContextLimitExceeded {
                requested_tokens: config.initial_capacity_tokens,
                max_seq_len: self.max_seq_len,
            });
        }
        if config.initial_capacity_tokens > max_capacity_tokens {
            return Err(KvCacheError::BudgetExceeded {
                requested_bytes: self.required_bytes(config.initial_capacity_tokens)?,
                budget_bytes: config.max_memory_bytes,
                capacity_tokens: config.initial_capacity_tokens,
            });
        }
        Ok(max_capacity_tokens)
    }

    /// Compute the next bounded token capacity when growing from `current_capacity`
    /// to accommodate at least `required_tokens` without exceeding `max_seq_len`
    /// or `config.max_memory_bytes`.
    pub fn plan_growth_capacity(
        &self,
        current_capacity: usize,
        required_tokens: usize,
        config: &KvCacheConfig,
    ) -> Result<usize> {
        let max_cap = self.validate_config(config)?;
        if required_tokens > self.max_seq_len {
            return Err(KvCacheError::ContextLimitExceeded {
                requested_tokens: required_tokens,
                max_seq_len: self.max_seq_len,
            });
        }
        if required_tokens > max_cap {
            return Err(KvCacheError::BudgetExceeded {
                requested_bytes: self.required_bytes(required_tokens)?,
                budget_bytes: config.max_memory_bytes,
                capacity_tokens: required_tokens,
            });
        }
        if required_tokens <= current_capacity {
            return Ok(current_capacity);
        }
        let doubled = current_capacity.saturating_mul(2);
        let chunked = current_capacity.saturating_add(config.growth_chunk_tokens);
        let next = required_tokens.max(doubled).max(chunked).min(max_cap);
        // Double-check element count for a single layer buffer won't overflow usize.
        let kv_width = self.kv_width()?;
        next.checked_mul(kv_width)
            .ok_or(KvCacheError::Overflow("layer buffer elements"))?;
        let next_bytes = self.required_bytes(next)?;
        if next_bytes > config.max_memory_bytes {
            return Err(KvCacheError::BudgetExceeded {
                requested_bytes: next_bytes,
                budget_bytes: config.max_memory_bytes,
                capacity_tokens: next,
            });
        }
        Ok(next)
    }
}

/// Configurable allocation and budgeting policy for one KV cache instance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvCacheConfig {
    /// Independent sequence identifier (for future concurrent request state).
    pub sequence_id: SequenceId,
    /// Hard memory budget in bytes for K + V across all decoder layers.
    pub max_memory_bytes: u64,
    /// Initial token capacity allocated immediately on creation (`0` defers
    /// allocation until first `reserve_kv_cache` / prefill).
    pub initial_capacity_tokens: usize,
    /// Minimum token increment when growing cache storage dynamically.
    pub growth_chunk_tokens: usize,
}

impl Default for KvCacheConfig {
    fn default() -> Self {
        Self {
            sequence_id: SequenceId::default(),
            max_memory_bytes: DEFAULT_MAX_KV_CACHE_BYTES,
            initial_capacity_tokens: 0,
            growth_chunk_tokens: DEFAULT_GROWTH_CHUNK_TOKENS,
        }
    }
}

impl KvCacheConfig {
    pub fn with_budget(max_memory_bytes: u64) -> Self {
        Self {
            max_memory_bytes,
            ..Self::default()
        }
    }

    pub fn for_sequence(sequence_id: SequenceId, max_memory_bytes: u64) -> Self {
        Self {
            sequence_id,
            max_memory_bytes,
            ..Self::default()
        }
    }

    pub const fn with_initial_capacity(mut self, initial_capacity_tokens: usize) -> Self {
        self.initial_capacity_tokens = initial_capacity_tokens;
        self
    }

    pub const fn with_growth_chunk(mut self, growth_chunk_tokens: usize) -> Self {
        self.growth_chunk_tokens = growth_chunk_tokens;
        self
    }
}

/// Snapshot of KV cache occupancy and memory usage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvCacheMemoryStats {
    /// Number of valid committed tokens currently stored across all layers.
    pub seq_len: usize,
    /// Currently allocated token capacity per layer.
    pub capacity_tokens: usize,
    /// Maximum token capacity allowed by both `spec.max_seq_len` and `budget_bytes`.
    pub max_capacity_tokens: usize,
    /// Bytes actively occupied by valid cached K/V entries (`seq_len * bytes_per_token`).
    pub utilized_bytes: u64,
    /// Bytes currently allocated in backing storage (`capacity_tokens * bytes_per_token`).
    pub allocated_bytes: u64,
    /// Configured hard memory budget in bytes.
    pub budget_bytes: u64,
    /// Maximum bytes that could be allocated if grown to `max_capacity_tokens`.
    pub max_possible_bytes: u64,
}

impl KvCacheMemoryStats {
    pub fn compute(
        spec: KvCacheSpec,
        config: KvCacheConfig,
        seq_len: usize,
        capacity_tokens: usize,
        max_capacity_tokens: usize,
    ) -> Result<Self> {
        Ok(Self {
            seq_len,
            capacity_tokens,
            max_capacity_tokens,
            utilized_bytes: spec.required_bytes(seq_len)?,
            allocated_bytes: spec.required_bytes(capacity_tokens)?,
            budget_bytes: config.max_memory_bytes,
            max_possible_bytes: spec.required_bytes(max_capacity_tokens)?,
        })
    }
}

/// Hardware-neutral per-sequence KV cache state interface implemented by each
/// backend's `Backend::KvCache` associated type.
///
/// Mutable per-sequence cache state is kept strictly separate from immutable
/// model weights so multiple independent sequence caches can safely coexist
/// against a single shared `&DecoderModel<B>`.
pub trait KvCache {
    /// Identifier of the sequence currently associated with this cache.
    fn sequence_id(&self) -> SequenceId;

    /// Validated cache geometry and storage precision.
    fn spec(&self) -> KvCacheSpec;

    /// Allocation and budget configuration for this cache.
    fn config(&self) -> KvCacheConfig;

    /// Number of valid committed tokens stored consistently across all layers.
    fn seq_len(&self) -> usize;

    /// Currently allocated token capacity across all layers.
    fn capacity_tokens(&self) -> usize;

    /// Maximum token capacity permitted by both `spec.max_seq_len` and budget.
    fn max_capacity_tokens(&self) -> usize;

    /// Returns `true` when zero committed tokens are cached.
    fn is_empty(&self) -> bool {
        self.seq_len() == 0
    }

    /// Number of additional tokens that can still be appended before reaching
    /// `max_capacity_tokens`.
    fn remaining_tokens(&self) -> usize {
        self.max_capacity_tokens().saturating_sub(self.seq_len())
    }

    /// Snapshot of utilized and allocated cache memory and bounds.
    fn memory_stats(&self) -> KvCacheMemoryStats;

    /// Reset valid sequence length to zero across all layers while retaining
    /// already-allocated buffers for reuse.
    fn reset(&mut self);

    /// Reset valid sequence length to zero and bind the cache to a new
    /// independent `SequenceId`.
    fn reset_for_sequence(&mut self, sequence_id: SequenceId);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smollm2_135m_sizing_uses_kv_heads_not_query_heads() {
        // SmolLM2-135M: 30 layers, 9 query heads, 3 kv heads, head_dim 64, max_pos 2048/8192
        let spec = KvCacheSpec::f32(30, 3, 64, 2048);
        assert_eq!(spec.kv_width().unwrap(), 192);
        // 2 (K+V) * 3 * 64 * 4 bytes = 1536 bytes/token/layer
        assert_eq!(spec.bytes_per_token_per_layer().unwrap(), 1536);
        // 30 * 1536 = 46,080 bytes/token across all layers
        assert_eq!(spec.bytes_per_token().unwrap(), 46_080);
        // 2048 * 46,080 = 94,371,840 bytes (90 MiB)
        assert_eq!(spec.max_required_bytes().unwrap(), 94_371_840);
        // 5 MiB budget fits floor(5*1024*1024 / 46080) = 113 tokens
        assert_eq!(spec.max_tokens_within_budget(5 << 20).unwrap(), 113);
    }

    #[test]
    fn rejects_invalid_specs_and_overflows() {
        assert!(matches!(
            KvCacheSpec::f32(0, 4, 64, 128).validate(),
            Err(KvCacheError::InvalidSpec(_))
        ));
        assert!(matches!(
            KvCacheSpec::f32(4, 0, 64, 128).validate(),
            Err(KvCacheError::InvalidSpec(_))
        ));
        assert!(matches!(
            KvCacheSpec::f32(4, 4, 0, 128).validate(),
            Err(KvCacheError::InvalidSpec(_))
        ));
        assert!(matches!(
            KvCacheSpec::f32(4, 4, 64, 0).validate(),
            Err(KvCacheError::InvalidSpec(_))
        ));
        assert!(matches!(
            KvCacheSpec {
                layer_count: 2,
                kv_heads: 2,
                head_dim: 4,
                max_seq_len: 16,
                dtype: DType::F16,
            }
            .validate(),
            Err(KvCacheError::InvalidSpec(_))
        ));
        assert!(matches!(
            KvCacheSpec::f32(2, usize::MAX, 4, 16).validate(),
            Err(KvCacheError::Overflow(_))
        ));
        assert!(matches!(
            KvCacheSpec::f32(usize::MAX, 1024, 1024, 16).validate(),
            Err(KvCacheError::Overflow(_))
        ));
    }

    #[test]
    fn bounded_growth_respects_context_and_budget() {
        let spec = KvCacheSpec::f32(2, 2, 4, 100);
        // bytes_per_token = 2 layers * 2 (K+V) * 2 * 4 * 4 = 128 bytes/token
        assert_eq!(spec.bytes_per_token().unwrap(), 128);

        // Budget allows 50 tokens (6400 bytes), smaller than max_seq_len (100).
        let cfg = KvCacheConfig::with_budget(6400)
            .with_initial_capacity(8)
            .with_growth_chunk(16);
        assert_eq!(spec.validate_config(&cfg).unwrap(), 50);

        // Within current capacity -> no growth.
        assert_eq!(spec.plan_growth_capacity(8, 8, &cfg).unwrap(), 8);
        // Need 9 -> grows by chunk (8 + 16 = 24).
        assert_eq!(spec.plan_growth_capacity(8, 9, &cfg).unwrap(), 24);
        // Need 25 -> doubles to 48 (within 50).
        assert_eq!(spec.plan_growth_capacity(24, 25, &cfg).unwrap(), 48);
        // Need 49 -> clamped at budget max 50.
        assert_eq!(spec.plan_growth_capacity(48, 49, &cfg).unwrap(), 50);
        // Need 51 -> budget exceeded.
        assert!(matches!(
            spec.plan_growth_capacity(50, 51, &cfg),
            Err(KvCacheError::BudgetExceeded {
                capacity_tokens: 51,
                ..
            })
        ));
        // Need 101 -> context limit exceeded.
        assert!(matches!(
            spec.plan_growth_capacity(50, 101, &cfg),
            Err(KvCacheError::ContextLimitExceeded {
                requested_tokens: 101,
                max_seq_len: 100
            })
        ));
        // Budget smaller than 1 token -> rejected at config validation.
        let tiny = KvCacheConfig::with_budget(64);
        assert!(matches!(
            spec.validate_config(&tiny),
            Err(KvCacheError::BudgetExceeded {
                capacity_tokens: 1,
                ..
            })
        ));
    }
}
