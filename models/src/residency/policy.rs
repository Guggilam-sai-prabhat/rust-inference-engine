//! Weight residency policies, budget configuration, and diagnostic summaries.

use engine_format::{RifOpenTimings, WeightSourceKind};
use std::fmt;

/// Default bounded temporary I/O buffer for coalesced adjacent tensor reads (`256 KiB`).
pub const DEFAULT_RESIDENCY_IO_BUFFER_BYTES: usize = 256 * 1024;
/// Minimum permitted bounded temporary I/O buffer (`4 KiB`).
pub const MIN_RESIDENCY_IO_BUFFER_BYTES: usize = 4 * 1024;
/// Maximum permitted bounded temporary I/O buffer (`4 MiB`).
pub const MAX_RESIDENCY_IO_BUFFER_BYTES: usize = 4 * 1024 * 1024;
/// Maximum allowed asynchronous stage prefetch depth.
pub const MAX_PREFETCH_DEPTH: usize = 4;

/// Strategy governing how model weights are stored, acquired, retained, and
/// released during execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum WeightResidencyPolicy {
    /// Load every unique weight owner into backend storage during model
    /// preparation and keep them resident for the full model lifetime (default).
    #[default]
    Resident,
    /// Experimental: access validated immutable private-snapshot payloads via
    /// read-only virtual memory mapping without copying complete model weights
    /// into heap allocations.
    ///
    /// Isolated from default execution (`Resident`) pending explicit maintainer
    /// approval of the `unsafe` memory-mapping boundary in `weights/src/snapshot.rs`
    /// (see `validation/runtime-5d4/mapped-storage-safety-review.md`).
    Mapped,
    /// Acquire only the weights required for the current execution stage under
    /// an explicit weight-memory budget and release them when no longer needed.
    Streaming,
    /// Keep a deterministic budget-selected subset of weights permanently
    /// resident across tokens and stream remaining weights on demand.
    Hybrid,
}

impl WeightResidencyPolicy {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Resident => "resident",
            Self::Mapped => "mapped",
            Self::Streaming => "streaming",
            Self::Hybrid => "hybrid",
        }
    }

    pub fn parse_str(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "resident" => Some(Self::Resident),
            "mapped" | "mmap" => Some(Self::Mapped),
            "streaming" | "stream" => Some(Self::Streaming),
            "hybrid" => Some(Self::Hybrid),
            _ => None,
        }
    }
}

impl fmt::Display for WeightResidencyPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Cache retention policy used by [`WeightResidencyPolicy::Hybrid`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum HybridCachePolicy {
    /// Deterministically pin a stable subset (all small norms, output/tied head
    /// when budget permits alongside streaming headroom, and complete leading
    /// transformer layers) so autoregressive decoding avoids sequential-scan LRU
    /// thrashing.
    #[default]
    StablePinned,
    /// Conventional bounded LRU eviction over non-pinned streamed weight owners
    /// (retained primarily for empirical comparison against [`Self::StablePinned`]).
    Lru,
    /// Deterministic MoE-oriented policy pinning high-reuse shared weights
    /// (norms, routers, output head, and shared attention layers) while
    /// dedicating remaining budget to an evictable LRU cache for dynamically
    /// routed experts (non-pinned shared layers release immediately so they do
    /// not thrash cached experts).
    ExpertAware,
}

impl HybridCachePolicy {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::StablePinned => "pinned",
            Self::Lru => "lru",
            Self::ExpertAware => "expert-aware",
        }
    }

    pub fn parse_str(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "pinned" | "stable" | "stable-pinned" => Some(Self::StablePinned),
            "lru" => Some(Self::Lru),
            "expert-aware" | "expert" | "moe" => Some(Self::ExpertAware),
            _ => None,
        }
    }
}

impl fmt::Display for HybridCachePolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Controls how non-resident vocabulary output projections (`output.weight`)
/// are acquired under tight budgets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum VocabStreamingMode {
    /// Acquire the full `output.weight` tensor when it fits in the configured
    /// budget; automatically fall back to 64-row-aligned contiguous output tiles
    /// when the full tensor exceeds the configured budget.
    #[default]
    Auto,
    /// Require the full `output.weight` tensor to fit in budget (never tile).
    FullTensorOnly,
    /// Always stream non-resident `output.weight` in 64-row-aligned output tiles.
    ForceTiled,
}

/// Granularity at which transformer layer weights are acquired in streaming/hybrid modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LayerStreamingGranularity {
    /// All weights of one transformer layer are acquired simultaneously (enabling
    /// grouped `Q/K/V` and `Gate/Up` projections and sequential physical-order reads).
    FullLayer,
    /// Weights are acquired one operator or projection group at a time when the
    /// configured budget is smaller than a complete transformer layer.
    OperatorGroup,
}

impl LayerStreamingGranularity {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FullLayer => "full-layer",
            Self::OperatorGroup => "operator-group",
        }
    }
}

impl fmt::Display for LayerStreamingGranularity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Complete configuration for the native Weight Residency Manager.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeightResidencyConfig {
    /// Selected residency strategy (`Resident` by default).
    pub policy: WeightResidencyPolicy,
    /// Explicit byte budget governing explicitly managed weight allocations and
    /// in-flight reservations. `None` inherits the backend's `max_weight_bytes`.
    pub weight_memory_budget: Option<u64>,
    /// Bounded asynchronous stage prefetch depth (`0` = synchronous I/O).
    pub prefetch_depth: usize,
    /// Bounded temporary I/O buffer size in bytes for coalesced reads and copy transfers.
    pub io_buffer_bytes: usize,
    /// Read only the requested embedding rows via validated tensor-range I/O
    /// when `token_embedding.weight` is not already resident/mapped.
    pub enable_range_embedding_lookup: bool,
    /// Policy for full-tensor vs row-tiled vocabulary output projection.
    pub vocab_streaming_mode: VocabStreamingMode,
    /// Optional explicit vocabulary row tile size (rounded/validated as a multiple
    /// of 64 rows to preserve exact SIMD kernel alignment).
    pub vocab_tile_rows: Option<usize>,
    /// Retention policy for [`WeightResidencyPolicy::Hybrid`].
    pub hybrid_cache_policy: HybridCachePolicy,
}

impl Default for WeightResidencyConfig {
    fn default() -> Self {
        Self::resident()
    }
}

impl WeightResidencyConfig {
    /// Fully resident default configuration (preserves Runtime 1–5D.2 behavior).
    pub const fn resident() -> Self {
        Self {
            policy: WeightResidencyPolicy::Resident,
            weight_memory_budget: None,
            prefetch_depth: 0,
            io_buffer_bytes: DEFAULT_RESIDENCY_IO_BUFFER_BYTES,
            enable_range_embedding_lookup: false,
            vocab_streaming_mode: VocabStreamingMode::FullTensorOnly,
            vocab_tile_rows: None,
            hybrid_cache_policy: HybridCachePolicy::StablePinned,
        }
    }

    /// Validated read-only private-snapshot memory-mapped configuration.
    pub const fn mapped() -> Self {
        Self {
            policy: WeightResidencyPolicy::Mapped,
            weight_memory_budget: None,
            prefetch_depth: 0,
            io_buffer_bytes: DEFAULT_RESIDENCY_IO_BUFFER_BYTES,
            enable_range_embedding_lookup: false,
            vocab_streaming_mode: VocabStreamingMode::FullTensorOnly,
            vocab_tile_rows: None,
            hybrid_cache_policy: HybridCachePolicy::StablePinned,
        }
    }

    /// Explicit layer-wise streaming configuration under `budget_bytes` (defaults
    /// to depth-1 asynchronous prefetch when the budget fits two layers, falling
    /// back safely to synchronous I/O otherwise).
    pub const fn streaming(budget_bytes: u64) -> Self {
        Self {
            policy: WeightResidencyPolicy::Streaming,
            weight_memory_budget: Some(budget_bytes),
            prefetch_depth: 1,
            io_buffer_bytes: DEFAULT_RESIDENCY_IO_BUFFER_BYTES,
            enable_range_embedding_lookup: true,
            vocab_streaming_mode: VocabStreamingMode::Auto,
            vocab_tile_rows: None,
            hybrid_cache_policy: HybridCachePolicy::StablePinned,
        }
    }

    /// Deterministic budget-aware hybrid residency configuration (pins a stable
    /// subset of weights and streams remaining weights under `budget_bytes`).
    pub const fn hybrid(budget_bytes: u64) -> Self {
        Self {
            policy: WeightResidencyPolicy::Hybrid,
            weight_memory_budget: Some(budget_bytes),
            prefetch_depth: 1,
            io_buffer_bytes: DEFAULT_RESIDENCY_IO_BUFFER_BYTES,
            enable_range_embedding_lookup: true,
            vocab_streaming_mode: VocabStreamingMode::Auto,
            vocab_tile_rows: None,
            hybrid_cache_policy: HybridCachePolicy::StablePinned,
        }
    }

    pub const fn with_budget(mut self, budget_bytes: u64) -> Self {
        self.weight_memory_budget = Some(budget_bytes);
        self
    }

    pub const fn with_prefetch_depth(mut self, depth: usize) -> Self {
        self.prefetch_depth = depth;
        self
    }

    pub const fn with_io_buffer_bytes(mut self, bytes: usize) -> Self {
        self.io_buffer_bytes = bytes;
        self
    }

    pub const fn with_range_embedding_lookup(mut self, enabled: bool) -> Self {
        self.enable_range_embedding_lookup = enabled;
        self
    }

    pub const fn with_vocab_streaming_mode(mut self, mode: VocabStreamingMode) -> Self {
        self.vocab_streaming_mode = mode;
        self
    }

    pub const fn with_vocab_tile_rows(mut self, rows: usize) -> Self {
        self.vocab_tile_rows = Some(rows);
        self
    }

    pub const fn with_hybrid_cache_policy(mut self, policy: HybridCachePolicy) -> Self {
        self.hybrid_cache_policy = policy;
        self
    }

    /// Force full-tensor acquisition for both embedding lookup and vocabulary
    /// output projection (disabling range embedding lookup and tiled vocab).
    pub const fn with_full_tensor_embedding_and_vocab(mut self) -> Self {
        self.enable_range_embedding_lookup = false;
        self.vocab_streaming_mode = VocabStreamingMode::FullTensorOnly;
        self
    }

    pub fn clamped_io_buffer_bytes(&self) -> usize {
        self.io_buffer_bytes
            .clamp(MIN_RESIDENCY_IO_BUFFER_BYTES, MAX_RESIDENCY_IO_BUFFER_BYTES)
    }

    pub fn clamped_prefetch_depth(&self) -> usize {
        self.prefetch_depth.min(MAX_PREFETCH_DEPTH)
    }
}

/// Checked minimum feasible weight-memory budget calculations derived purely
/// from validated RIF tensor descriptors and the execution plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResidencyBudgetRequirements {
    pub total_unique_weight_bytes: u64,
    pub total_logical_weight_bytes: u64,
    pub shared_model_weight_bytes: u64,
    pub router_weight_bytes: u64,
    pub total_expert_weight_bytes: u64,
    pub largest_tensor_bytes: u64,
    pub largest_tensor_name: String,
    pub embedding_bytes: u64,
    pub output_weight_bytes: u64,
    pub output_norm_bytes: u64,
    pub all_norm_bytes: u64,
    /// Largest complete layer (dense) or largest shared+router stage (MoE).
    pub largest_layer_bytes: u64,
    pub largest_single_expert_bytes: u64,
    pub largest_topk_experts_bytes: u64,
    pub largest_operator_group_bytes: u64,
    pub largest_single_operator_bytes: u64,
    pub min_vocab_tile_bytes: u64,
    pub io_buffer_bytes: u64,
    /// Minimum bytes required for fully resident loading.
    pub min_feasible_resident_bytes: u64,
    /// Minimum bytes required for layer-wise streaming with full-tensor embedding & output.
    pub min_feasible_layer_full_tensor_bytes: u64,
    /// Minimum bytes required for layer-wise streaming with range embedding & tiled vocab.
    pub min_feasible_layer_streaming_bytes: u64,
    /// Minimum bytes required for operator-group streaming with range embedding & tiled vocab.
    pub min_feasible_operator_streaming_bytes: u64,
    /// Minimum bytes required for layer-wise streaming with depth-1 prefetch overlap.
    pub min_feasible_prefetch_depth1_bytes: u64,
    /// Effective minimum feasible budget for the active residency configuration.
    pub selected_min_feasible_bytes: u64,
}

/// Runtime accounting and diagnostic snapshot reported by the Weight Residency Manager.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResidencyStats {
    pub requested_policy: WeightResidencyPolicy,
    pub selected_policy: WeightResidencyPolicy,
    pub hybrid_cache_policy: HybridCachePolicy,
    pub source_kind: WeightSourceKind,
    pub layer_granularity: LayerStreamingGranularity,
    pub range_embedding_enabled: bool,
    pub tiled_vocab_active: bool,
    pub vocab_tile_rows: usize,
    pub requested_prefetch_depth: usize,
    pub effective_prefetch_depth: usize,

    pub total_model_weight_bytes: u64,
    pub total_logical_weight_bytes: u64,
    pub shared_model_weight_bytes: u64,
    pub router_weight_bytes: u64,
    pub total_expert_weight_bytes: u64,
    pub minimum_feasible_budget_bytes: u64,
    pub configured_budget_bytes: u64,

    pub permanently_resident_bytes: u64,
    pub pinned_owner_count: usize,
    pub pinned_layer_count: usize,
    pub active_leased_bytes: u64,
    pub prefetched_bytes: u64,
    pub evictable_cached_bytes: u64,
    pub in_flight_reserved_bytes: u64,
    pub temporary_io_buffer_bytes: u64,
    pub backend_owned_weight_bytes: u64,
    pub mapped_virtual_bytes: u64,

    pub currently_resident_expert_bytes: u64,
    pub actively_leased_expert_bytes: u64,
    pub prefetched_expert_bytes: u64,
    pub evictable_expert_cache_bytes: u64,
    pub peak_resident_expert_bytes: u64,

    pub peak_explicitly_resident_bytes: u64,
    pub peak_active_lease_bytes: u64,
    pub peak_in_flight_bytes: u64,
    pub peak_io_buffer_bytes: u64,

    pub acquisitions: u64,
    pub cache_hits: u64,
    pub cache_hit_bytes: u64,
    pub cache_misses: u64,
    pub cache_miss_bytes: u64,
    pub evictions: u64,
    pub evicted_bytes: u64,
    pub requested_weight_bytes: u64,
    pub user_space_bytes_read: u64,
    pub io_read_ops: u64,
    pub coalesced_read_runs: u64,

    pub expert_acquisitions: u64,
    pub expert_cache_hits: u64,
    pub expert_cache_hit_bytes: u64,
    pub expert_cache_misses: u64,
    pub expert_cache_miss_bytes: u64,
    pub expert_evictions: u64,
    pub expert_evicted_bytes: u64,
    pub expert_storage_bytes_read: u64,
    pub expert_acquisition_ns: u64,
    pub expert_prefetch_wait_ns: u64,

    pub prefetch_requests_scheduled: u64,
    pub prefetch_requests_completed: u64,
    pub prefetch_hits: u64,
    pub prefetch_misses: u64,
    pub prefetch_cancelled: u64,
    pub prefetch_wasted_bytes: u64,
    pub prefetch_max_queue_depth: usize,

    pub foreground_load_ns: u64,
    pub prefetch_wait_ns: u64,
    pub background_io_ns: u64,
    pub overlapped_io_ns: u64,

    pub open_timings: RifOpenTimings,
    pub model_prepare_ns: u64,
}

impl ResidencyStats {
    /// Percentage of cache/acquisition lookups served without disk I/O.
    pub fn cache_hit_rate_pct(&self) -> f64 {
        let total = self.cache_hits.saturating_add(self.cache_misses);
        if total == 0 {
            0.0
        } else {
            (self.cache_hits as f64) * 100.0 / (total as f64)
        }
    }

    /// Byte-weighted percentage of all acquired weight bytes served from cache.
    pub fn byte_weighted_cache_hit_rate_pct(&self) -> f64 {
        let total = self.cache_hit_bytes.saturating_add(self.cache_miss_bytes);
        if total == 0 {
            0.0
        } else {
            (self.cache_hit_bytes as f64) * 100.0 / (total as f64)
        }
    }

    /// Percentage of expert weight acquisitions satisfied from resident cache.
    pub fn expert_cache_hit_rate_pct(&self) -> f64 {
        let total = self
            .expert_cache_hits
            .saturating_add(self.expert_cache_misses);
        if total == 0 {
            0.0
        } else {
            (self.expert_cache_hits as f64) * 100.0 / (total as f64)
        }
    }

    /// Byte-weighted percentage of expert weight bytes satisfied from resident cache.
    pub fn expert_byte_hit_rate_pct(&self) -> f64 {
        let total = self
            .expert_cache_hit_bytes
            .saturating_add(self.expert_cache_miss_bytes);
        if total == 0 {
            0.0
        } else {
            (self.expert_cache_hit_bytes as f64) * 100.0 / (total as f64)
        }
    }

    /// Percentage of prefetchable misses satisfied by asynchronous prefetch.
    pub fn prefetch_hit_rate_pct(&self) -> f64 {
        let total = self.prefetch_hits.saturating_add(self.prefetch_misses);
        if total == 0 {
            0.0
        } else {
            (self.prefetch_hits as f64) * 100.0 / (total as f64)
        }
    }
}
