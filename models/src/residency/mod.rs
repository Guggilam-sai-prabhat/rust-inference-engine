//! Native hardware-neutral Weight Residency Management (`#![forbid(unsafe_code)]`).
//!
//! Separates validated model weight storage ([`engine_format::WeightSource`])
//! from residency policy, budget accounting, scoped active weight ownership,
//! bounded asynchronous prefetching, and backend execution.

mod manager;
mod plan;
mod policy;

pub use manager::{TransientWeightLease, WeightGroupLease, WeightLease, WeightResidencyManager};
pub use plan::{
    ExecutionPlan, ExecutionStage, ExpertRoleOwners, LayerFfnOwners, LayerRoleOwners,
    OwnerRoleCategory, OwnerSpec, VOCAB_TILE_ROW_ALIGN,
};
pub use policy::{
    HybridCachePolicy, LayerStreamingGranularity, ResidencyBudgetRequirements, ResidencyStats,
    VocabStreamingMode, WeightResidencyConfig, WeightResidencyPolicy,
    DEFAULT_RESIDENCY_IO_BUFFER_BYTES, MAX_PREFETCH_DEPTH, MAX_RESIDENCY_IO_BUFFER_BYTES,
    MIN_RESIDENCY_IO_BUFFER_BYTES,
};
