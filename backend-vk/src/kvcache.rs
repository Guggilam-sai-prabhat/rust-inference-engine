//! Native device-resident FP32 GPU KV cache, bounded device-local growth migration,
//! and transactional per-step commit / rollback state machine (`0` unsafe blocks).
//!
//! # Private Storage Layout
//! Each decoder layer owns two independent device-local FP32 buffers in head-major layout:
//!   `K[kv_head, capacity_tokens, head_dim]`
//!   `V[kv_head, capacity_tokens, head_dim]`
//!
//! - Sized strictly from `spec.kv_heads` (never expanded to `query_heads`).
//! - Zero mandatory host mirror; zero full-cache CPU readbacks during ordinary inference.
//! - Growth migrates committed head regions device-to-device via `vkCmdCopyBuffer`
//!   (100% bit-exact, zero host staging copy) and publishes atomically across all layers
//!   only after migration succeeds.

use crate::allocator::VkMemoryManager;
use crate::buffer::{VkBuffer, VkBufferUsage};
use crate::device::{VkDeviceCore, VkDeviceId};
use crate::error::{VkBackendError, VkResult};
use crate::memory::{VkBufferRole, VkMemoryLocation};
use crate::scope::VkExecutionScopeManager;
use crate::sync::{VkBarrierKind, VkSubmissionState};
use crate::tensor::{VkTensorReadiness, VkTensorSyncState};
use engine_backend::{
    BackendError, KvCache, KvCacheConfig, KvCacheError, KvCacheMemoryStats, KvCacheSpec,
    Result as BackendResult, SequenceId,
};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::sync::Arc;
use std::time::Instant;

/// Maximum attention `head_dim` supported by the Runtime 6C portable Vulkan 1.2 shaders.
pub const MAX_ATTN_HEAD_DIM: usize = 256;
/// Tile size `BQ` (query rows per workgroup) for tiled causal prefill attention.
pub const ATTN_PREFILL_TILE_BQ: usize = 4;
/// Tile size `BC` (KV positions per shared-memory tile) for decode & prefill online softmax.
pub const ATTN_TILE_BC: usize = 8;

/// GPU numerical validation status bit: non-finite (`NaN`/`Inf`) score or output detected.
pub const ATTN_STATUS_FLAG_NON_FINITE: u32 = 1 << 0;
/// GPU numerical validation status bit: invalid softmax denominator (`sum <= 0` or non-finite).
pub const ATTN_STATUS_FLAG_INVALID_DENOM: u32 = 1 << 1;
/// GPU numerical validation status bit: shader defensive geometry/bounds check tripped.
pub const ATTN_STATUS_FLAG_BOUNDS: u32 = 1 << 2;

/// Explicit per-step transaction state machine for [`VkKvCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VkKvTransactionState {
    /// Clean idle state; no uncommitted writes in progress.
    Ready,
    /// Layers are recording appends into `[committed_seq_len, target_seq_len)`.
    Recording { target_seq_len: usize },
    /// GPU work touching uncommitted tail was submitted and awaits completion verification.
    Submitted { target_seq_len: usize },
    /// Cache was quarantined/invalidated (e.g. uncompleted timeout on uncommitted tail or
    /// Vulkan device loss) and MUST reject further decoding until safely reset or recreated.
    Invalidated,
}

/// Detailed GPU KV cache memory, growth migration, and status accounting snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct VkKvCacheMemoryDetails {
    pub sequence_id: u64,
    pub committed_tokens: usize,
    pub allocated_capacity_tokens: usize,
    pub max_capacity_tokens: usize,
    pub logical_committed_bytes: u64,
    pub logical_capacity_bytes: u64,
    pub actual_vulkan_buffer_bytes: u64,
    pub backing_allocation_bytes: u64,
    pub growth_count: u64,
    pub growth_migration_bytes: u64,
    pub peak_growth_transient_bytes: u64,
    pub growth_migration_time_ns: u64,
    pub pending_transaction_bytes: u64,
    pub deferred_release_bytes: u64,
    pub status_readback_count: u64,
    pub status_readback_bytes: u64,
}

/// Checked geometry helper for one layer's head-major K or V buffer (`[kv_heads, cap, head_dim]`).
pub fn checked_kv_layer_buffer_bytes(
    kv_heads: usize,
    capacity_tokens: usize,
    head_dim: usize,
) -> std::result::Result<(u32, u64), KvCacheError> {
    let elems_usize = kv_heads
        .checked_mul(capacity_tokens)
        .and_then(|v| v.checked_mul(head_dim))
        .ok_or(KvCacheError::Overflow("kv layer elements"))?;
    let elems_u32 = u32::try_from(elems_usize)
        .map_err(|_| KvCacheError::Overflow("kv layer elements exceed 32-bit GPU index space"))?;
    let bytes = u64::from(elems_u32)
        .checked_mul(4)
        .ok_or(KvCacheError::Overflow("kv layer byte length"))?;
    Ok((elems_u32, bytes))
}

/// Checked byte offset of `(kv_head, token_pos)` inside a head-major `[kv_heads, cap, head_dim]`
/// FP32 layer buffer.
pub fn checked_kv_head_byte_offset(
    kv_head: usize,
    capacity_tokens: usize,
    token_pos: usize,
    head_dim: usize,
) -> std::result::Result<u64, KvCacheError> {
    let head_base = kv_head
        .checked_mul(capacity_tokens)
        .and_then(|v| v.checked_add(token_pos))
        .and_then(|v| v.checked_mul(head_dim))
        .ok_or(KvCacheError::Overflow("kv head byte offset"))?;
    (head_base as u64)
        .checked_mul(4)
        .ok_or(KvCacheError::Overflow("kv head byte offset * 4"))
}

pub(crate) struct VkKvLayer {
    pub(crate) keys: Option<VkBuffer>,
    pub(crate) values: Option<VkBuffer>,
    pub(crate) written_len: usize,
}

/// Device-resident FP32 GPU KV cache owned by [`crate::VkBackend`].
///
/// Private to `engine-backend-vk`; implements the hardware-neutral [`KvCache`] trait
/// without leaking Vulkan buffers or head-major layout details into `engine-models`.
pub struct VkKvCache {
    device_id: VkDeviceId,
    core: Arc<VkDeviceCore>,
    memory: Arc<VkMemoryManager>,
    spec: KvCacheSpec,
    config: KvCacheConfig,
    max_capacity_tokens: usize,
    capacity_tokens: usize,
    committed_seq_len: usize,
    layers: Vec<VkKvLayer>,
    /// Bounded 16-byte host-visible atomic status buffer (`status[0]` = bitmask of GPU numerical flags).
    status_buf: VkBuffer,
    tx_state: VkKvTransactionState,
    pending_tx_syncs: Vec<Arc<VkTensorSyncState>>,
    quarantine_reason: Option<String>,
    last_status_flags: u32,
    growth_count: u64,
    growth_migration_bytes: u64,
    peak_growth_transient_bytes: u64,
    growth_migration_time_ns: u64,
    status_readback_count: u64,
    status_readback_bytes: u64,
    // Controlled fault-injection toggles for deterministic transaction tests (never set in production).
    inject_commit_timeout_once: bool,
    inject_rollback_timeout_once: bool,
    inject_migration_failure_once: bool,
}

impl VkKvCache {
    pub(crate) fn new(
        core: Arc<VkDeviceCore>,
        memory: Arc<VkMemoryManager>,
        spec: KvCacheSpec,
        config: KvCacheConfig,
        backend_max_kv_bytes: u64,
        backend_max_context_len: usize,
    ) -> BackendResult<Self> {
        core.ensure_usable("create_kv_cache")
            .map_err(BackendError::from)?;
        spec.validate()?;

        if spec.head_dim > MAX_ATTN_HEAD_DIM {
            return Err(BackendError::InvalidArgument {
                op: "create_kv_cache",
                message: format!(
                    "head_dim ({}) exceeds Vulkan attention maximum supported head_dim ({MAX_ATTN_HEAD_DIM})",
                    spec.head_dim
                ),
            });
        }
        if spec.max_seq_len > backend_max_context_len {
            return Err(KvCacheError::ContextLimitExceeded {
                requested_tokens: spec.max_seq_len,
                max_seq_len: backend_max_context_len,
            }
            .into());
        }

        let effective_budget = config
            .max_memory_bytes
            .min(backend_max_kv_bytes)
            .min(memory.config().max_device_local_bytes);
        let effective_config = KvCacheConfig {
            max_memory_bytes: effective_budget,
            ..config
        };
        let max_capacity_tokens = spec.validate_config(&effective_config)?;

        let limits = &core.info.capabilities.limits;
        let max_storage_range = u64::from(limits.max_storage_buffer_range);
        let initial_cap = effective_config.initial_capacity_tokens;

        // Allocate small 16-byte host-visible atomic status buffer (`status[0] == 0`).
        let status_buf = VkBuffer::create_with_role(
            Arc::clone(&core),
            Arc::clone(&memory),
            16,
            VkBufferUsage::compute_storage(),
            VkMemoryLocation::HostVisibleCompute,
            VkBufferRole::Scratch,
        )
        .map_err(BackendError::from)?;
        status_buf
            .write_host_bytes(0, &[0u8; 16])
            .map_err(BackendError::from)?;

        let mut layers = Vec::with_capacity(spec.layer_count);
        if initial_cap == 0 {
            for _ in 0..spec.layer_count {
                layers.push(VkKvLayer {
                    keys: None,
                    values: None,
                    written_len: 0,
                });
            }
        } else {
            let (_, layer_bytes) =
                checked_kv_layer_buffer_bytes(spec.kv_heads, initial_cap, spec.head_dim)?;
            if layer_bytes > max_storage_range {
                return Err(BackendError::ResourceLimit(format!(
                    "create_kv_cache: per-layer KV buffer ({layer_bytes} bytes for capacity {initial_cap}) \
                     exceeds device maxStorageBufferRange ({max_storage_range} bytes)"
                )));
            }
            for _ in 0..spec.layer_count {
                let k_buf = VkBuffer::create_with_role(
                    Arc::clone(&core),
                    Arc::clone(&memory),
                    layer_bytes,
                    VkBufferUsage::compute_storage(),
                    VkMemoryLocation::DeviceLocal,
                    VkBufferRole::KvCache,
                )
                .map_err(BackendError::from)?;
                let v_buf = VkBuffer::create_with_role(
                    Arc::clone(&core),
                    Arc::clone(&memory),
                    layer_bytes,
                    VkBufferUsage::compute_storage(),
                    VkMemoryLocation::DeviceLocal,
                    VkBufferRole::KvCache,
                )
                .map_err(BackendError::from)?;
                layers.push(VkKvLayer {
                    keys: Some(k_buf),
                    values: Some(v_buf),
                    written_len: 0,
                });
            }
        }

        let device_id = core.device_id;
        Ok(Self {
            device_id,
            core,
            memory,
            spec,
            config: effective_config,
            max_capacity_tokens,
            capacity_tokens: initial_cap,
            committed_seq_len: 0,
            layers,
            status_buf,
            tx_state: VkKvTransactionState::Ready,
            pending_tx_syncs: Vec::new(),
            quarantine_reason: None,
            last_status_flags: 0,
            growth_count: 0,
            growth_migration_bytes: 0,
            peak_growth_transient_bytes: 0,
            growth_migration_time_ns: 0,
            status_readback_count: 0,
            status_readback_bytes: 0,
            inject_commit_timeout_once: false,
            inject_rollback_timeout_once: false,
            inject_migration_failure_once: false,
        })
    }

    #[inline]
    pub fn device_id(&self) -> VkDeviceId {
        self.device_id
    }

    #[inline]
    pub fn transaction_state(&self) -> VkKvTransactionState {
        self.tx_state
    }

    #[inline]
    pub fn is_invalidated(&self) -> bool {
        self.tx_state == VkKvTransactionState::Invalidated || self.core.is_device_lost()
    }

    #[inline]
    pub fn quarantine_reason(&self) -> Option<&str> {
        self.quarantine_reason.as_deref()
    }

    #[inline]
    pub fn last_status_flags(&self) -> u32 {
        self.last_status_flags
    }

    /// Inspect current per-layer logical written lengths (diagnostic helper for tests).
    pub fn layer_written_lens(&self) -> Vec<usize> {
        self.layers.iter().map(|l| l.written_len).collect()
    }

    /// Detailed GPU KV cache memory, growth migration, and status telemetry.
    pub fn memory_details(&self) -> VkKvCacheMemoryDetails {
        let logical_committed = self
            .spec
            .required_bytes(self.committed_seq_len)
            .expect("validated committed_seq_len cannot overflow");
        let logical_capacity = self
            .spec
            .required_bytes(self.capacity_tokens)
            .expect("validated capacity_tokens cannot overflow");
        let mut actual_buf_bytes = 0u64;
        let mut backing_alloc_bytes = 0u64;
        for layer in &self.layers {
            if let Some(k) = &layer.keys {
                actual_buf_bytes = actual_buf_bytes.saturating_add(k.len_bytes());
                backing_alloc_bytes =
                    backing_alloc_bytes.saturating_add(k.aligned_allocation_bytes());
            }
            if let Some(v) = &layer.values {
                actual_buf_bytes = actual_buf_bytes.saturating_add(v.len_bytes());
                backing_alloc_bytes =
                    backing_alloc_bytes.saturating_add(v.aligned_allocation_bytes());
            }
        }
        let pending_tokens = match self.tx_state {
            VkKvTransactionState::Recording { target_seq_len }
            | VkKvTransactionState::Submitted { target_seq_len } => {
                target_seq_len.saturating_sub(self.committed_seq_len)
            }
            VkKvTransactionState::Ready | VkKvTransactionState::Invalidated => 0,
        };
        let pending_tx_bytes = self.spec.required_bytes(pending_tokens).unwrap_or(0);
        let deferred = self.memory.stats().deferred_release_bytes;

        VkKvCacheMemoryDetails {
            sequence_id: self.config.sequence_id.raw(),
            committed_tokens: self.committed_seq_len,
            allocated_capacity_tokens: self.capacity_tokens,
            max_capacity_tokens: self.max_capacity_tokens,
            logical_committed_bytes: logical_committed,
            logical_capacity_bytes: logical_capacity,
            actual_vulkan_buffer_bytes: actual_buf_bytes,
            backing_allocation_bytes: backing_alloc_bytes,
            growth_count: self.growth_count,
            growth_migration_bytes: self.growth_migration_bytes,
            peak_growth_transient_bytes: self.peak_growth_transient_bytes,
            growth_migration_time_ns: self.growth_migration_time_ns,
            pending_transaction_bytes: pending_tx_bytes,
            deferred_release_bytes: deferred,
            status_readback_count: self.status_readback_count,
            status_readback_bytes: self.status_readback_bytes,
        }
    }

    /// Controlled test helper: inject a single completion timeout on the next `commit_kv_cache`
    /// without stalling or crashing physical GPU drivers.
    #[doc(hidden)]
    pub fn inject_commit_timeout_once_for_test(&mut self) {
        self.inject_commit_timeout_once = true;
    }

    /// Controlled test helper: inject a single timeout while waiting for submitted work during
    /// the next `rollback_kv_cache` (tests quarantine/fail-closed tail protection).
    #[doc(hidden)]
    pub fn inject_rollback_timeout_once_for_test(&mut self) {
        self.inject_rollback_timeout_once = true;
    }

    /// Controlled test helper: inject a single migration failure during the next cache growth
    /// (tests atomic preservation of old cache & committed prefix).
    #[doc(hidden)]
    pub fn inject_migration_failure_once_for_test(&mut self) {
        self.inject_migration_failure_once = true;
    }

    pub(crate) fn quarantine(&mut self, reason: impl Into<String>) {
        self.tx_state = VkKvTransactionState::Invalidated;
        if self.quarantine_reason.is_none() {
            self.quarantine_reason = Some(reason.into());
        }
    }

    pub(crate) fn validate_usable(
        &self,
        op: &'static str,
        expected_device: VkDeviceId,
    ) -> BackendResult<()> {
        if self.device_id != expected_device {
            return Err(VkBackendError::CrossDeviceResource {
                op,
                expected_device: expected_device.raw(),
                actual_device: self.device_id.raw(),
            }
            .into());
        }
        self.core.ensure_usable(op).map_err(BackendError::from)?;
        if self.tx_state == VkKvTransactionState::Invalidated {
            let reason = self
                .quarantine_reason
                .as_deref()
                .unwrap_or("cache invalidated after uncompleted GPU transaction or device loss");
            return Err(BackendError::Execution {
                op,
                message: format!("KV cache is quarantined/invalidated: {reason}"),
            });
        }
        Ok(())
    }

    pub(crate) fn status_buffer(&self) -> &VkBuffer {
        &self.status_buf
    }

    pub(crate) fn layer_buffers(&self, layer: usize) -> Option<(&VkBuffer, &VkBuffer)> {
        let l = self.layers.get(layer)?;
        Some((l.keys.as_ref()?, l.values.as_ref()?))
    }

    pub(crate) fn layer_written_len(&self, layer: usize) -> Option<usize> {
        self.layers.get(layer).map(|l| l.written_len)
    }

    pub(crate) fn ensure_transaction_target(&mut self, end_pos: usize) -> BackendResult<bool> {
        match self.tx_state {
            VkKvTransactionState::Ready => {
                self.tx_state = VkKvTransactionState::Recording {
                    target_seq_len: end_pos,
                };
                Ok(true) // First layer of a brand-new step transaction (caller should zero status_buf).
            }
            VkKvTransactionState::Recording { target_seq_len }
            | VkKvTransactionState::Submitted { target_seq_len } => {
                if end_pos != target_seq_len {
                    return Err(KvCacheError::InvalidPosition {
                        expected_pos: target_seq_len,
                        actual_pos: end_pos,
                    }
                    .into());
                }
                Ok(false)
            }
            VkKvTransactionState::Invalidated => Err(BackendError::Execution {
                op: "cached_causal_gqa",
                message: format!(
                    "KV cache is quarantined/invalidated: {}",
                    self.quarantine_reason.as_deref().unwrap_or("unknown")
                ),
            }),
        }
    }

    pub(crate) fn record_layer_write(
        &mut self,
        layer: usize,
        end_pos: usize,
        sync_state: Arc<VkTensorSyncState>,
    ) {
        self.layers[layer].written_len = end_pos;
        self.pending_tx_syncs.push(sync_state);
    }

    /// Grow device-local KV cache storage atomically via device-to-device `vkCmdCopyBuffer`
    /// copies (zero host readback, bit-exact head-major migration, rollback-safe on OOM/error).
    pub(crate) fn reserve_device_local(
        &mut self,
        target_tokens: usize,
        scope_mgr: &VkExecutionScopeManager,
        ctx: &crate::diagnostics::VkDeviceContext,
    ) -> BackendResult<()> {
        self.validate_usable("reserve_kv_cache", ctx.device_id())?;
        if !matches!(self.tx_state, VkKvTransactionState::Ready) {
            return Err(BackendError::Execution {
                op: "reserve_kv_cache",
                message: format!(
                    "cannot grow or reserve KV cache while a mutable transaction is active ({:?}); commit or roll back first",
                    self.tx_state
                ),
            });
        }
        if target_tokens <= self.capacity_tokens {
            return Ok(());
        }

        let t0 = Instant::now();
        let new_cap =
            self.spec
                .plan_growth_capacity(self.capacity_tokens, target_tokens, &self.config)?;

        let (_, new_layer_bytes) =
            checked_kv_layer_buffer_bytes(self.spec.kv_heads, new_cap, self.spec.head_dim)?;
        let max_storage_range =
            u64::from(self.core.info.capabilities.limits.max_storage_buffer_range);
        if new_layer_bytes > max_storage_range {
            return Err(BackendError::ResourceLimit(format!(
                "reserve_kv_cache: grown layer buffer ({new_layer_bytes} bytes for capacity {new_cap}) \
                 exceeds device maxStorageBufferRange ({max_storage_range} bytes)"
            )));
        }

        // Allocate ALL replacement buffers across every layer BEFORE mutating or dropping
        // any existing buffer (strictly budgeted via VkMemoryManager; rollback on any error
        // simply drops `new_pairs` leaving the existing cache untouched).
        let mut new_pairs: Vec<(VkBuffer, VkBuffer)> = Vec::with_capacity(self.spec.layer_count);
        let mut new_backing_total = 0u64;
        for _ in 0..self.spec.layer_count {
            let k_new = match ctx
                .create_device_local_buffer_with_role(new_layer_bytes, VkBufferRole::KvCache)
            {
                Ok(b) => b,
                Err(err) => {
                    drop(new_pairs);
                    return Err(err.into());
                }
            };
            let v_new = match ctx
                .create_device_local_buffer_with_role(new_layer_bytes, VkBufferRole::KvCache)
            {
                Ok(b) => b,
                Err(err) => {
                    drop(k_new);
                    drop(new_pairs);
                    return Err(err.into());
                }
            };
            new_backing_total = new_backing_total
                .saturating_add(k_new.aligned_allocation_bytes())
                .saturating_add(v_new.aligned_allocation_bytes());
            new_pairs.push((k_new, v_new));
        }

        let old_backing_total: u64 = self
            .layers
            .iter()
            .map(|l| {
                l.keys
                    .as_ref()
                    .map_or(0, VkBuffer::aligned_allocation_bytes)
                    + l.values
                        .as_ref()
                        .map_or(0, VkBuffer::aligned_allocation_bytes)
            })
            .sum();
        let transient_overlap_bytes = old_backing_total.saturating_add(new_backing_total);

        if self.inject_migration_failure_once {
            self.inject_migration_failure_once = false;
            drop(new_pairs);
            return Err(BackendError::Execution {
                op: "reserve_kv_cache",
                message: "injected KV cache migration failure (old cache preserved intact)".into(),
            });
        }

        let mut copied_bytes = 0u64;
        if self.committed_seq_len > 0 {
            // Ensure any prior GPU work referencing the old cache buffers is submitted and ordered.
            let _ = scope_mgr.flush().map_err(BackendError::from)?;
            let wait_tl = scope_mgr.last_pending_timeline();

            let head_copy_bytes = (self.committed_seq_len as u64)
                .checked_mul(self.spec.head_dim as u64)
                .and_then(|v| v.checked_mul(4))
                .ok_or(KvCacheError::Overflow("kv migration head copy bytes"))?;

            let mut batch = ctx.begin_batch().map_err(BackendError::from)?;
            // If prior compute work was chained, make its writes visible to transfer reads.
            batch
                .memory_barrier(VkBarrierKind::ComputeToReadback)
                .map_err(BackendError::from)?;

            for (layer_idx, (old_layer, (k_new, v_new))) in
                self.layers.iter().zip(new_pairs.iter()).enumerate()
            {
                let (Some(k_old), Some(v_old)) = (&old_layer.keys, &old_layer.values) else {
                    return Err(BackendError::Execution {
                        op: "reserve_kv_cache",
                        message: format!(
                            "missing source KV buffers for layer {layer_idx} with committed_seq_len={}",
                            self.committed_seq_len
                        ),
                    });
                };
                // Head-major layout: growing `capacity_tokens` changes the inter-head stride,
                // so copy each KV head's committed region [0..committed_seq_len) independently!
                for kvh in 0..self.spec.kv_heads {
                    let src_off = checked_kv_head_byte_offset(
                        kvh,
                        self.capacity_tokens,
                        0,
                        self.spec.head_dim,
                    )?;
                    let dst_off = checked_kv_head_byte_offset(kvh, new_cap, 0, self.spec.head_dim)?;
                    batch
                        .copy_buffer(k_old, k_new, src_off, dst_off, head_copy_bytes)
                        .map_err(BackendError::from)?;
                    batch
                        .copy_buffer(v_old, v_new, src_off, dst_off, head_copy_bytes)
                        .map_err(BackendError::from)?;
                    copied_bytes = copied_bytes
                        .saturating_add(head_copy_bytes)
                        .saturating_add(head_copy_bytes);
                }
            }

            // Make migrated device-local buffers visible to subsequent compute shaders.
            batch
                .memory_barrier(VkBarrierKind::CopyToCompute)
                .map_err(BackendError::from)?;

            // Submit migration and wait for verified completion BEFORE publishing new buffers.
            let sub = batch
                .submit_with_wait(wait_tl)
                .map_err(BackendError::from)?;
            if let Err(err) = sub.wait() {
                if err.is_device_lost() {
                    self.quarantine("Vulkan device lost during KV cache growth migration");
                }
                // Old cache buffers were only READ (never mutated); new buffers remain retained
                // by `InFlightSubmission` until GPU finishes, and old cache stays published.
                return Err(err.into());
            }
        }

        // Atomic publication across all layers strictly AFTER migration completed!
        let old_buffers: Vec<(Option<VkBuffer>, Option<VkBuffer>)> = self
            .layers
            .iter_mut()
            .zip(new_pairs)
            .map(|(layer, (k_new, v_new))| (layer.keys.replace(k_new), layer.values.replace(v_new)))
            .collect();
        drop(old_buffers);

        let growth_ns = t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        self.capacity_tokens = new_cap;
        self.growth_count = self.growth_count.saturating_add(1);
        self.growth_migration_bytes = self.growth_migration_bytes.saturating_add(copied_bytes);
        self.peak_growth_transient_bytes = self
            .peak_growth_transient_bytes
            .max(transient_overlap_bytes);
        self.growth_migration_time_ns = self.growth_migration_time_ns.saturating_add(growth_ns);
        Ok(())
    }

    /// Completion-verified atomic KV cache commit.
    pub(crate) fn commit_verified(
        &mut self,
        new_seq_len: usize,
        scope_mgr: &VkExecutionScopeManager,
        ctx: &crate::diagnostics::VkDeviceContext,
    ) -> BackendResult<()> {
        if let Err(err) = self.validate_usable("commit_kv_cache", ctx.device_id()) {
            if self.core.is_device_lost() {
                self.quarantine("Vulkan device lost before commit_kv_cache");
            }
            return Err(err);
        }

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            if layer.written_len != new_seq_len {
                return Err(KvCacheError::InconsistentState {
                    layer: layer_idx,
                    layer_len: layer.written_len,
                    expected_len: new_seq_len,
                }
                .into());
            }
        }

        if new_seq_len == self.committed_seq_len
            && matches!(self.tx_state, VkKvTransactionState::Ready)
        {
            return Ok(());
        }

        match self.tx_state {
            VkKvTransactionState::Recording { target_seq_len }
            | VkKvTransactionState::Submitted { target_seq_len }
                if target_seq_len == new_seq_len => {}
            other => {
                return Err(BackendError::Execution {
                    op: "commit_kv_cache",
                    message: format!(
                        "commit_kv_cache(new_seq_len={new_seq_len}) does not match active transaction state {other:?}"
                    ),
                });
            }
        }

        if self.inject_commit_timeout_once {
            self.inject_commit_timeout_once = false;
            self.quarantine(
                "completion timed out during commit_kv_cache; uncommitted tail may still be in flight",
            );
            return Err(VkBackendError::Timeout {
                op: "commit_kv_cache",
                timeout_ms: 0,
            }
            .into());
        }

        // 1. Flush any still-recorded unsubmitted batch touching this transaction
        //    (when caller called `commit_kv_cache` directly without a prior `tensor_to_f32_vec`).
        let mut flushed_batches: HashSet<u64> = HashSet::new();
        for sync in &self.pending_tx_syncs {
            if sync.readiness() == VkTensorReadiness::Recorded {
                let bid = sync.producer_batch_id();
                if flushed_batches.insert(bid) {
                    if let Err(err) = scope_mgr.flush_if_batch_active(bid) {
                        if err.is_device_lost() {
                            self.quarantine("Vulkan device lost while flushing commit batch");
                        }
                        return Err(err.into());
                    }
                }
            }
        }

        // 2. Verify every submission produced during this transaction completed cleanly.
        //    When `DecoderModel` already waited on `tensor_to_f32_vec(&logits)`, all earlier
        //    submissions in the timeline chain are already signaled (zero extra fence stalls!).
        self.tx_state = VkKvTransactionState::Submitted {
            target_seq_len: new_seq_len,
        };
        let mut waited_sub_ids: HashSet<u64> = HashSet::new();
        for sync in &self.pending_tx_syncs {
            match sync.readiness() {
                VkTensorReadiness::Invalidated => {
                    return Err(BackendError::Execution {
                        op: "commit_kv_cache",
                        message:
                            "cannot commit KV cache: producing GPU execution batch was invalidated"
                                .into(),
                    });
                }
                VkTensorReadiness::Ready => {}
                VkTensorReadiness::Recorded => {
                    return Err(BackendError::Execution {
                        op: "commit_kv_cache",
                        message:
                            "cannot commit KV cache: pending GPU batch failed to transition from recorded to submitted"
                                .into(),
                    });
                }
                VkTensorReadiness::Submitted => {
                    if let Some(sub) = sync.producer_submission() {
                        if waited_sub_ids.insert(sub.submission_id()) {
                            match sub.state() {
                                VkSubmissionState::Completed => {}
                                VkSubmissionState::Failed => {
                                    self.quarantine(
                                        "submitted KV transaction failed (device lost)",
                                    );
                                    return Err(VkBackendError::DeviceLost {
                                        op: "commit_kv_cache",
                                        message: "submission failed due to device loss".into(),
                                    }
                                    .into());
                                }
                                VkSubmissionState::Submitted
                                | VkSubmissionState::TimedOutStillInFlight => {
                                    if let Err(err) = sub.wait() {
                                        self.quarantine(format!(
                                            "GPU completion failed during commit_kv_cache: {err}"
                                        ));
                                        return Err(err.into());
                                    }
                                }
                            }
                        }
                        sync.mark_ready();
                    }
                }
            }
        }

        // Reclaim completed submissions so `status_buf` drops all in-flight retention flags.
        let _ = ctx.reclaim_completed().map_err(BackendError::from)?;

        // 3. Check GPU-side numerical validation status word (4 bytes, transparent accounting).
        let mut raw_status = [0u8; 4];
        self.status_buf
            .read_host_bytes(0, &mut raw_status)
            .map_err(BackendError::from)?;
        self.status_readback_count = self.status_readback_count.saturating_add(1);
        self.status_readback_bytes = self.status_readback_bytes.saturating_add(4);
        scope_mgr.record_status_readback(4);

        let flags = u32::from_le_bytes(raw_status);
        self.last_status_flags = flags;
        if !self.status_buf.is_recorded() && !self.status_buf.is_in_flight() {
            let _ = self.status_buf.write_host_bytes(0, &[0u8; 4]);
        }
        if flags != 0 {
            return Err(BackendError::Execution {
                op: "commit_kv_cache",
                message: format!(
                    "GPU attention numerical validation failed before commit (status=0x{flags:x}: non_finite={}, invalid_denom={}, bounds={})",
                    (flags & ATTN_STATUS_FLAG_NON_FINITE) != 0,
                    (flags & ATTN_STATUS_FLAG_INVALID_DENOM) != 0,
                    (flags & ATTN_STATUS_FLAG_BOUNDS) != 0,
                ),
            });
        }

        // 4. Atomically publish the new committed sequence length.
        self.committed_seq_len = new_seq_len;
        self.pending_tx_syncs.clear();
        self.tx_state = VkKvTransactionState::Ready;
        Ok(())
    }

    /// Safe rollback across recorded-unsubmitted and submitted GPU transactions.
    ///
    /// - Discards unsubmitted batches touching the uncommitted tail cleanly.
    /// - Synchronizes any already-submitted GPU commands touching the uncommitted tail before
    ///   allowing future writes to reuse `[committed_seq_len ..)`.
    /// - Quarantines (`Invalidated`) the cache if completion cannot be established safely
    ///   (timeout or device loss), preventing stale/racing tail corruption.
    pub(crate) fn rollback_safe(
        &mut self,
        scope_mgr: &VkExecutionScopeManager,
        ctx: &crate::diagnostics::VkDeviceContext,
    ) {
        if self.device_id != ctx.device_id() {
            self.quarantine("cross-device rollback attempted");
            return;
        }
        if self.core.is_device_lost() {
            self.quarantine("Vulkan device lost during rollback_kv_cache");
            return;
        }
        if self.inject_rollback_timeout_once {
            self.inject_rollback_timeout_once = false;
            self.quarantine(
                "injected timeout while draining submitted uncommitted KV writes during rollback",
            );
            return;
        }
        if self.tx_state == VkKvTransactionState::Invalidated {
            return;
        }

        // 1. Discard any unsubmitted active command batches belonging to this transaction.
        let mut discarded_batches: HashSet<u64> = HashSet::new();
        for sync in &self.pending_tx_syncs {
            if sync.readiness() == VkTensorReadiness::Recorded {
                let bid = sync.producer_batch_id();
                if discarded_batches.insert(bid) {
                    let _ = scope_mgr.discard_unsubmitted_batch_if_matches(bid);
                }
            }
        }

        // 2. Drain any ALREADY-SUBMITTED commands that may be writing to `[committed_seq_len ..)`
        //    so a subsequent retry cannot trigger a WAW hazard on the uncommitted tail!
        let mut waited_sub_ids: HashSet<u64> = HashSet::new();
        for sync in &self.pending_tx_syncs {
            if let Some(sub) = sync.producer_submission() {
                if waited_sub_ids.insert(sub.submission_id()) {
                    match sub.state() {
                        VkSubmissionState::Completed => {}
                        VkSubmissionState::Failed => {
                            self.quarantine("submitted KV transaction failed (device lost)");
                            return;
                        }
                        VkSubmissionState::TimedOutStillInFlight => {
                            // Never assume a timed-out submission finished; poll non-blocking
                            // and quarantine if GPU work is still in flight!
                            match sub.poll_complete() {
                                Ok(true) => {}
                                Ok(false) => {
                                    self.quarantine(
                                        "timed-out GPU submission touching uncommitted KV tail is still in flight; cache quarantined",
                                    );
                                    return;
                                }
                                Err(err) => {
                                    self.quarantine(format!(
                                        "failed polling timed-out KV submission during rollback: {err}"
                                    ));
                                    return;
                                }
                            }
                        }
                        VkSubmissionState::Submitted => {
                            if let Err(err) = sub.wait() {
                                self.quarantine(format!(
                                    "failed waiting for submitted KV transaction during rollback: {err}"
                                ));
                                return;
                            }
                        }
                    }
                }
                sync.mark_ready();
            }
        }

        let _ = ctx.reclaim_completed();
        if !self.status_buf.is_recorded() && !self.status_buf.is_in_flight() {
            let _ = self.status_buf.write_host_bytes(0, &[0u8; 4]);
        }

        // 3. Restore logical per-layer lengths to `committed_seq_len` (committed prefix untouched!).
        for layer in &mut self.layers {
            layer.written_len = self.committed_seq_len;
        }
        self.pending_tx_syncs.clear();
        self.tx_state = VkKvTransactionState::Ready;
    }

    /// Attempt safe recovery of a quarantined cache once all in-flight GPU work has completed
    /// (fails closed if the Vulkan device is lost or work is still timed out).
    pub fn try_clear_quarantine_and_reset(&mut self) -> VkResult<()> {
        self.core.ensure_usable("try_clear_quarantine_and_reset")?;
        for sync in &self.pending_tx_syncs {
            if let Some(sub) = sync.producer_submission() {
                if sub.state() != VkSubmissionState::Completed {
                    let _ = sub.wait()?;
                }
                sync.mark_ready();
            }
        }
        self.pending_tx_syncs.clear();
        self.committed_seq_len = 0;
        for layer in &mut self.layers {
            layer.written_len = 0;
        }
        if !self.status_buf.is_recorded() && !self.status_buf.is_in_flight() {
            let _ = self.status_buf.write_host_bytes(0, &[0u8; 4]);
        }
        self.tx_state = VkKvTransactionState::Ready;
        self.quarantine_reason = None;
        self.last_status_flags = 0;
        Ok(())
    }

    fn drain_for_safe_reset(&mut self) -> bool {
        if self.core.is_device_lost() {
            self.quarantine("cannot reset KV cache on lost Vulkan device");
            return false;
        }
        for sync in &self.pending_tx_syncs {
            match sync.readiness() {
                VkTensorReadiness::Ready | VkTensorReadiness::Invalidated => {}
                VkTensorReadiness::Recorded => {
                    // Unsubmitted commands still reference cache tail; caller did not roll back.
                    self.quarantine(
                        "reset attempted while unsubmitted GPU batch still references KV cache",
                    );
                    return false;
                }
                VkTensorReadiness::Submitted => {
                    if let Some(sub) = sync.producer_submission() {
                        if sub.state() != VkSubmissionState::Completed && sub.wait().is_err() {
                            self.quarantine(
                                "reset failed waiting for in-flight GPU submission referencing KV cache",
                            );
                            return false;
                        }
                        sync.mark_ready();
                    }
                }
            }
        }
        // Double-check no layer buffer is still recorded or in flight.
        for layer in &self.layers {
            if layer
                .keys
                .as_ref()
                .is_some_and(|b| b.is_recorded() || b.is_in_flight())
                || layer
                    .values
                    .as_ref()
                    .is_some_and(|b| b.is_recorded() || b.is_in_flight())
            {
                self.quarantine("reset refused while KV cache buffers remain referenced by GPU");
                return false;
            }
        }
        true
    }
}

impl KvCache for VkKvCache {
    fn sequence_id(&self) -> SequenceId {
        self.config.sequence_id
    }

    fn spec(&self) -> KvCacheSpec {
        self.spec
    }

    fn config(&self) -> KvCacheConfig {
        self.config
    }

    fn seq_len(&self) -> usize {
        self.committed_seq_len
    }

    fn capacity_tokens(&self) -> usize {
        self.capacity_tokens
    }

    fn max_capacity_tokens(&self) -> usize {
        self.max_capacity_tokens
    }

    fn memory_stats(&self) -> KvCacheMemoryStats {
        KvCacheMemoryStats::compute(
            self.spec,
            self.config,
            self.committed_seq_len,
            self.capacity_tokens,
            self.max_capacity_tokens,
        )
        .expect("validated VkKvCache stats cannot overflow")
    }

    fn reset(&mut self) {
        if !self.drain_for_safe_reset() {
            return;
        }
        self.committed_seq_len = 0;
        for layer in &mut self.layers {
            layer.written_len = 0;
        }
        self.pending_tx_syncs.clear();
        if !self.status_buf.is_recorded() && !self.status_buf.is_in_flight() {
            let _ = self.status_buf.write_host_bytes(0, &[0u8; 4]);
        }
        self.tx_state = VkKvTransactionState::Ready;
        self.quarantine_reason = None;
        self.last_status_flags = 0;
    }

    fn reset_for_sequence(&mut self, sequence_id: SequenceId) {
        self.reset();
        if self.tx_state != VkKvTransactionState::Invalidated {
            self.config.sequence_id = sequence_id;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_layer_geometry_and_head_major_offsets_checked() {
        // SmolLM2-135M geometry: 3 kv_heads, cap 2048, head_dim 64
        let (elems, bytes) = checked_kv_layer_buffer_bytes(3, 2048, 64).unwrap();
        assert_eq!(elems, 3 * 2048 * 64);
        assert_eq!(bytes, 3 * 2048 * 64 * 4);

        // Head-major offset: head 0 starts at 0; head 1 starts at cap * head_dim * 4.
        assert_eq!(checked_kv_head_byte_offset(0, 128, 0, 64).unwrap(), 0);
        assert_eq!(
            checked_kv_head_byte_offset(0, 128, 5, 64).unwrap(),
            5 * 64 * 4
        );
        assert_eq!(
            checked_kv_head_byte_offset(1, 128, 0, 64).unwrap(),
            128 * 64 * 4
        );
        assert_eq!(
            checked_kv_head_byte_offset(2, 256, 7, 64).unwrap(),
            (2 * 256 + 7) * 64 * 4
        );

        // Overflow rejected cleanly.
        assert!(checked_kv_layer_buffer_bytes(usize::MAX, 2, 64).is_err());
        assert!(checked_kv_layer_buffer_bytes(1024, 1_000_000, 1024).is_err());
        assert!(checked_kv_head_byte_offset(usize::MAX, 128, 0, 64).is_err());
    }
}
