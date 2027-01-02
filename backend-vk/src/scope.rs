//! Explicit Vulkan execution scope ownership, bounded command batching,
//! dependency-driven barrier insertion, and failure/cancellation semantics (`0` unsafe blocks).

use crate::buffer::VkBuffer;
use crate::command::{VkCommandBatch, VkSubmission};
use crate::diagnostics::VkDeviceContext;
use crate::error::{VkBackendError, VkResult};
use crate::sync::VkBarrierKind;
use crate::tensor::{VkTensor, VkTensorReadiness, VkTensorSyncState};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Cumulative execution scope, command batching, and explicit host readback telemetry.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VkExecutionScopeStats {
    pub scopes_opened: u64,
    pub scopes_finished: u64,
    pub scopes_cancelled: u64,
    pub batches_started: u64,
    pub batches_submitted: u64,
    pub auto_flushes_dispatch_watermark: u64,
    pub auto_flushes_descriptor_pressure: u64,
    pub auto_flushes_memory_pressure: u64,
    pub readback_flushes: u64,
    pub cross_submission_dependencies: u64,
    pub dependency_barriers_inserted: u64,
    pub redundant_barriers_avoided: u64,
    pub tensors_invalidated_on_abort: u64,
    pub host_readback_count: u64,
    pub host_readback_bytes: u64,
    pub host_readback_wait_ns: u64,
    pub host_readback_transfer_ns: u64,
    /// Separate accounting for small GPU numerical-validation status word transfers (never hidden).
    pub status_readback_count: u64,
    pub status_readback_bytes: u64,
    /// Separate accounting for qualification-only diagnostic/layerwise activation readbacks.
    pub diagnostic_readback_count: u64,
    pub diagnostic_readback_bytes: u64,
    pub last_readback_cause: Option<String>,
}

/// Reason a bounded command batch flushed automatically before scope completion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BatchFlushReason {
    ExplicitFinish,
    HostReadback,
    DispatchWatermark,
    DescriptorPressure,
    MemoryPressure,
    ScopeBoundary,
}

struct PendingWrite {
    buffer: VkBuffer,
    offset: u64,
    len: u64,
    is_transfer_write: bool,
}

struct ActiveBatch {
    batch_id: u64,
    batch: VkCommandBatch,
    /// Buffers written in THIS batch that have not yet had a visibility barrier for compute reads.
    pending_writes: HashMap<usize, PendingWrite>,
    /// Host-visible status buffers written by compute shaders in THIS batch needing ComputeToHost barrier.
    pending_host_status_buffers: HashMap<usize, VkBuffer>,
    /// Output tensor sync states produced inside THIS batch.
    produced_tensors: Vec<Arc<VkTensorSyncState>>,
    /// Estimated transient bytes recorded into this batch (deduplicated by buffer key).
    recorded_transient_keys: HashSet<usize>,
    recorded_transient_bytes: u64,
    /// True if any operation recorded into this batch wrote data to a GPU buffer.
    has_any_commands: bool,
}

impl ActiveBatch {
    fn new(batch_id: u64, batch: VkCommandBatch) -> Self {
        Self {
            batch_id,
            batch,
            pending_writes: HashMap::new(),
            pending_host_status_buffers: HashMap::new(),
            produced_tensors: Vec::new(),
            recorded_transient_keys: HashSet::new(),
            recorded_transient_bytes: 0,
            has_any_commands: false,
        }
    }

    fn invalidate_produced(&mut self) -> u64 {
        let count = self.produced_tensors.len() as u64;
        for ts in self.produced_tensors.drain(..) {
            ts.mark_invalidated();
        }
        count
    }
}

struct ScopeManagerInner {
    active_explicit_scope_id: Option<u64>,
    active_batch: Option<ActiveBatch>,
    last_submitted_timeline: Option<u64>,
    last_submission: Option<VkSubmission>,
    next_scope_id: u64,
    next_batch_id: u64,
    max_batch_dispatches: usize,
    max_batch_descriptors: usize,
    max_batch_transient_bytes: u64,
    stats: VkExecutionScopeStats,
}

/// Manages explicit execution scopes and bounded implicit command batching for a [`crate::VkBackend`].
///
/// # Ownership & Concurrency Model
/// - At most ONE explicit execution scope may be active on a `VkBackend` instance at a time.
///   Attempting to open a second overlapping explicit scope returns
///   [`VkBackendError::ExecutionScopeConflict`].
/// - Operations invoked via the hardware-neutral `Backend` trait record into the active scope's
///   command batch (or a bounded implicit batch if no explicit scope is open) without forcing
///   per-operator host synchronization.
/// - Automatic batch boundaries enforce bounded dispatches, descriptor counts, and transient
///   memory pressure, chaining split submissions via Vulkan 1.2 timeline semaphores (or drained
///   barriers when timeline semaphores are unavailable).
/// - If a scope fails or is cancelled before submission, unsubmitted commands are discarded
///   cleanly, all produced tensors from that unsubmitted batch are marked `Invalidated`, and
///   subsequent independent scopes can proceed cleanly.
pub(crate) struct VkExecutionScopeManager {
    context: Arc<VkDeviceContext>,
    inner: Mutex<ScopeManagerInner>,
}

impl VkExecutionScopeManager {
    pub(crate) fn new(context: Arc<VkDeviceContext>) -> Arc<Self> {
        let max_batch_dispatches = context.config().max_batch_dispatches.max(1);
        let max_batch_descriptors =
            (context.config().descriptor_pool_sets as usize / 2).clamp(1, 128);
        let max_batch_transient_bytes =
            (context.config().memory_budget.max_in_flight_bytes / 2).max(1);
        Arc::new(Self {
            context,
            inner: Mutex::new(ScopeManagerInner {
                active_explicit_scope_id: None,
                active_batch: None,
                last_submitted_timeline: None,
                last_submission: None,
                next_scope_id: 1,
                next_batch_id: 1,
                max_batch_dispatches,
                max_batch_descriptors,
                max_batch_transient_bytes,
                stats: VkExecutionScopeStats::default(),
            }),
        })
    }

    pub(crate) fn stats(&self) -> VkExecutionScopeStats {
        self.inner
            .lock()
            .map(|g| g.stats.clone())
            .unwrap_or_default()
    }

    pub(crate) fn has_active_explicit_scope(&self) -> bool {
        self.inner
            .lock()
            .map(|g| g.active_explicit_scope_id.is_some())
            .unwrap_or(false)
    }

    pub(crate) fn has_pending_unsubmitted_work(&self) -> bool {
        self.inner
            .lock()
            .map(|g| g.active_batch.as_ref().is_some_and(|b| b.has_any_commands))
            .unwrap_or(false)
    }

    /// Begin a new explicit execution scope. Rejects overlapping scopes fail-closed.
    pub(crate) fn begin_explicit_scope(self: &Arc<Self>) -> VkResult<VkExecutionScopeGuard> {
        self.context.core.ensure_usable("begin_execution_scope")?;
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| VkBackendError::InternalState("scope manager mutex poisoned".into()))?;

        if let Some(existing_id) = guard.active_explicit_scope_id {
            return Err(VkBackendError::ExecutionScopeConflict(format!(
                "execution scope #{existing_id} is already active on this VkBackend; finish or cancel it before starting another scope"
            )));
        }

        // Flush any prior implicit unsubmitted batch cleanly before starting the explicit scope.
        let _ = Self::flush_locked(&self.context, &mut guard, BatchFlushReason::ScopeBoundary)?;

        let scope_id = guard.next_scope_id;
        guard.next_scope_id += 1;
        guard.active_explicit_scope_id = Some(scope_id);
        guard.stats.scopes_opened += 1;

        Ok(VkExecutionScopeGuard {
            manager: Arc::clone(self),
            scope_id,
            closed: false,
        })
    }

    /// Execute a recording closure against the active bounded command batch.
    ///
    /// Automatically splits/flushes the batch BEFORE recording if adding `incoming_dispatches`
    /// or `incoming_transient_bytes` would exceed configured watermarks.
    /// If `record_fn` returns `Err`, the active batch is safely aborted, its unpublished
    /// tensors are invalidated, and the error is returned without contaminating future scopes.
    pub(crate) fn record_with_batch<F, R>(
        &self,
        incoming_dispatches: usize,
        incoming_transient_bytes: u64,
        read_buffers: &[&VkBuffer],
        record_fn: F,
    ) -> VkResult<R>
    where
        F: FnOnce(&mut VkBatchRecorder<'_>) -> VkResult<R>,
    {
        self.context.core.ensure_usable("record_with_batch")?;
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| VkBackendError::InternalState("scope manager mutex poisoned".into()))?;

        // Check automatic batch flush watermarks BEFORE recording the new op.
        if let Some(active) = guard.active_batch.as_ref() {
            if active.has_any_commands {
                let dispatches_after = active.batch.dispatch_count() as usize + incoming_dispatches;
                let descriptors_after = active.batch.descriptor_count() + incoming_dispatches;
                let mem_after = active
                    .recorded_transient_bytes
                    .saturating_add(incoming_transient_bytes);

                let flush_reason = if dispatches_after > guard.max_batch_dispatches {
                    Some(BatchFlushReason::DispatchWatermark)
                } else if descriptors_after > guard.max_batch_descriptors {
                    Some(BatchFlushReason::DescriptorPressure)
                } else if incoming_transient_bytes > 0
                    && active.recorded_transient_bytes > 0
                    && mem_after > guard.max_batch_transient_bytes
                {
                    Some(BatchFlushReason::MemoryPressure)
                } else {
                    None
                };

                if let Some(reason) = flush_reason {
                    let _ = Self::flush_locked(&self.context, &mut guard, reason)?;
                }
            }
        }

        // If prior in-flight batches occupy too many descriptor sets for `incoming_dispatches`,
        // first reclaim completed submissions and, if still pressured, flush & drain cleanly
        // so deep multi-layer models never exhaust bounded descriptor pools without prematurely
        // polling tiny submissions on every ordinary dispatch.
        if incoming_dispatches > 0 {
            let max_sets = self.context.config().descriptor_pool_sets as usize;
            if self
                .context
                .descriptor_stats()
                .sets_currently_in_use
                .saturating_add(incoming_dispatches)
                > max_sets
            {
                let _ = self.context.reclaim_completed();
                if self
                    .context
                    .descriptor_stats()
                    .sets_currently_in_use
                    .saturating_add(incoming_dispatches)
                    > max_sets
                {
                    let _ = Self::flush_locked(
                        &self.context,
                        &mut guard,
                        BatchFlushReason::DescriptorPressure,
                    )?;
                    self.context.wait_all_idle()?;
                }
            }
        }

        // Ensure an active command batch is open.
        if guard.active_batch.is_none() {
            let batch_id = guard.next_batch_id;
            guard.next_batch_id += 1;
            let raw_batch = self.context.begin_batch()?;
            guard.stats.batches_started += 1;
            guard.active_batch = Some(ActiveBatch::new(batch_id, raw_batch));
        }

        let active = guard
            .active_batch
            .as_mut()
            .expect("active batch initialized above");
        let barriers_before = active.batch.barrier_count();

        // Emit minimal dependency barriers ONLY for input buffers written earlier in THIS batch!
        // Also track any transient input buffers toward `recorded_transient_bytes` so batch
        // memory-pressure auto-flushes always stay well inside `max_in_flight_bytes`.
        let mut checked_keys: HashSet<usize> = HashSet::new();
        let mut avoided = 0u64;
        for &buf in read_buffers {
            if buf.is_empty() {
                continue;
            }
            let key = buf.identity_key();
            if !checked_keys.insert(key) {
                continue;
            }
            if !matches!(
                buf.role(),
                crate::memory::VkBufferRole::ResidentWeight | crate::memory::VkBufferRole::KvCache
            ) && active.recorded_transient_keys.insert(key)
            {
                active.recorded_transient_bytes = active
                    .recorded_transient_bytes
                    .saturating_add(buf.aligned_allocation_bytes());
            }
            if let Some(pw) = active.pending_writes.remove(&key) {
                let kind = if pw.is_transfer_write {
                    VkBarrierKind::CopyToCompute
                } else {
                    VkBarrierKind::ComputeToCompute
                };
                if let Err(err) = active
                    .batch
                    .buffer_barrier(&pw.buffer, pw.offset, pw.len, kind)
                {
                    let inv = active.invalidate_produced();
                    guard.active_batch = None;
                    guard.stats.tensors_invalidated_on_abort += inv;
                    return Err(err);
                }
            } else {
                avoided += 1;
            }
        }

        let (res, barriers_after) = {
            let mut recorder = VkBatchRecorder { active };
            let r = record_fn(&mut recorder);
            if r.is_ok() {
                recorder.active.has_any_commands = true;
            }
            let b_after = recorder.active.batch.barrier_count();
            (r, b_after)
        };

        match res {
            Ok(val) => {
                let added_barriers = barriers_after.saturating_sub(barriers_before);
                guard.stats.dependency_barriers_inserted += added_barriers;
                guard.stats.redundant_barriers_avoided += avoided;
                Ok(val)
            }
            Err(err) => {
                // Recording failed before submission: discard unsubmitted batch safely and
                // invalidate any unpublished output tensors so no stale/partial results escape!
                let inv = guard
                    .active_batch
                    .as_mut()
                    .map_or(0, ActiveBatch::invalidate_produced);
                guard.active_batch = None;
                guard.stats.tensors_invalidated_on_abort += inv;
                Err(err)
            }
        }
    }

    /// Submit any pending unsubmitted commands in the active batch without closing an explicit scope.
    pub(crate) fn flush(&self) -> VkResult<Option<VkSubmission>> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| VkBackendError::InternalState("scope manager mutex poisoned".into()))?;
        Self::flush_locked(&self.context, &mut guard, BatchFlushReason::ExplicitFinish)
    }

    /// Submit the active batch ONLY if its `batch_id` matches `target_batch_id`.
    pub(crate) fn flush_if_batch_active(
        &self,
        target_batch_id: u64,
    ) -> VkResult<Option<VkSubmission>> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| VkBackendError::InternalState("scope manager mutex poisoned".into()))?;
        if guard
            .active_batch
            .as_ref()
            .is_some_and(|b| b.batch_id == target_batch_id)
        {
            Self::flush_locked(&self.context, &mut guard, BatchFlushReason::ExplicitFinish)
        } else {
            Ok(None)
        }
    }

    /// Discard the active unsubmitted batch if its `batch_id` matches `target_batch_id`,
    /// atomically invalidating all unpublished output tensors recorded into that batch.
    pub(crate) fn discard_unsubmitted_batch_if_matches(&self, target_batch_id: u64) -> bool {
        if let Ok(mut guard) = self.inner.lock() {
            if guard
                .active_batch
                .as_ref()
                .is_some_and(|b| b.batch_id == target_batch_id)
            {
                if let Some(mut active) = guard.active_batch.take() {
                    let inv = active.invalidate_produced();
                    guard.stats.tensors_invalidated_on_abort += inv;
                    drop(active);
                }
                return true;
            }
        }
        false
    }

    /// Return the timeline semaphore value of the most recent incomplete submission, if any.
    pub(crate) fn last_pending_timeline(&self) -> Option<u64> {
        self.inner.lock().ok().and_then(|guard| {
            if guard
                .last_submission
                .as_ref()
                .is_some_and(|s| !matches!(s.state(), crate::sync::VkSubmissionState::Completed))
            {
                guard.last_submitted_timeline
            } else {
                None
            }
        })
    }

    /// Record a small GPU numerical-validation status readback separately from activation readbacks.
    pub(crate) fn record_status_readback(&self, bytes: u64) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.stats.status_readback_count += 1;
            guard.stats.status_readback_bytes =
                guard.stats.status_readback_bytes.saturating_add(bytes);
        }
    }

    /// Record a qualification-only diagnostic readback separately from normal inference readbacks.
    pub(crate) fn record_diagnostic_readback(&self, bytes: u64) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.stats.diagnostic_readback_count += 1;
            guard.stats.diagnostic_readback_bytes =
                guard.stats.diagnostic_readback_bytes.saturating_add(bytes);
        }
    }

    /// Flush all pending commands and wait until all submitted GPU work has completed.
    pub(crate) fn synchronize(&self) -> VkResult<()> {
        let sub = self.flush()?;
        if let Some(s) = sub {
            let _ = s.wait()?;
        }
        self.context.wait_all_idle()?;
        let _ = self.context.reclaim_completed()?;
        Ok(())
    }

    /// Prepare `tensor` for explicit host readback:
    /// - Reject invalidated tensors immediately.
    /// - Flush the active batch if `tensor` is still recorded-but-unsubmitted.
    /// - Wait for `tensor`'s producer submission to complete (marking it `Ready`).
    ///
    /// Returns the host completion wait time in nanoseconds.
    pub(crate) fn prepare_for_readback(
        &self,
        tensor: &VkTensor,
        cause: &'static str,
    ) -> VkResult<u64> {
        tensor.validate_device_and_usable("tensor_to_f32_vec", self.context.device_id())?;

        let producer_sub: Option<VkSubmission> = {
            let mut guard = self.inner.lock().map_err(|_| {
                VkBackendError::InternalState("scope manager mutex poisoned".into())
            })?;
            match tensor.readiness() {
                VkTensorReadiness::Invalidated => {
                    return Err(VkBackendError::InvalidTensorState {
                        op: "tensor_to_f32_vec",
                        message:
                            "cannot read back tensor from a failed or cancelled execution scope"
                                .into(),
                    });
                }
                VkTensorReadiness::Ready => None,
                VkTensorReadiness::Recorded => {
                    let target_bid = tensor.sync_state().producer_batch_id();
                    if guard
                        .active_batch
                        .as_ref()
                        .is_some_and(|b| b.batch_id == target_bid)
                    {
                        // Emit explicit readback barrier on target tensor before submitting.
                        if let Some(active) = guard.active_batch.as_mut() {
                            let key = tensor.buffer().identity_key();
                            if let Some(pw) = active.pending_writes.remove(&key) {
                                let kind = if pw.is_transfer_write {
                                    VkBarrierKind::TransferToTransfer
                                } else {
                                    VkBarrierKind::ComputeToReadback
                                };
                                active
                                    .batch
                                    .buffer_barrier(&pw.buffer, pw.offset, pw.len, kind)?;
                                guard.stats.dependency_barriers_inserted += 1;
                            }
                        }
                        Self::flush_locked(
                            &self.context,
                            &mut guard,
                            BatchFlushReason::HostReadback,
                        )?
                    } else {
                        // Batch already transitioned concurrently; inspect submission below.
                        tensor.sync_state().producer_submission()
                    }
                }
                VkTensorReadiness::Submitted => tensor.sync_state().producer_submission(),
            }
        };

        let mut wait_ns = 0u64;
        if let Some(sub) = producer_sub {
            let t0 = Instant::now();
            match sub.wait() {
                Ok(_timing) => {
                    wait_ns = t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
                    tensor.sync_state().mark_ready();
                }
                Err(err) => {
                    // Timeout keeps resources retained; device loss invalidates tensor.
                    if err.is_device_lost() {
                        tensor.sync_state().mark_invalidated();
                    }
                    return Err(err);
                }
            }
        }

        if let Ok(mut guard) = self.inner.lock() {
            guard.stats.host_readback_wait_ns =
                guard.stats.host_readback_wait_ns.saturating_add(wait_ns);
            guard.stats.last_readback_cause = Some(cause.to_string());
        }
        Ok(wait_ns)
    }

    pub(crate) fn record_readback_transfer(&self, bytes: u64, transfer_ns: u64) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.stats.host_readback_count += 1;
            guard.stats.host_readback_bytes = guard.stats.host_readback_bytes.saturating_add(bytes);
            guard.stats.host_readback_transfer_ns = guard
                .stats
                .host_readback_transfer_ns
                .saturating_add(transfer_ns);
        }
    }

    fn finish_explicit_scope(&self, scope_id: u64) -> VkResult<Option<VkSubmission>> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| VkBackendError::InternalState("scope manager mutex poisoned".into()))?;
        if guard.active_explicit_scope_id != Some(scope_id) {
            return Err(VkBackendError::ExecutionScopeConflict(format!(
                "execution scope #{scope_id} is no longer active"
            )));
        }
        let res = Self::flush_locked(&self.context, &mut guard, BatchFlushReason::ExplicitFinish);
        guard.active_explicit_scope_id = None;
        guard.stats.scopes_finished += 1;
        res
    }

    fn cancel_explicit_scope(&self, scope_id: u64) {
        if let Ok(mut guard) = self.inner.lock() {
            if guard.active_explicit_scope_id == Some(scope_id) {
                if let Some(mut active) = guard.active_batch.take() {
                    let inv = active.invalidate_produced();
                    guard.stats.tensors_invalidated_on_abort += inv;
                    // Dropping `active.batch` resets & recycles the unsubmitted command slot cleanly.
                    drop(active);
                }
                guard.active_explicit_scope_id = None;
                guard.stats.scopes_cancelled += 1;
            }
        }
    }

    fn flush_locked(
        context: &VkDeviceContext,
        guard: &mut ScopeManagerInner,
        reason: BatchFlushReason,
    ) -> VkResult<Option<VkSubmission>> {
        let Some(mut active) = guard.active_batch.take() else {
            return Ok(None);
        };
        if !active.has_any_commands {
            return Ok(None);
        }

        // Ensure all remaining pending writes in this batch are made visible for subsequent
        // compute OR transfer/readback commands across submission boundaries!
        if !active.pending_writes.is_empty() {
            let mut has_compute_write = false;
            let mut has_transfer_write = false;
            for pw in active.pending_writes.values() {
                if pw.is_transfer_write {
                    has_transfer_write = true;
                } else {
                    has_compute_write = true;
                }
            }
            active.pending_writes.clear();
            if has_compute_write {
                if let Err(err) = active
                    .batch
                    .memory_barrier(VkBarrierKind::ComputeToComputeAndTransfer)
                {
                    let inv = active.invalidate_produced();
                    guard.stats.tensors_invalidated_on_abort += inv;
                    return Err(err);
                }
                guard.stats.dependency_barriers_inserted += 1;
            }
            if has_transfer_write {
                if let Err(err) = active
                    .batch
                    .memory_barrier(VkBarrierKind::FillToComputeAndTransfer)
                {
                    let inv = active.invalidate_produced();
                    guard.stats.tensors_invalidated_on_abort += inv;
                    return Err(err);
                }
                guard.stats.dependency_barriers_inserted += 1;
            }
        }

        // Make compute writes to host-visible numerical status buffers visible to the host
        // at the existing submission completion boundary (zero extra fence waits).
        if !active.pending_host_status_buffers.is_empty() {
            let status_bufs: Vec<VkBuffer> = active
                .pending_host_status_buffers
                .drain()
                .map(|(_, b)| b)
                .collect();
            for sb in status_bufs {
                if !sb.is_empty() {
                    if let Err(err) = active.batch.buffer_barrier(
                        &sb,
                        0,
                        sb.len_bytes(),
                        VkBarrierKind::ComputeToHost,
                    ) {
                        let inv = active.invalidate_produced();
                        guard.stats.tensors_invalidated_on_abort += inv;
                        return Err(err);
                    }
                    guard.stats.dependency_barriers_inserted += 1;
                }
            }
        }

        let wait_timeline = if guard
            .last_submission
            .as_ref()
            .is_some_and(|s| !matches!(s.state(), crate::sync::VkSubmissionState::Completed))
        {
            guard.last_submitted_timeline
        } else {
            None
        };

        if wait_timeline.is_some() {
            guard.stats.cross_submission_dependencies += 1;
        }

        let _ = context.reclaim_completed();
        let ActiveBatch {
            batch,
            mut produced_tensors,
            ..
        } = active;
        let sub = match batch.submit_with_wait(wait_timeline) {
            Ok(s) => s,
            Err(err) => {
                let inv = produced_tensors.len() as u64;
                for ts in produced_tensors.drain(..) {
                    ts.mark_invalidated();
                }
                guard.stats.tensors_invalidated_on_abort += inv;
                return Err(err);
            }
        };

        // Transition every tensor produced in this batch from Recorded -> Submitted(sub).
        for ts in produced_tensors.drain(..) {
            ts.mark_submitted(sub.clone());
        }

        guard.last_submitted_timeline = sub.timeline_value();
        guard.last_submission = Some(sub.clone());
        guard.stats.batches_submitted += 1;
        match reason {
            BatchFlushReason::DispatchWatermark => {
                guard.stats.auto_flushes_dispatch_watermark += 1;
            }
            BatchFlushReason::DescriptorPressure => {
                guard.stats.auto_flushes_descriptor_pressure += 1;
            }
            BatchFlushReason::MemoryPressure => {
                guard.stats.auto_flushes_memory_pressure += 1;
            }
            BatchFlushReason::HostReadback => {
                guard.stats.readback_flushes += 1;
            }
            BatchFlushReason::ExplicitFinish | BatchFlushReason::ScopeBoundary => {}
        }

        Ok(Some(sub))
    }
}

/// Scoped command recording helper passed into operator recording closures.
pub(crate) struct VkBatchRecorder<'a> {
    active: &'a mut ActiveBatch,
}

impl<'a> VkBatchRecorder<'a> {
    #[inline]
    pub(crate) fn batch_id(&self) -> u64 {
        self.active.batch_id
    }

    #[inline]
    pub(crate) fn batch_mut(&mut self) -> &mut VkCommandBatch {
        &mut self.active.batch
    }

    /// Record a freshly written output buffer and register its tensor sync state with this batch.
    pub(crate) fn register_compute_output(
        &mut self,
        buffer: &VkBuffer,
        offset: u64,
        len: u64,
        sync_state: Arc<VkTensorSyncState>,
    ) {
        if !buffer.is_empty() {
            let key = buffer.identity_key();
            if self.active.recorded_transient_keys.insert(key) {
                self.active.recorded_transient_bytes = self
                    .active
                    .recorded_transient_bytes
                    .saturating_add(buffer.aligned_allocation_bytes());
            }
            self.active.pending_writes.insert(
                key,
                PendingWrite {
                    buffer: buffer.clone(),
                    offset,
                    len,
                    is_transfer_write: false,
                },
            );
        }
        self.active.produced_tensors.push(sync_state);
    }

    /// Record a transfer-written output buffer (`vkCmdFillBuffer` / `vkCmdCopyBuffer`) and its tensor sync state.
    pub(crate) fn register_transfer_output(
        &mut self,
        buffer: &VkBuffer,
        offset: u64,
        len: u64,
        sync_state: Arc<VkTensorSyncState>,
    ) {
        if !buffer.is_empty() {
            let key = buffer.identity_key();
            if self.active.recorded_transient_keys.insert(key) {
                self.active.recorded_transient_bytes = self
                    .active
                    .recorded_transient_bytes
                    .saturating_add(buffer.aligned_allocation_bytes());
            }
            self.active.pending_writes.insert(
                key,
                PendingWrite {
                    buffer: buffer.clone(),
                    offset,
                    len,
                    is_transfer_write: true,
                },
            );
        }
        self.active.produced_tensors.push(sync_state);
    }

    /// Track a transient scratch buffer recorded inside this batch (e.g., token ID upload).
    pub(crate) fn track_transient_buffer(&mut self, buffer: &VkBuffer) {
        if !buffer.is_empty() {
            let key = buffer.identity_key();
            if self.active.recorded_transient_keys.insert(key) {
                self.active.recorded_transient_bytes = self
                    .active
                    .recorded_transient_bytes
                    .saturating_add(buffer.aligned_allocation_bytes());
            }
        }
    }

    /// Register a host-visible GPU status buffer written via compute shader atomics in this batch
    /// so `flush_locked` emits a `ComputeToHost` visibility barrier before submission AND any
    /// subsequent attention dispatch in the same batch gets a `ComputeToCompute` barrier on it.
    pub(crate) fn register_host_status_write(&mut self, status_buf: &VkBuffer) {
        if !status_buf.is_empty() {
            let key = status_buf.identity_key();
            self.active
                .pending_host_status_buffers
                .insert(key, status_buf.clone());
            self.active.pending_writes.insert(
                key,
                PendingWrite {
                    buffer: status_buf.clone(),
                    offset: 0,
                    len: status_buf.len_bytes(),
                    is_transfer_write: false,
                },
            );
        }
    }
}

/// RAII handle owning one explicit Vulkan execution scope.
///
/// - Calling [`Self::finish`] submits any pending recorded commands and closes the scope.
/// - Calling [`Self::finish_and_wait`] submits and waits for completion.
/// - Calling [`Self::cancel`] (or dropping the guard without finishing, e.g. on early `?` error)
///   safely discards unsubmitted commands and marks unpublished output tensors invalid.
pub struct VkExecutionScopeGuard {
    manager: Arc<VkExecutionScopeManager>,
    scope_id: u64,
    closed: bool,
}

impl VkExecutionScopeGuard {
    #[inline]
    pub fn scope_id(&self) -> u64 {
        self.scope_id
    }

    /// Submit any pending recorded commands and close this execution scope cleanly.
    pub fn finish(mut self) -> VkResult<Option<VkSubmission>> {
        self.closed = true;
        self.manager.finish_explicit_scope(self.scope_id)
    }

    /// Submit any pending recorded commands, wait for GPU completion, and close this scope.
    pub fn finish_and_wait(self) -> VkResult<()> {
        let sub = self.finish()?;
        if let Some(s) = sub {
            let _ = s.wait()?;
        }
        Ok(())
    }

    /// Explicitly cancel this execution scope, discarding unsubmitted commands and
    /// invalidating any unpublished tensors produced inside the unsubmitted batch.
    pub fn cancel(mut self) {
        self.closed = true;
        self.manager.cancel_explicit_scope(self.scope_id);
    }
}

impl Drop for VkExecutionScopeGuard {
    fn drop(&mut self) {
        if !self.closed {
            self.closed = true;
            self.manager.cancel_explicit_scope(self.scope_id);
        }
    }
}
