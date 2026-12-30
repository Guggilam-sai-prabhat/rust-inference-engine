//! Native Weight Residency Manager: checked budget accounting, RAII scoped
//! weight leases, deterministic eviction, bounded asynchronous prefetch,
//! validated range-based embedding lookup, and row-tiled vocabulary streaming.

use crate::residency::plan::{ExecutionPlan, ExecutionStage, LayerRoleOwners};
use crate::residency::policy::{
    HybridCachePolicy, LayerStreamingGranularity, ResidencyStats, VocabStreamingMode,
    WeightResidencyConfig, WeightResidencyPolicy,
};
use crate::{ModelError, Result};
use engine_backend::{Backend, BackendError, SharedWeightBytes, WeightEncoding};
use engine_format::{Error as FormatError, WeightSource};
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;

/// RAII lease keeping one canonical weight handle alive and un-evictable for
/// the exact scope of an operator or layer execution.
pub struct WeightLease<B: Backend> {
    owner_id: u32,
    weight: B::Weight,
    manager: Arc<WeightResidencyManager<B>>,
}

impl<B: Backend> WeightLease<B> {
    #[inline]
    pub fn owner_id(&self) -> u32 {
        self.owner_id
    }

    #[inline]
    pub fn weight(&self) -> &B::Weight {
        &self.weight
    }
}

impl<B: Backend> Drop for WeightLease<B> {
    fn drop(&mut self) {
        self.manager.release_owner(self.owner_id);
    }
}

/// RAII lease keeping a deduplicated group of canonical weight handles (such as
/// a complete transformer layer, a grouped Q/K/V or Gate/Up projection, or a
/// future MoE expert weight group) alive and un-evictable until completion.
pub struct WeightGroupLease<B: Backend> {
    weights: HashMap<u32, B::Weight>,
    leased_owners: Vec<u32>,
    manager: Arc<WeightResidencyManager<B>>,
}

impl<B: Backend> WeightGroupLease<B> {
    #[inline]
    pub fn get(&self, owner_id: u32) -> Option<&B::Weight> {
        self.weights.get(&owner_id)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.leased_owners.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.leased_owners.is_empty()
    }
}

impl<B: Backend> Drop for WeightGroupLease<B> {
    fn drop(&mut self) {
        for &owner_id in &self.leased_owners {
            self.manager.release_owner(owner_id);
        }
    }
}

/// RAII lease for an ephemeral budgeted weight buffer (such as a range-loaded
/// mini embedding table or one contiguous vocabulary output row tile).
pub struct TransientWeightLease<B: Backend> {
    weight: Option<B::Weight>,
    bytes: u64,
    core: Arc<BudgetAndStagingCore>,
}

impl<B: Backend> TransientWeightLease<B> {
    #[inline]
    pub fn weight(&self) -> &B::Weight {
        self.weight
            .as_ref()
            .expect("transient weight alive until drop")
    }
}

impl<B: Backend> Drop for TransientWeightLease<B> {
    fn drop(&mut self) {
        // Drop the backend weight handle BEFORE releasing budget accounting so
        // physical storage is released prior to freeing budget headroom.
        drop(self.weight.take());
        self.core.release_transient_bytes(self.bytes);
    }
}

// ============================================================================
// Send + Sync + 'static budget accounting, prefetch staging & worker state
// (completely independent of generic `B: Backend` so `!Sync` mock backends work!)
// ============================================================================

struct StagedOwnerBytes {
    bytes: Vec<u8>,
    byte_len: u64,
    io_ns: u64,
    is_expert: bool,
}

#[derive(Debug, Clone)]
enum PrefetchOutcome {
    Pending,
    Ready,
    Cancelled,
    Failed { message: String, fatal: bool },
}

struct PrefetchWaiter {
    outcome: Mutex<PrefetchOutcome>,
    cvar: Condvar,
}

impl PrefetchWaiter {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            outcome: Mutex::new(PrefetchOutcome::Pending),
            cvar: Condvar::new(),
        })
    }

    fn complete(&self, status: PrefetchOutcome) {
        if let Ok(mut guard) = self.outcome.lock() {
            *guard = status;
            self.cvar.notify_all();
        }
    }

    fn wait(&self) -> PrefetchOutcome {
        let Ok(mut guard) = self.outcome.lock() else {
            return PrefetchOutcome::Failed {
                message: "prefetch waiter lock poisoned".into(),
                fatal: true,
            };
        };
        while matches!(*guard, PrefetchOutcome::Pending) {
            guard = match self.cvar.wait(guard) {
                Ok(g) => g,
                Err(_) => {
                    return PrefetchOutcome::Failed {
                        message: "prefetch waiter lock poisoned".into(),
                        fatal: true,
                    };
                }
            };
        }
        guard.clone()
    }
}

struct PrefetchJob {
    generation: u64,
    owner_ids: Vec<u32>,
}

#[derive(Default)]
struct BudgetState {
    permanently_resident_bytes: u64,
    pinned_owner_count: usize,
    pinned_layer_count: usize,
    active_leased_bytes: u64,
    prefetched_bytes: u64,
    evictable_cached_bytes: u64,
    in_flight_reserved_bytes: u64,
    temporary_io_buffer_bytes: u64,
    backend_owned_weight_bytes: u64,
    transient_active_bytes: u64,

    currently_resident_expert_bytes: u64,
    actively_leased_expert_bytes: u64,
    prefetched_expert_bytes: u64,
    evictable_expert_cache_bytes: u64,
    peak_resident_expert_bytes: u64,

    peak_explicitly_resident_bytes: u64,
    peak_active_lease_bytes: u64,
    peak_in_flight_bytes: u64,
    peak_io_buffer_bytes: u64,

    acquisitions: u64,
    cache_hits: u64,
    cache_hit_bytes: u64,
    cache_misses: u64,
    cache_miss_bytes: u64,
    evictions: u64,
    evicted_bytes: u64,
    requested_weight_bytes: u64,
    user_space_bytes_read: u64,
    io_read_ops: u64,
    coalesced_read_runs: u64,

    expert_acquisitions: u64,
    expert_cache_hits: u64,
    expert_cache_hit_bytes: u64,
    expert_cache_misses: u64,
    expert_cache_miss_bytes: u64,
    expert_evictions: u64,
    expert_evicted_bytes: u64,
    expert_storage_bytes_read: u64,
    expert_acquisition_ns: u64,
    expert_prefetch_wait_ns: u64,

    prefetch_requests_scheduled: u64,
    prefetch_requests_completed: u64,
    prefetch_hits: u64,
    prefetch_misses: u64,
    prefetch_cancelled: u64,
    prefetch_wasted_bytes: u64,
    prefetch_max_queue_depth: usize,

    foreground_load_ns: u64,
    prefetch_wait_ns: u64,
    background_io_ns: u64,
    overlapped_io_ns: u64,

    /// Set of owner IDs currently resident in `ResidentCache<B>` (mirrored here
    /// so the prefetch worker skips already-resident owners without touching `B`).
    resident_owner_ids: BTreeSet<u32>,
    /// Raw prefetched payloads awaiting foreground `Backend::upload_weight`.
    staged: HashMap<u32, StagedOwnerBytes>,
    /// FIFO insertion order of `staged` keys for deterministic cleanup.
    staged_order: VecDeque<u32>,
    /// Currently running background prefetch reads keyed by `owner_id`.
    in_flight_prefetch: HashMap<u32, Arc<PrefetchWaiter>>,
    /// Completed background prefetch errors awaiting foreground observation
    /// (prevents a fast background I/O error from being silently lost before
    /// foreground calls `acquire_owners`).
    failed_prefetch: HashMap<u32, (String, bool)>,
    /// Bounded queue of upcoming stage prefetch jobs.
    queue: VecDeque<PrefetchJob>,
    /// Monotonic cancellation epoch incremented on error/reset.
    cancel_gen: u64,
    shutdown: bool,
}

impl BudgetState {
    fn total_committed_bytes(&self) -> Option<u64> {
        self.backend_owned_weight_bytes
            .checked_add(self.transient_active_bytes)?
            .checked_add(self.prefetched_bytes)?
            .checked_add(self.in_flight_reserved_bytes)?
            .checked_add(self.temporary_io_buffer_bytes)
    }

    fn update_peaks(&mut self) {
        if let Some(committed) = self.total_committed_bytes() {
            self.peak_explicitly_resident_bytes =
                self.peak_explicitly_resident_bytes.max(committed);
        }
        let active_total = self
            .active_leased_bytes
            .saturating_add(self.transient_active_bytes);
        self.peak_active_lease_bytes = self.peak_active_lease_bytes.max(active_total);
        self.peak_in_flight_bytes = self.peak_in_flight_bytes.max(self.in_flight_reserved_bytes);
        self.peak_io_buffer_bytes = self
            .peak_io_buffer_bytes
            .max(self.temporary_io_buffer_bytes);
        let expert_total = self
            .currently_resident_expert_bytes
            .saturating_add(self.prefetched_expert_bytes);
        self.peak_resident_expert_bytes = self.peak_resident_expert_bytes.max(expert_total);
    }

    /// Evict oldest unconsumed staged prefetched buffers until `need` fits or
    /// `staged` is empty, returning dropped buffers for deallocation outside lock.
    fn evict_staged_for_headroom(
        &mut self,
        configured_budget: u64,
        need: u64,
        keep_ids: &BTreeSet<u32>,
    ) -> Vec<Vec<u8>> {
        let mut dropped = Vec::new();
        while let Some(committed) = self.total_committed_bytes() {
            if committed
                .checked_add(need)
                .is_some_and(|t| t <= configured_budget)
            {
                break;
            }
            let Some(pos) = self
                .staged_order
                .iter()
                .position(|id| !keep_ids.contains(id) && self.staged.contains_key(id))
            else {
                break;
            };
            let evict_id = self.staged_order.remove(pos).expect("valid index");
            if let Some(entry) = self.staged.remove(&evict_id) {
                self.prefetched_bytes = self.prefetched_bytes.saturating_sub(entry.byte_len);
                if entry.is_expert {
                    self.prefetched_expert_bytes =
                        self.prefetched_expert_bytes.saturating_sub(entry.byte_len);
                    self.expert_evictions = self.expert_evictions.saturating_add(1);
                    self.expert_evicted_bytes =
                        self.expert_evicted_bytes.saturating_add(entry.byte_len);
                }
                self.prefetch_wasted_bytes =
                    self.prefetch_wasted_bytes.saturating_add(entry.byte_len);
                self.evictions = self.evictions.saturating_add(1);
                self.evicted_bytes = self.evicted_bytes.saturating_add(entry.byte_len);
                dropped.push(entry.bytes);
            }
        }
        dropped
    }
}

struct BudgetAndStagingCore {
    source: Arc<dyn WeightSource>,
    plan: Arc<ExecutionPlan>,
    requested_policy: WeightResidencyPolicy,
    selected_policy: WeightResidencyPolicy,
    hybrid_cache_policy: HybridCachePolicy,
    layer_granularity: LayerStreamingGranularity,
    range_embedding_enabled: bool,
    tiled_vocab_active: bool,
    vocab_tile_rows: usize,
    requested_prefetch_depth: usize,
    effective_prefetch_depth: usize,
    io_buffer_bytes: usize,
    minimum_feasible_budget_bytes: u64,
    configured_budget_bytes: u64,
    mapped_virtual_bytes: u64,
    model_prepare_ns: u64,
    session_invalidated: AtomicBool,
    invalidation_reason: Mutex<Option<String>>,
    state: Mutex<BudgetState>,
    queue_cvar: Condvar,
}

impl BudgetAndStagingCore {
    fn check_session_valid(&self) -> Result<()> {
        if self.session_invalidated.load(Ordering::Acquire) {
            let reason = self
                .invalidation_reason
                .lock()
                .ok()
                .and_then(|g| g.clone())
                .unwrap_or_else(|| "storage corruption detected".into());
            return Err(ModelError::InvalidModel(format!(
                "weight residency session invalidated: {reason}"
            )));
        }
        Ok(())
    }

    fn invalidate_session(&self, reason: String) {
        if let Ok(mut guard) = self.invalidation_reason.lock() {
            if guard.is_none() {
                *guard = Some(reason);
            }
        }
        self.session_invalidated.store(true, Ordering::Release);
        self.cancel_pending_prefetch();
    }

    fn cancel_pending_prefetch(&self) {
        let mut discarded = Vec::new();
        let mut active_waiters: Vec<Arc<PrefetchWaiter>> = Vec::new();
        if let Ok(mut guard) = self.state.lock() {
            guard.cancel_gen = guard.cancel_gen.wrapping_add(1);
            let cancelled = guard.queue.len() as u64;
            guard.queue.clear();
            guard.failed_prefetch.clear();
            guard.prefetch_cancelled = guard.prefetch_cancelled.saturating_add(cancelled);
            active_waiters.extend(guard.in_flight_prefetch.values().cloned());
            // Discard unconsumed staged buffers so memory returns immediately.
            while let Some(id) = guard.staged_order.pop_front() {
                if let Some(entry) = guard.staged.remove(&id) {
                    guard.prefetched_bytes = guard.prefetched_bytes.saturating_sub(entry.byte_len);
                    if entry.is_expert {
                        guard.prefetched_expert_bytes =
                            guard.prefetched_expert_bytes.saturating_sub(entry.byte_len);
                    }
                    guard.prefetch_wasted_bytes =
                        guard.prefetch_wasted_bytes.saturating_add(entry.byte_len);
                    discarded.push(entry.bytes);
                }
            }
        }
        drop(discarded);
        // Synchronously wait for any currently executing background prefetch read
        // to release its in-flight reservation before returning from rollback/cancel.
        if !active_waiters.is_empty() {
            for w in active_waiters {
                let _ = w.wait();
            }
            let mut late_discarded = Vec::new();
            if let Ok(mut guard) = self.state.lock() {
                guard.failed_prefetch.clear();
                while let Some(id) = guard.staged_order.pop_front() {
                    if let Some(entry) = guard.staged.remove(&id) {
                        guard.prefetched_bytes =
                            guard.prefetched_bytes.saturating_sub(entry.byte_len);
                        if entry.is_expert {
                            guard.prefetched_expert_bytes =
                                guard.prefetched_expert_bytes.saturating_sub(entry.byte_len);
                        }
                        guard.prefetch_wasted_bytes =
                            guard.prefetch_wasted_bytes.saturating_add(entry.byte_len);
                        late_discarded.push(entry.bytes);
                    }
                }
            }
            drop(late_discarded);
        }
    }

    fn release_transient_bytes(&self, bytes: u64) {
        if let Ok(mut guard) = self.state.lock() {
            guard.transient_active_bytes = guard.transient_active_bytes.saturating_sub(bytes);
        }
    }

    fn shutdown(&self) {
        let mut discarded = Vec::new();
        if let Ok(mut guard) = self.state.lock() {
            guard.shutdown = true;
            guard.cancel_gen = guard.cancel_gen.wrapping_add(1);
            guard.queue.clear();
            guard.failed_prefetch.clear();
            let drained: Vec<_> = guard.staged.drain().collect();
            for (_, entry) in drained {
                guard.prefetched_bytes = guard.prefetched_bytes.saturating_sub(entry.byte_len);
                if entry.is_expert {
                    guard.prefetched_expert_bytes =
                        guard.prefetched_expert_bytes.saturating_sub(entry.byte_len);
                }
                discarded.push(entry.bytes);
            }
            guard.staged_order.clear();
            self.queue_cvar.notify_all();
        }
        drop(discarded);
    }
}

/// RAII reservation guard guaranteeing `in_flight_reserved_bytes` is always
/// released on allocation failure, I/O error, panic, or early return.
struct InFlightReservation {
    core: Arc<BudgetAndStagingCore>,
    bytes: u64,
}

impl InFlightReservation {
    fn commit(mut self) -> u64 {
        let bytes = self.bytes;
        self.bytes = 0;
        bytes
    }
}

impl Drop for InFlightReservation {
    fn drop(&mut self) {
        if self.bytes > 0 {
            if let Ok(mut guard) = self.core.state.lock() {
                guard.in_flight_reserved_bytes =
                    guard.in_flight_reserved_bytes.saturating_sub(self.bytes);
            }
            self.bytes = 0;
        }
    }
}

fn is_fatal_format_error(err: &FormatError) -> bool {
    matches!(
        err,
        FormatError::Truncated
            | FormatError::DirectoryChecksum
            | FormatError::SectionChecksum(_)
            | FormatError::Invalid(_)
            | FormatError::Magic
    )
}

fn run_prefetch_worker(core: Arc<BudgetAndStagingCore>) {
    loop {
        let job = {
            let Ok(mut guard) = core.state.lock() else {
                return;
            };
            while !guard.shutdown && guard.queue.is_empty() {
                guard = match core.queue_cvar.wait(guard) {
                    Ok(g) => g,
                    Err(_) => return,
                };
            }
            if guard.shutdown {
                return;
            }
            guard.queue.pop_front()
        };
        let Some(job) = job else {
            continue;
        };
        if core.session_invalidated.load(Ordering::Acquire) {
            continue;
        }

        // Filter out already-resident, staged, or in-flight owners and attempt
        // a non-evicting best-effort reservation strictly inside the budget.
        let (filtered_owners, total_bytes, waiter, mut reservation) = {
            let Ok(mut guard) = core.state.lock() else {
                return;
            };
            if guard.shutdown || job.generation != guard.cancel_gen {
                guard.prefetch_cancelled = guard.prefetch_cancelled.saturating_add(1);
                continue;
            }
            let mut filtered = Vec::new();
            let mut needed = 0u64;
            let mut seen = BTreeSet::new();
            for &owner_id in &job.owner_ids {
                if !seen.insert(owner_id)
                    || guard.resident_owner_ids.contains(&owner_id)
                    || guard.staged.contains_key(&owner_id)
                    || guard.in_flight_prefetch.contains_key(&owner_id)
                {
                    continue;
                }
                if let Some(spec) = core.plan.owners.get(&owner_id) {
                    let Some(next) = needed.checked_add(spec.byte_len) else {
                        needed = u64::MAX;
                        break;
                    };
                    needed = next;
                    filtered.push(owner_id);
                }
            }
            if filtered.is_empty() || needed == 0 {
                continue;
            }
            // Keep budget strictly enforced: never evict active or pinned
            // weights for prefetch, and do not exceed configured budget.
            let keep: BTreeSet<u32> = filtered.iter().copied().collect();
            let dropped =
                guard.evict_staged_for_headroom(core.configured_budget_bytes, needed, &keep);
            let fits = guard
                .total_committed_bytes()
                .and_then(|c| c.checked_add(needed))
                .is_some_and(|t| t <= core.configured_budget_bytes);
            if !fits {
                drop(guard);
                drop(dropped);
                continue;
            }
            guard.in_flight_reserved_bytes = guard.in_flight_reserved_bytes.saturating_add(needed);
            guard.update_peaks();
            let waiter = PrefetchWaiter::new();
            for &id in &filtered {
                guard.in_flight_prefetch.insert(id, Arc::clone(&waiter));
            }
            drop(guard);
            drop(dropped);
            (
                filtered,
                needed,
                waiter,
                Some(InFlightReservation {
                    core: Arc::clone(&core),
                    bytes: needed,
                }),
            )
        };

        // Perform fallible allocation and coalesced physical-order read outside locks.
        type PrefetchReadResult = std::result::Result<
            (Vec<(u32, Vec<u8>)>, engine_format::GroupReadStats),
            (String, bool),
        >;
        let t_io = Instant::now();
        let read_result = catch_unwind(AssertUnwindSafe(|| -> PrefetchReadResult {
            let mut buffers: Vec<(u32, Vec<u8>)> = Vec::with_capacity(filtered_owners.len());
            for &owner_id in &filtered_owners {
                let spec = core
                    .plan
                    .owners
                    .get(&owner_id)
                    .ok_or_else(|| (format!("unknown owner ID {owner_id}"), true))?;
                let len = usize::try_from(spec.byte_len)
                    .map_err(|_| ("prefetch tensor length overflow".to_string(), false))?;
                let mut buf = Vec::new();
                buf.try_reserve_exact(len).map_err(|_| {
                    (
                        format!("prefetch allocation failed for {len} bytes (owner {owner_id})"),
                        false,
                    )
                })?;
                buf.resize(len, 0);
                buffers.push((owner_id, buf));
            }
            let mut reqs: Vec<(u32, &mut [u8])> = buffers
                .iter_mut()
                .map(|(id, buf)| (*id, buf.as_mut_slice()))
                .collect();
            let stats = core
                .source
                .read_owner_group_into(&mut reqs, core.io_buffer_bytes)
                .map_err(|err| {
                    let fatal = is_fatal_format_error(&err);
                    (err.to_string(), fatal)
                })?;
            Ok((buffers, stats))
        }));
        let io_ns = t_io.elapsed().as_nanos() as u64;

        match read_result {
            Ok(Ok((buffers, io_stats))) => {
                let mut discard_buffers: Vec<Vec<u8>> = Vec::new();
                let outcome = {
                    let Ok(mut guard) = core.state.lock() else {
                        waiter.complete(PrefetchOutcome::Failed {
                            message: "budget lock poisoned".into(),
                            fatal: true,
                        });
                        return;
                    };
                    for &id in &filtered_owners {
                        guard.in_flight_prefetch.remove(&id);
                    }
                    guard.user_space_bytes_read = guard
                        .user_space_bytes_read
                        .saturating_add(io_stats.source_bytes_read);
                    let expert_bytes_in_batch: u64 = filtered_owners
                        .iter()
                        .filter_map(|id| core.plan.owners.get(id))
                        .filter(|s| s.role_category.is_expert())
                        .map(|s| s.byte_len)
                        .sum();
                    if expert_bytes_in_batch > 0 {
                        guard.expert_storage_bytes_read = guard
                            .expert_storage_bytes_read
                            .saturating_add(expert_bytes_in_batch);
                    }
                    guard.io_read_ops = guard.io_read_ops.saturating_add(io_stats.read_ops);
                    guard.coalesced_read_runs = guard
                        .coalesced_read_runs
                        .saturating_add(io_stats.coalesced_runs);
                    guard.peak_io_buffer_bytes = guard
                        .peak_io_buffer_bytes
                        .max(io_stats.peak_temp_buffer_bytes);
                    guard.background_io_ns = guard.background_io_ns.saturating_add(io_ns);

                    if guard.shutdown || job.generation != guard.cancel_gen {
                        guard.prefetch_cancelled = guard.prefetch_cancelled.saturating_add(1);
                        guard.prefetch_wasted_bytes =
                            guard.prefetch_wasted_bytes.saturating_add(total_bytes);
                        for (_, b) in buffers {
                            discard_buffers.push(b);
                        }
                        PrefetchOutcome::Cancelled
                    } else {
                        // Atomically transfer reservation -> staged prefetched bytes.
                        let committed = reservation
                            .take()
                            .expect("prefetch reservation active before commit")
                            .commit();
                        guard.in_flight_reserved_bytes =
                            guard.in_flight_reserved_bytes.saturating_sub(committed);
                        let per_owner_io = if buffers.is_empty() {
                            0
                        } else {
                            io_ns / (buffers.len() as u64)
                        };
                        for (id, buf) in buffers {
                            let len = buf.len() as u64;
                            let is_expert = core
                                .plan
                                .owners
                                .get(&id)
                                .is_some_and(|s| s.role_category.is_expert());
                            if guard.resident_owner_ids.contains(&id) {
                                // Already loaded concurrently by foreground.
                                guard.prefetch_wasted_bytes =
                                    guard.prefetch_wasted_bytes.saturating_add(len);
                                discard_buffers.push(buf);
                                continue;
                            }
                            guard.prefetched_bytes = guard.prefetched_bytes.saturating_add(len);
                            if is_expert {
                                guard.prefetched_expert_bytes =
                                    guard.prefetched_expert_bytes.saturating_add(len);
                            }
                            if let Some(old) = guard.staged.insert(
                                id,
                                StagedOwnerBytes {
                                    bytes: buf,
                                    byte_len: len,
                                    io_ns: per_owner_io,
                                    is_expert,
                                },
                            ) {
                                guard.prefetched_bytes =
                                    guard.prefetched_bytes.saturating_sub(old.byte_len);
                                if old.is_expert {
                                    guard.prefetched_expert_bytes =
                                        guard.prefetched_expert_bytes.saturating_sub(old.byte_len);
                                }
                                discard_buffers.push(old.bytes);
                            } else {
                                guard.staged_order.push_back(id);
                            }
                        }
                        guard.prefetch_requests_completed =
                            guard.prefetch_requests_completed.saturating_add(1);
                        guard.update_peaks();
                        PrefetchOutcome::Ready
                    }
                };
                drop(reservation);
                drop(discard_buffers);
                waiter.complete(outcome);
            }
            Ok(Err((message, fatal))) => {
                if let Ok(mut guard) = core.state.lock() {
                    let record_err = !guard.shutdown && job.generation == guard.cancel_gen;
                    for &id in &filtered_owners {
                        guard.in_flight_prefetch.remove(&id);
                        if record_err {
                            guard.failed_prefetch.insert(id, (message.clone(), fatal));
                        }
                    }
                    guard.background_io_ns = guard.background_io_ns.saturating_add(io_ns);
                }
                drop(reservation);
                if fatal {
                    core.invalidate_session(message.clone());
                }
                waiter.complete(PrefetchOutcome::Failed { message, fatal });
            }
            Err(_) => {
                if let Ok(mut guard) = core.state.lock() {
                    for &id in &filtered_owners {
                        guard.in_flight_prefetch.remove(&id);
                    }
                }
                drop(reservation);
                let message = "weight prefetch worker panicked during I/O".to_string();
                core.invalidate_session(message.clone());
                waiter.complete(PrefetchOutcome::Failed {
                    message,
                    fatal: true,
                });
            }
        }
    }
}

// ============================================================================
// Backend-typed resident weight handle cache & WeightResidencyManager<B>
// ============================================================================

struct ResidentEntry<B: Backend> {
    weight: B::Weight,
    /// Explicitly owned heap weight bytes (`0` for zero-copy mapped handles).
    owned_bytes: u64,
    is_pinned: bool,
    is_expert: bool,
    active_leases: usize,
    last_touch_seq: u64,
}

struct ResidentCache<B: Backend> {
    entries: HashMap<u32, ResidentEntry<B>>,
    touch_seq: u64,
}

impl<B: Backend> Default for ResidentCache<B> {
    fn default() -> Self {
        Self {
            entries: HashMap::new(),
            touch_seq: 0,
        }
    }
}

/// Hardware-neutral native Weight Residency Manager coordinating validated
/// weight storage, explicit weight-memory budgeting, scoped leases, eviction,
/// synchronous/asynchronous prefetch streaming, hybrid pinning, and mapped access.
pub struct WeightResidencyManager<B: Backend> {
    core: Arc<BudgetAndStagingCore>,
    cache: Mutex<ResidentCache<B>>,
    prefetch_thread: Mutex<Option<JoinHandle<()>>>,
}

impl<B: Backend> Drop for WeightResidencyManager<B> {
    fn drop(&mut self) {
        self.core.shutdown();
        if let Ok(mut handle_slot) = self.prefetch_thread.lock() {
            if let Some(handle) = handle_slot.take() {
                let _ = handle.join();
            }
        }
    }
}

impl<B: Backend> WeightResidencyManager<B> {
    /// Prepare a [`WeightResidencyManager`] from a validated [`WeightSource`],
    /// [`ExecutionPlan`], `backend`, and explicit [`WeightResidencyConfig`].
    pub fn prepare(
        source: Arc<dyn WeightSource>,
        plan: Arc<ExecutionPlan>,
        backend: &B,
        config: &WeightResidencyConfig,
    ) -> Result<Arc<Self>> {
        let t_prep = Instant::now();
        let caps = backend.capabilities();
        let requested_prefetch_depth = config.clamped_prefetch_depth();
        let reqs = plan.budget_requirements(config)?;
        let io_buffer_bytes = usize::try_from(reqs.io_buffer_bytes)
            .unwrap_or_else(|_| config.clamped_io_buffer_bytes());

        let configured_budget = config
            .weight_memory_budget
            .unwrap_or(caps.max_weight_bytes)
            .min(caps.max_weight_bytes);
        if configured_budget == 0 {
            return Err(ModelError::InvalidInput(
                "weight memory budget must be positive".into(),
            ));
        }

        // Validate policy feasibility upfront (fail closed before execution).
        match config.policy {
            WeightResidencyPolicy::Resident => {
                if reqs.total_unique_weight_bytes > configured_budget {
                    return Err(ModelError::InvalidModel(format!(
                        "unique model weight payload ({} bytes) exceeds resident weight budget ({configured_budget} bytes)",
                        reqs.total_unique_weight_bytes
                    )));
                }
            }
            WeightResidencyPolicy::Mapped => {
                if !source.supports_mapped_access() {
                    return Err(ModelError::InvalidInput(format!(
                        "weight residency policy 'mapped' is unsupported for source backing '{}'; use a validated private-snapshot RIF file or 'streaming'/'hybrid'/'resident'",
                        source.model_identity().backing_kind
                    )));
                }
                if !backend.supports_zero_copy_shared_weights() {
                    return Err(ModelError::InvalidInput(
                        "weight residency policy 'mapped' requires a backend with zero-copy shared weight support".into(),
                    ));
                }
            }
            WeightResidencyPolicy::Streaming | WeightResidencyPolicy::Hybrid => {
                if configured_budget < reqs.selected_min_feasible_bytes {
                    return Err(ModelError::InvalidInput(format!(
                        "configured weight budget ({configured_budget} bytes) is below minimum feasible {} budget ({} bytes; largest tensor {:?} = {} bytes, largest layer = {} bytes, io_buffer = {} bytes)",
                        config.policy,
                        reqs.selected_min_feasible_bytes,
                        reqs.largest_tensor_name,
                        reqs.largest_tensor_bytes,
                        reqs.largest_layer_bytes,
                        reqs.io_buffer_bytes
                    )));
                }
            }
        }

        let (
            layer_granularity,
            tiled_vocab_active,
            vocab_tile_rows,
            pinned_owners,
            pinned_layer_count,
            effective_prefetch_depth,
            mapped_virtual_bytes,
        ) = match config.policy {
            WeightResidencyPolicy::Resident => (
                LayerStreamingGranularity::FullLayer,
                false,
                0,
                plan.owners.keys().copied().collect::<BTreeSet<u32>>(),
                plan.layers.len(),
                0,
                0,
            ),
            WeightResidencyPolicy::Mapped => (
                LayerStreamingGranularity::FullLayer,
                false,
                0,
                BTreeSet::new(),
                0,
                0,
                source.mapped_virtual_bytes(),
            ),
            WeightResidencyPolicy::Streaming => {
                let granularity = if configured_budget
                    >= reqs
                        .largest_layer_bytes
                        .saturating_add(io_buffer_bytes as u64)
                {
                    LayerStreamingGranularity::FullLayer
                } else {
                    LayerStreamingGranularity::OperatorGroup
                };
                let full_output_fits = configured_budget
                    >= reqs
                        .output_weight_bytes
                        .saturating_add(io_buffer_bytes as u64);
                let use_tiled = match config.vocab_streaming_mode {
                    VocabStreamingMode::FullTensorOnly => false,
                    VocabStreamingMode::ForceTiled => true,
                    VocabStreamingMode::Auto => !full_output_fits,
                };
                let tile_rows = if use_tiled {
                    let avail = configured_budget.saturating_sub(io_buffer_bytes as u64);
                    plan.choose_vocab_tile_rows(avail, config.vocab_tile_rows)?
                } else {
                    0
                };
                let eff_prefetch = if granularity == LayerStreamingGranularity::FullLayer
                    && requested_prefetch_depth > 0
                    && configured_budget >= reqs.min_feasible_prefetch_depth1_bytes
                {
                    1
                } else {
                    0
                };
                (
                    granularity,
                    use_tiled,
                    tile_rows,
                    BTreeSet::new(),
                    0,
                    eff_prefetch,
                    0,
                )
            }
            WeightResidencyPolicy::Hybrid => {
                let granularity = if configured_budget
                    >= reqs
                        .largest_layer_bytes
                        .saturating_add(io_buffer_bytes as u64)
                {
                    LayerStreamingGranularity::FullLayer
                } else {
                    LayerStreamingGranularity::OperatorGroup
                };
                let (pinned, pinned_layers, eff_prefetch) = match config.hybrid_cache_policy {
                    HybridCachePolicy::StablePinned => plan.select_stable_pinned_subset(
                        configured_budget,
                        requested_prefetch_depth,
                        io_buffer_bytes as u64,
                        &reqs,
                    ),
                    HybridCachePolicy::ExpertAware => plan.select_expert_aware_pinned_subset(
                        configured_budget,
                        requested_prefetch_depth,
                        io_buffer_bytes as u64,
                        &reqs,
                    ),
                    HybridCachePolicy::Lru => {
                        let pf = if granularity == LayerStreamingGranularity::FullLayer
                            && requested_prefetch_depth > 0
                            && configured_budget >= reqs.min_feasible_prefetch_depth1_bytes
                        {
                            1
                        } else {
                            0
                        };
                        (BTreeSet::new(), 0, pf)
                    }
                };
                let output_pinned = pinned.contains(&plan.output_weight);
                let pinned_bytes_total: u64 =
                    pinned.iter().map(|id| plan.owners[id].byte_len).sum();
                let remaining_after_pinned = configured_budget
                    .saturating_sub(pinned_bytes_total)
                    .saturating_sub(io_buffer_bytes as u64);
                let use_tiled = if output_pinned {
                    false
                } else {
                    match config.vocab_streaming_mode {
                        VocabStreamingMode::FullTensorOnly => {
                            if reqs.output_weight_bytes > remaining_after_pinned {
                                return Err(ModelError::InvalidInput(format!(
                                    "full output weight ({} bytes) does not fit alongside pinned hybrid weights ({pinned_bytes_total} bytes) in budget ({configured_budget} bytes)",
                                    reqs.output_weight_bytes
                                )));
                            }
                            false
                        }
                        VocabStreamingMode::ForceTiled => true,
                        VocabStreamingMode::Auto => {
                            reqs.output_weight_bytes > remaining_after_pinned
                        }
                    }
                };
                let tile_rows = if use_tiled {
                    plan.choose_vocab_tile_rows(remaining_after_pinned, config.vocab_tile_rows)?
                } else {
                    0
                };
                (
                    granularity,
                    use_tiled,
                    tile_rows,
                    pinned,
                    pinned_layers,
                    eff_prefetch,
                    0,
                )
            }
        };

        let range_embedding_enabled = match config.policy {
            WeightResidencyPolicy::Resident | WeightResidencyPolicy::Mapped => false,
            WeightResidencyPolicy::Streaming | WeightResidencyPolicy::Hybrid => {
                config.enable_range_embedding_lookup
                    && !pinned_owners.contains(&plan.token_embedding)
            }
        };

        let core = Arc::new(BudgetAndStagingCore {
            source: Arc::clone(&source),
            plan: Arc::clone(&plan),
            requested_policy: config.policy,
            selected_policy: config.policy,
            hybrid_cache_policy: config.hybrid_cache_policy,
            layer_granularity,
            range_embedding_enabled,
            tiled_vocab_active,
            vocab_tile_rows,
            requested_prefetch_depth,
            effective_prefetch_depth,
            io_buffer_bytes,
            minimum_feasible_budget_bytes: reqs.selected_min_feasible_bytes,
            configured_budget_bytes: configured_budget,
            mapped_virtual_bytes,
            model_prepare_ns: 0,
            session_invalidated: AtomicBool::new(false),
            invalidation_reason: Mutex::new(None),
            state: Mutex::new(BudgetState::default()),
            queue_cvar: Condvar::new(),
        });

        let mut cache = ResidentCache::<B>::default();

        // Preload permanently pinned owners (all owners for Resident; selected
        // stable subset for Hybrid::StablePinned) in ascending physical order.
        if !pinned_owners.is_empty() {
            let mut ordered: Vec<u32> = pinned_owners.iter().copied().collect();
            ordered.sort_unstable_by_key(|id| plan.owners[id].payload_offset);
            let mut pinned_bytes = 0u64;
            let mut pinned_expert_bytes = 0u64;
            let mut read_bytes = 0u64;
            let mut read_ops = 0u64;

            for owner_id in ordered {
                let spec = &plan.owners[&owner_id];
                let len = usize::try_from(spec.byte_len).map_err(|_| {
                    ModelError::InvalidModel(format!(
                        "owner tensor {:?} length {} exceeds usize",
                        spec.name, spec.byte_len
                    ))
                })?;
                let mut raw = Vec::new();
                raw.try_reserve_exact(len).map_err(|_| {
                    ModelError::Backend(BackendError::ResourceLimit(format!(
                        "failed to allocate {len} bytes for pinned owner {:?}",
                        spec.name
                    )))
                })?;
                raw.resize(len, 0);
                source.read_tensor_range_into(owner_id, 0..spec.byte_len, &mut raw)?;
                let weight = backend.upload_weight(spec.encoding, spec.shape.clone(), raw)?;
                pinned_bytes = pinned_bytes
                    .checked_add(spec.byte_len)
                    .ok_or_else(|| ModelError::InvalidModel("pinned byte count overflow".into()))?;
                let is_expert = spec.role_category.is_expert();
                if is_expert {
                    pinned_expert_bytes = pinned_expert_bytes.saturating_add(spec.byte_len);
                }
                read_bytes = read_bytes.saturating_add(spec.byte_len);
                read_ops += 1;
                cache.entries.insert(
                    owner_id,
                    ResidentEntry {
                        weight,
                        owned_bytes: spec.byte_len,
                        is_pinned: true,
                        is_expert,
                        active_leases: 0,
                        last_touch_seq: 0,
                    },
                );
            }
            if let Ok(mut guard) = core.state.lock() {
                guard.permanently_resident_bytes = pinned_bytes;
                guard.pinned_owner_count = pinned_owners.len();
                guard.pinned_layer_count = pinned_layer_count;
                guard.backend_owned_weight_bytes = pinned_bytes;
                guard.currently_resident_expert_bytes = pinned_expert_bytes;
                guard.expert_storage_bytes_read = pinned_expert_bytes;
                guard.user_space_bytes_read = read_bytes;
                guard.io_read_ops = read_ops;
                guard.resident_owner_ids = pinned_owners;
                guard.update_peaks();
            }
        }

        let prep_ns = t_prep.elapsed().as_nanos() as u64;
        // Recreate core with final `model_prepare_ns` cleanly before spawning prefetch worker.
        let final_state = core
            .state
            .lock()
            .map(|mut g| std::mem::take(&mut *g))
            .unwrap_or_default();
        let core = Arc::new(BudgetAndStagingCore {
            source,
            plan,
            requested_policy: config.policy,
            selected_policy: config.policy,
            hybrid_cache_policy: config.hybrid_cache_policy,
            layer_granularity,
            range_embedding_enabled,
            tiled_vocab_active,
            vocab_tile_rows,
            requested_prefetch_depth,
            effective_prefetch_depth,
            io_buffer_bytes,
            minimum_feasible_budget_bytes: reqs.selected_min_feasible_bytes,
            configured_budget_bytes: configured_budget,
            mapped_virtual_bytes,
            model_prepare_ns: prep_ns,
            session_invalidated: AtomicBool::new(false),
            invalidation_reason: Mutex::new(None),
            state: Mutex::new(final_state),
            queue_cvar: Condvar::new(),
        });

        let prefetch_handle = if effective_prefetch_depth > 0 {
            let worker_core = Arc::clone(&core);
            let handle = thread::Builder::new()
                .name("rif-weight-prefetch".into())
                .spawn(move || run_prefetch_worker(worker_core))
                .map_err(|err| {
                    ModelError::Backend(BackendError::Execution {
                        op: "weight_prefetch_spawn",
                        message: format!("failed to spawn weight prefetch worker: {err}"),
                    })
                })?;
            Some(handle)
        } else {
            None
        };

        Ok(Arc::new(Self {
            core,
            cache: Mutex::new(cache),
            prefetch_thread: Mutex::new(prefetch_handle),
        }))
    }

    pub fn plan(&self) -> &ExecutionPlan {
        &self.core.plan
    }

    pub fn source(&self) -> &Arc<dyn WeightSource> {
        &self.core.source
    }

    pub fn policy(&self) -> WeightResidencyPolicy {
        self.core.selected_policy
    }

    pub fn layer_granularity(&self) -> LayerStreamingGranularity {
        self.core.layer_granularity
    }

    pub fn range_embedding_enabled(&self) -> bool {
        self.core.range_embedding_enabled
    }

    pub fn tiled_vocab_active(&self) -> bool {
        self.core.tiled_vocab_active
    }

    pub fn vocab_tile_rows(&self) -> usize {
        self.core.vocab_tile_rows
    }

    pub fn configured_budget_bytes(&self) -> u64 {
        self.core.configured_budget_bytes
    }

    /// Approximate budget available for non-pinned dynamic allocations (excluding
    /// permanently pinned owners and bounded coalescing I/O staging buffer).
    pub fn remaining_unpinned_budget_bytes(&self) -> u64 {
        let pinned = self
            .core
            .state
            .lock()
            .map(|g| g.permanently_resident_bytes)
            .unwrap_or(0);
        self.core
            .configured_budget_bytes
            .saturating_sub(pinned)
            .saturating_sub(self.core.io_buffer_bytes as u64)
    }

    pub fn cancel_pending_prefetch(&self) {
        self.core.cancel_pending_prefetch();
    }

    pub fn is_owner_resident(&self, owner_id: u32) -> bool {
        self.cache
            .lock()
            .map(|c| c.entries.contains_key(&owner_id))
            .unwrap_or(false)
    }

    /// Schedule bounded asynchronous prefetch of `owner_ids` (for example the
    /// next transformer layer or a set of selected MoE expert weights).
    pub fn schedule_prefetch(&self, owner_ids: Vec<u32>) {
        if self.core.effective_prefetch_depth == 0
            || owner_ids.is_empty()
            || self.core.session_invalidated.load(Ordering::Acquire)
        {
            return;
        }
        if let Ok(mut guard) = self.core.state.lock() {
            if guard.shutdown || guard.queue.len() >= self.core.effective_prefetch_depth {
                return;
            }
            let any_needed = owner_ids.iter().any(|id| {
                !guard.resident_owner_ids.contains(id)
                    && !guard.staged.contains_key(id)
                    && !guard.in_flight_prefetch.contains_key(id)
            });
            if !any_needed {
                return;
            }
            let gen = guard.cancel_gen;
            guard.queue.push_back(PrefetchJob {
                generation: gen,
                owner_ids,
            });
            guard.prefetch_requests_scheduled = guard.prefetch_requests_scheduled.saturating_add(1);
            guard.prefetch_max_queue_depth = guard.prefetch_max_queue_depth.max(guard.queue.len());
            self.core.queue_cvar.notify_one();
        }
    }

    /// Schedule prefetch for the next sequential execution stage when appropriate.
    pub fn schedule_next_stage_prefetch(&self, current: ExecutionStage) {
        if self.core.effective_prefetch_depth == 0
            || self.core.layer_granularity != LayerStreamingGranularity::FullLayer
        {
            return;
        }
        let Some(next) = self.core.plan.next_stage(current) else {
            return;
        };
        if matches!(next, ExecutionStage::OutputProjection) && self.core.tiled_vocab_active {
            return;
        }
        let owners = self.core.plan.stage_owners(next);
        self.schedule_prefetch(owners);
    }

    /// Acquire a scoped RAII lease for one canonical owner tensor.
    pub fn acquire_owner(self: &Arc<Self>, owner_id: u32, backend: &B) -> Result<WeightLease<B>> {
        let mut group = self.acquire_owners(&[owner_id], backend)?;
        let weight = group
            .weights
            .remove(&owner_id)
            .ok_or(engine_format::Error::TensorNotFound(owner_id))?;
        // Transfer the single lease ownership cleanly from `group` into `WeightLease`.
        group.leased_owners.clear();
        Ok(WeightLease {
            owner_id,
            weight,
            manager: Arc::clone(self),
        })
    }

    /// Acquire a deduplicated group of canonical owner tensors atomically under
    /// the configured weight-memory budget (e.g., a complete layer, a grouped
    /// Q/K/V or Gate/Up projection, or selected MoE expert weights).
    pub fn acquire_owners(
        self: &Arc<Self>,
        owner_ids: &[u32],
        backend: &B,
    ) -> Result<WeightGroupLease<B>> {
        self.core.check_session_valid()?;

        // Deduplicate requested owner IDs while preserving deterministic order.
        let mut unique_ids = Vec::with_capacity(owner_ids.len());
        let mut seen = BTreeSet::new();
        for &id in owner_ids {
            if seen.insert(id) {
                let _ = self.core.plan.owner(id)?;
                unique_ids.push(id);
            }
        }

        let mut leased_weights: HashMap<u32, B::Weight> = HashMap::with_capacity(unique_ids.len());
        let mut leased_order: Vec<u32> = Vec::with_capacity(unique_ids.len());

        // Helper closure to cleanly release any partial leases if a later error occurs.
        let rollback_partial = |leased: &[u32]| {
            for &id in leased {
                self.release_owner(id);
            }
        };

        // Step 1: Fast-path cache hits in `ResidentCache<B>` (handles Resident,
        // pinned Hybrid weights, LRU hits, and already-instantiated Mapped views).
        let mut missing_after_cache = Vec::new();
        {
            let mut cache = self.cache.lock().map_err(|_| {
                ModelError::InvalidModel("resident weight cache lock poisoned".into())
            })?;
            let mut budget =
                self.core.state.lock().map_err(|_| {
                    ModelError::InvalidModel("residency budget lock poisoned".into())
                })?;
            for &owner_id in &unique_ids {
                let spec = &self.core.plan.owners[&owner_id];
                let is_expert = spec.role_category.is_expert();
                budget.acquisitions = budget.acquisitions.saturating_add(1);
                budget.requested_weight_bytes =
                    budget.requested_weight_bytes.saturating_add(spec.byte_len);
                if is_expert {
                    budget.expert_acquisitions = budget.expert_acquisitions.saturating_add(1);
                }

                let next_seq = cache.touch_seq.wrapping_add(1);
                if let Some(entry) = cache.entries.get_mut(&owner_id) {
                    let was_inactive = entry.active_leases == 0;
                    entry.active_leases += 1;
                    entry.last_touch_seq = next_seq;
                    let owned_bytes = entry.owned_bytes;
                    let is_pinned = entry.is_pinned;
                    let entry_expert = entry.is_expert;
                    let weight_clone = entry.weight.clone();
                    cache.touch_seq = next_seq;
                    if was_inactive {
                        budget.active_leased_bytes =
                            budget.active_leased_bytes.saturating_add(owned_bytes);
                        if !is_pinned {
                            budget.evictable_cached_bytes =
                                budget.evictable_cached_bytes.saturating_sub(owned_bytes);
                        }
                        if entry_expert {
                            budget.actively_leased_expert_bytes = budget
                                .actively_leased_expert_bytes
                                .saturating_add(owned_bytes);
                            if !is_pinned {
                                budget.evictable_expert_cache_bytes = budget
                                    .evictable_expert_cache_bytes
                                    .saturating_sub(owned_bytes);
                            }
                        }
                    }
                    budget.cache_hits = budget.cache_hits.saturating_add(1);
                    budget.cache_hit_bytes = budget.cache_hit_bytes.saturating_add(spec.byte_len);
                    if is_expert {
                        budget.expert_cache_hits = budget.expert_cache_hits.saturating_add(1);
                        budget.expert_cache_hit_bytes =
                            budget.expert_cache_hit_bytes.saturating_add(spec.byte_len);
                    }
                    budget.update_peaks();
                    leased_weights.insert(owner_id, weight_clone);
                    leased_order.push(owner_id);
                } else {
                    missing_after_cache.push(owner_id);
                }
            }
        }

        if missing_after_cache.is_empty() {
            return Ok(WeightGroupLease {
                weights: leased_weights,
                leased_owners: leased_order,
                manager: Arc::clone(self),
            });
        }

        // Step 2: Mapped zero-copy fast path (`Mapped` policy).
        if self.core.selected_policy == WeightResidencyPolicy::Mapped {
            let t_fg = Instant::now();
            for &owner_id in &missing_after_cache {
                let spec = &self.core.plan.owners[&owner_id];
                let view = match self.core.source.mapped_tensor_view(owner_id) {
                    Ok(Some(v)) => v,
                    Ok(None) => {
                        rollback_partial(&leased_order);
                        return Err(ModelError::InvalidModel(format!(
                            "mapped source returned no view for owner {owner_id}"
                        )));
                    }
                    Err(err) => {
                        rollback_partial(&leased_order);
                        if is_fatal_format_error(&err) {
                            self.core.invalidate_session(err.to_string());
                        }
                        return Err(err.into());
                    }
                };
                let Some(shared) = SharedWeightBytes::from_shared_range(view.backing, view.range)
                else {
                    rollback_partial(&leased_order);
                    let msg = format!("validated mapped range out of bounds for owner {owner_id}");
                    self.core.invalidate_session(msg.clone());
                    return Err(ModelError::InvalidModel(msg));
                };
                let weight =
                    match backend.upload_shared_weight(spec.encoding, spec.shape.clone(), shared) {
                        Ok(w) => w,
                        Err(err) => {
                            rollback_partial(&leased_order);
                            return Err(err.into());
                        }
                    };
                let mut cache = self.cache.lock().map_err(|_| {
                    ModelError::InvalidModel("resident weight cache lock poisoned".into())
                })?;
                let mut budget = self.core.state.lock().map_err(|_| {
                    ModelError::InvalidModel("residency budget lock poisoned".into())
                })?;
                cache.touch_seq = cache.touch_seq.wrapping_add(1);
                let seq = cache.touch_seq;
                let is_expert = spec.role_category.is_expert();
                cache.entries.insert(
                    owner_id,
                    ResidentEntry {
                        weight: weight.clone(),
                        owned_bytes: 0,
                        is_pinned: true,
                        is_expert,
                        active_leases: 1,
                        last_touch_seq: seq,
                    },
                );
                budget.resident_owner_ids.insert(owner_id);
                budget.cache_misses = budget.cache_misses.saturating_add(1);
                budget.cache_miss_bytes = budget.cache_miss_bytes.saturating_add(spec.byte_len);
                if is_expert {
                    budget.expert_cache_misses = budget.expert_cache_misses.saturating_add(1);
                    budget.expert_cache_miss_bytes =
                        budget.expert_cache_miss_bytes.saturating_add(spec.byte_len);
                }
                leased_weights.insert(owner_id, weight);
                leased_order.push(owner_id);
            }
            if let Ok(mut budget) = self.core.state.lock() {
                budget.foreground_load_ns = budget
                    .foreground_load_ns
                    .saturating_add(t_fg.elapsed().as_nanos() as u64);
            }
            return Ok(WeightGroupLease {
                weights: leased_weights,
                leased_owners: leased_order,
                manager: Arc::clone(self),
            });
        }

        // Step 3: Check asynchronous prefetch waiters / staged buffers before
        // issuing synchronous foreground reads (zero duplicate I/O).
        let mut sync_missing = Vec::new();
        for &owner_id in &missing_after_cache {
            let waiter = {
                let budget = self.core.state.lock().map_err(|_| {
                    ModelError::InvalidModel("residency budget lock poisoned".into())
                })?;
                budget.in_flight_prefetch.get(&owner_id).cloned()
            };
            let mut wait_ns = 0u64;
            let owner_is_expert = self.core.plan.owners[&owner_id].role_category.is_expert();
            if let Some(waiter) = waiter {
                let t_wait = Instant::now();
                let outcome = waiter.wait();
                wait_ns = t_wait.elapsed().as_nanos() as u64;
                if let Ok(mut budget) = self.core.state.lock() {
                    budget.prefetch_wait_ns = budget.prefetch_wait_ns.saturating_add(wait_ns);
                    if owner_is_expert {
                        budget.expert_prefetch_wait_ns =
                            budget.expert_prefetch_wait_ns.saturating_add(wait_ns);
                    }
                }
                if let PrefetchOutcome::Failed { message, fatal } = outcome {
                    if let Ok(mut budget) = self.core.state.lock() {
                        budget.failed_prefetch.clear();
                    }
                    rollback_partial(&leased_order);
                    if fatal {
                        self.core.invalidate_session(message.clone());
                    }
                    return Err(ModelError::Backend(BackendError::Execution {
                        op: "weight_prefetch",
                        message,
                    }));
                }
            }

            // Propagate any background prefetch failure that completed before
            // foreground entered `acquire_owners`.
            let prior_prefetch_err = {
                let mut budget = self.core.state.lock().map_err(|_| {
                    ModelError::InvalidModel("residency budget lock poisoned".into())
                })?;
                let err = budget.failed_prefetch.remove(&owner_id);
                if err.is_some() {
                    budget.failed_prefetch.clear();
                }
                err
            };
            if let Some((message, fatal)) = prior_prefetch_err {
                rollback_partial(&leased_order);
                if fatal {
                    self.core.invalidate_session(message.clone());
                }
                return Err(ModelError::Backend(BackendError::Execution {
                    op: "weight_prefetch",
                    message,
                }));
            }

            // Try to claim completed prefetched bytes for `owner_id`.
            let staged_hit = {
                let mut budget = self.core.state.lock().map_err(|_| {
                    ModelError::InvalidModel("residency budget lock poisoned".into())
                })?;
                if let Some(entry) = budget.staged.remove(&owner_id) {
                    if let Some(pos) = budget.staged_order.iter().position(|&x| x == owner_id) {
                        budget.staged_order.remove(pos);
                    }
                    // Transfer prefetched_bytes -> in_flight_reserved_bytes atomically.
                    budget.prefetched_bytes =
                        budget.prefetched_bytes.saturating_sub(entry.byte_len);
                    if entry.is_expert {
                        budget.prefetched_expert_bytes = budget
                            .prefetched_expert_bytes
                            .saturating_sub(entry.byte_len);
                        budget.expert_cache_misses = budget.expert_cache_misses.saturating_add(1);
                        budget.expert_cache_miss_bytes = budget
                            .expert_cache_miss_bytes
                            .saturating_add(entry.byte_len);
                    }
                    budget.in_flight_reserved_bytes = budget
                        .in_flight_reserved_bytes
                        .saturating_add(entry.byte_len);
                    budget.prefetch_hits = budget.prefetch_hits.saturating_add(1);
                    budget.overlapped_io_ns = budget
                        .overlapped_io_ns
                        .saturating_add(entry.io_ns.saturating_sub(wait_ns));
                    budget.cache_misses = budget.cache_misses.saturating_add(1);
                    budget.cache_miss_bytes =
                        budget.cache_miss_bytes.saturating_add(entry.byte_len);
                    budget.update_peaks();
                    Some((
                        entry.bytes,
                        InFlightReservation {
                            core: Arc::clone(&self.core),
                            bytes: entry.byte_len,
                        },
                    ))
                } else {
                    None
                }
            };

            if let Some((raw_bytes, reservation)) = staged_hit {
                let spec = &self.core.plan.owners[&owner_id];
                let t_up = Instant::now();
                let weight =
                    match backend.upload_weight(spec.encoding, spec.shape.clone(), raw_bytes) {
                        Ok(w) => w,
                        Err(err) => {
                            drop(reservation);
                            rollback_partial(&leased_order);
                            return Err(err.into());
                        }
                    };
                let up_ns = t_up.elapsed().as_nanos() as u64;
                self.commit_loaded_owner(
                    owner_id,
                    spec.byte_len,
                    spec.role_category.is_expert(),
                    up_ns,
                    weight.clone(),
                    reservation,
                )?;
                leased_weights.insert(owner_id, weight);
                leased_order.push(owner_id);
            } else {
                sync_missing.push(owner_id);
            }
        }

        if sync_missing.is_empty() {
            return Ok(WeightGroupLease {
                weights: leased_weights,
                leased_owners: leased_order,
                manager: Arc::clone(self),
            });
        }

        // Step 4: Synchronous foreground group load for remaining missing owners
        // (reserving combined budget upfront with deterministic LRU eviction).
        let t_fg = Instant::now();
        let sync_total_bytes: u64 = sync_missing
            .iter()
            .try_fold(0u64, |acc, id| {
                acc.checked_add(self.core.plan.owners[id].byte_len)
            })
            .ok_or_else(|| ModelError::InvalidModel("group byte count overflow".into()))?;

        let keep_set: BTreeSet<u32> = unique_ids.iter().copied().collect();
        let reservation = match self.reserve_foreground_bytes(
            sync_total_bytes,
            &keep_set,
            "synchronous weight group acquisition",
        ) {
            Ok(res) => res,
            Err(err) => {
                rollback_partial(&leased_order);
                return Err(err);
            }
        };

        // Fallibly allocate exact buffers for every missing owner in the group.
        let mut buffers: Vec<(u32, Vec<u8>)> = Vec::with_capacity(sync_missing.len());
        for &owner_id in &sync_missing {
            let spec = &self.core.plan.owners[&owner_id];
            let len = usize::try_from(spec.byte_len).map_err(|_| {
                rollback_partial(&leased_order);
                ModelError::InvalidModel("tensor byte length exceeds usize".into())
            })?;
            let mut buf = Vec::new();
            if buf.try_reserve_exact(len).is_err() {
                drop(buffers);
                drop(reservation);
                rollback_partial(&leased_order);
                return Err(ModelError::Backend(BackendError::ResourceLimit(format!(
                    "failed to allocate {len} bytes for weight owner {:?}",
                    spec.name
                ))));
            }
            buf.resize(len, 0);
            buffers.push((owner_id, buf));
        }

        // Read all missing owners in one ascending physical-offset pass.
        let mut reqs: Vec<(u32, &mut [u8])> = buffers
            .iter_mut()
            .map(|(id, buf)| (*id, buf.as_mut_slice()))
            .collect();
        let io_stats = match self
            .core
            .source
            .read_owner_group_into(&mut reqs, self.core.io_buffer_bytes)
        {
            Ok(s) => s,
            Err(err) => {
                drop(reqs);
                drop(buffers);
                drop(reservation);
                rollback_partial(&leased_order);
                if is_fatal_format_error(&err) {
                    self.core.invalidate_session(err.to_string());
                }
                return Err(err.into());
            }
        };
        drop(reqs);

        // Upload every read owner to the backend.
        let mut uploaded: Vec<(u32, u64, B::Weight)> = Vec::with_capacity(buffers.len());
        for (owner_id, raw_bytes) in buffers {
            let spec = &self.core.plan.owners[&owner_id];
            match backend.upload_weight(spec.encoding, spec.shape.clone(), raw_bytes) {
                Ok(weight) => uploaded.push((owner_id, spec.byte_len, weight)),
                Err(err) => {
                    drop(uploaded);
                    drop(reservation);
                    rollback_partial(&leased_order);
                    return Err(err.into());
                }
            }
        }

        // Atomically commit the entire loaded group into `ResidentCache<B>` and
        // update all accounting counters.
        let fg_ns = t_fg.elapsed().as_nanos() as u64;
        {
            let mut cache = self.cache.lock().map_err(|_| {
                ModelError::InvalidModel("resident weight cache lock poisoned".into())
            })?;
            let mut budget =
                self.core.state.lock().map_err(|_| {
                    ModelError::InvalidModel("residency budget lock poisoned".into())
                })?;
            let committed = reservation.commit();
            budget.in_flight_reserved_bytes =
                budget.in_flight_reserved_bytes.saturating_sub(committed);
            budget.user_space_bytes_read = budget
                .user_space_bytes_read
                .saturating_add(io_stats.source_bytes_read);
            budget.io_read_ops = budget.io_read_ops.saturating_add(io_stats.read_ops);
            budget.coalesced_read_runs = budget
                .coalesced_read_runs
                .saturating_add(io_stats.coalesced_runs);
            budget.peak_io_buffer_bytes = budget
                .peak_io_buffer_bytes
                .max(io_stats.peak_temp_buffer_bytes);
            budget.foreground_load_ns = budget.foreground_load_ns.saturating_add(fg_ns);
            let any_expert = uploaded
                .iter()
                .any(|(id, _, _)| self.core.plan.owners[id].role_category.is_expert());
            if any_expert {
                budget.expert_acquisition_ns = budget.expert_acquisition_ns.saturating_add(fg_ns);
            }
            if self.core.effective_prefetch_depth > 0 {
                budget.prefetch_misses =
                    budget.prefetch_misses.saturating_add(uploaded.len() as u64);
            }
            for (owner_id, byte_len, weight) in uploaded {
                let is_expert = self.core.plan.owners[&owner_id].role_category.is_expert();
                cache.touch_seq = cache.touch_seq.wrapping_add(1);
                let seq = cache.touch_seq;
                cache.entries.insert(
                    owner_id,
                    ResidentEntry {
                        weight: weight.clone(),
                        owned_bytes: byte_len,
                        is_pinned: false,
                        is_expert,
                        active_leases: 1,
                        last_touch_seq: seq,
                    },
                );
                budget.resident_owner_ids.insert(owner_id);
                budget.backend_owned_weight_bytes =
                    budget.backend_owned_weight_bytes.saturating_add(byte_len);
                budget.active_leased_bytes = budget.active_leased_bytes.saturating_add(byte_len);
                budget.cache_misses = budget.cache_misses.saturating_add(1);
                budget.cache_miss_bytes = budget.cache_miss_bytes.saturating_add(byte_len);
                if is_expert {
                    budget.currently_resident_expert_bytes = budget
                        .currently_resident_expert_bytes
                        .saturating_add(byte_len);
                    budget.actively_leased_expert_bytes =
                        budget.actively_leased_expert_bytes.saturating_add(byte_len);
                    budget.expert_cache_misses = budget.expert_cache_misses.saturating_add(1);
                    budget.expert_cache_miss_bytes =
                        budget.expert_cache_miss_bytes.saturating_add(byte_len);
                    budget.expert_storage_bytes_read =
                        budget.expert_storage_bytes_read.saturating_add(byte_len);
                }
                leased_weights.insert(owner_id, weight);
                leased_order.push(owner_id);
            }
            budget.update_peaks();
        }

        Ok(WeightGroupLease {
            weights: leased_weights,
            leased_owners: leased_order,
            manager: Arc::clone(self),
        })
    }

    /// Acquire a single-layer entry group lease in ascending physical offset order
    /// (full layer for dense decoders; shared attention + router ONLY for MoE layers).
    pub fn acquire_layer(
        self: &Arc<Self>,
        layer: &LayerRoleOwners,
        backend: &B,
    ) -> Result<WeightGroupLease<B>> {
        self.acquire_owners(layer.stage_entry_owners(), backend)
    }

    /// Execute a validated tensor-range embedding lookup without loading the
    /// complete `[vocab_size, hidden_size]` embedding matrix when non-resident.
    ///
    /// Deduplicates and sorts requested token IDs, coalesces adjacent rows,
    /// reserves the tiny exact row-buffer bytes in the weight budget, executes
    /// the standard `Backend::embedding_lookup` on the compact mini-table, and
    /// releases the transient lease immediately on drop.
    pub fn embedding_lookup_ranged(
        self: &Arc<Self>,
        token_ids: &[u32],
        backend: &B,
    ) -> Result<B::Tensor> {
        self.core.check_session_valid()?;
        let emb_owner_id = self.core.plan.token_embedding;

        // If already resident/pinned or in Mapped mode, use the direct handle!
        if self.is_owner_resident(emb_owner_id)
            || !self.core.range_embedding_enabled
            || self.core.selected_policy == WeightResidencyPolicy::Mapped
        {
            let lease = self.acquire_owner(emb_owner_id, backend)?;
            return Ok(backend.embedding_lookup(lease.weight(), token_ids)?);
        }

        let spec = self.core.plan.owner(emb_owner_id)?;
        let [vocab_size, hidden_size] = spec.shape.as_slice() else {
            return Err(ModelError::InvalidModel(format!(
                "embedding table shape {:?} is not rank-2",
                spec.shape
            )));
        };
        let (vocab_size, hidden_size) = (*vocab_size, *hidden_size);
        for &tid in token_ids {
            if (tid as usize) >= vocab_size {
                return Err(BackendError::TokenOutOfBounds {
                    token_id: tid,
                    vocab_size,
                }
                .into());
            }
        }
        if token_ids.is_empty() {
            return Err(ModelError::InvalidInput(
                "token_ids must contain at least one token".into(),
            ));
        }

        let t_fg = Instant::now();
        let row_bytes_u64 = spec.row_bytes()?;
        let row_bytes = usize::try_from(row_bytes_u64).map_err(|_| {
            ModelError::InvalidModel("embedding row byte stride exceeds usize".into())
        })?;

        // Sort & deduplicate requested row IDs so adjacent rows coalesce into
        // single range reads and repeated tokens are read only once.
        let mut unique_tokens: Vec<u32> = token_ids.to_vec();
        unique_tokens.sort_unstable();
        unique_tokens.dedup();

        let table_bytes_u64 = (unique_tokens.len() as u64)
            .checked_mul(row_bytes_u64)
            .ok_or_else(|| {
                ModelError::InvalidModel("ranged embedding table size overflow".into())
            })?;
        let table_bytes = usize::try_from(table_bytes_u64).map_err(|_| {
            ModelError::InvalidModel("ranged embedding table size exceeds usize".into())
        })?;

        let keep = BTreeSet::new();
        let reservation = self.reserve_foreground_bytes(
            table_bytes_u64,
            &keep,
            "ranged embedding lookup buffer",
        )?;

        let mut buf = Vec::new();
        if buf.try_reserve_exact(table_bytes).is_err() {
            drop(reservation);
            return Err(ModelError::Backend(BackendError::ResourceLimit(format!(
                "failed to allocate {table_bytes} bytes for ranged embedding lookup"
            ))));
        }
        buf.resize(table_bytes, 0);

        // Coalesce contiguous token-ID runs into single `read_tensor_range_into` calls.
        let mut read_ops = 0u64;
        let mut i = 0usize;
        while i < unique_tokens.len() {
            let start_tok = unique_tokens[i] as u64;
            let mut end_idx = i + 1;
            while end_idx < unique_tokens.len()
                && (unique_tokens[end_idx] as u64) == start_tok + ((end_idx - i) as u64)
            {
                end_idx += 1;
            }
            let run_rows = (end_idx - i) as u64;
            let rel_start = start_tok
                .checked_mul(row_bytes_u64)
                .ok_or_else(|| ModelError::InvalidModel("embedding row offset overflow".into()))?;
            let run_bytes = run_rows
                .checked_mul(row_bytes_u64)
                .ok_or_else(|| ModelError::InvalidModel("embedding run length overflow".into()))?;
            let rel_end = rel_start
                .checked_add(run_bytes)
                .ok_or_else(|| ModelError::InvalidModel("embedding range end overflow".into()))?;
            let dst_start = i * row_bytes;
            let dst_end = end_idx * row_bytes;
            if let Err(err) = self.core.source.read_tensor_range_into(
                emb_owner_id,
                rel_start..rel_end,
                &mut buf[dst_start..dst_end],
            ) {
                drop(buf);
                drop(reservation);
                if is_fatal_format_error(&err) {
                    self.core.invalidate_session(err.to_string());
                }
                return Err(err.into());
            }
            read_ops += 1;
            i = end_idx;
        }

        let mini_weight =
            match backend.upload_weight(spec.encoding, vec![unique_tokens.len(), hidden_size], buf)
            {
                Ok(w) => w,
                Err(err) => {
                    drop(reservation);
                    return Err(err.into());
                }
            };

        let fg_ns = t_fg.elapsed().as_nanos() as u64;
        let lease = self.commit_transient_weight(
            mini_weight,
            table_bytes_u64,
            reservation,
            table_bytes_u64,
            read_ops,
            fg_ns,
        )?;

        // Remap original `token_ids` to `0..unique_tokens.len()` and execute
        // the exact backend embedding kernel.
        let mut remapped = Vec::with_capacity(token_ids.len());
        for &tid in token_ids {
            let local_idx = unique_tokens
                .binary_search(&tid)
                .expect("token_id present in deduplicated sorted list");
            remapped.push(local_idx as u32);
        }
        let result = backend.embedding_lookup(lease.weight(), &remapped)?;
        drop(lease);
        Ok(result)
    }

    /// Execute vocabulary output projection (`normed * output.weight^T`), either
    /// using the full `output.weight` handle or streaming contiguous
    /// 64-row-aligned output tiles when `output.weight` is non-resident and
    /// exceeds the configured weight budget (or tiling is explicitly forced).
    ///
    /// Returns exact `[m * vocab_size]` FP32 logits in row-major `[m, vocab_size]`
    /// order with identical per-row numerical accumulation.
    pub fn project_vocab_logits(
        self: &Arc<Self>,
        normed: &B::Tensor,
        backend: &B,
    ) -> Result<Vec<f32>> {
        self.core.check_session_valid()?;
        let out_owner_id = self.core.plan.output_weight;

        // Fast path: full `output.weight` handle (resident, pinned, mapped, or fits in budget).
        if !self.core.tiled_vocab_active
            || self.is_owner_resident(out_owner_id)
            || self.core.selected_policy == WeightResidencyPolicy::Mapped
        {
            let lease = self.acquire_owner(out_owner_id, backend)?;
            let logits = backend.linear(normed, lease.weight(), None)?;
            return Ok(backend.tensor_to_f32_vec(&logits)?);
        }

        let spec = self.core.plan.owner(out_owner_id)?;
        let [vocab_size, hidden_size] = spec.shape.as_slice() else {
            return Err(ModelError::InvalidModel(format!(
                "output weight shape {:?} is not rank-2",
                spec.shape
            )));
        };
        let (vocab_size, hidden_size) = (*vocab_size, *hidden_size);
        let [m, k] = backend.tensor_shape(normed) else {
            return Err(BackendError::ShapeMismatch {
                op: "project_vocab_logits",
                message: format!(
                    "expected rank-2 input [m, hidden], got {:?}",
                    backend.tensor_shape(normed)
                ),
            }
            .into());
        };
        let (m, k) = (*m, *k);
        if k != hidden_size {
            return Err(BackendError::ShapeMismatch {
                op: "project_vocab_logits",
                message: format!(
                    "input width {k} does not match output weight width {hidden_size}"
                ),
            }
            .into());
        }

        let row_bytes_u64 = spec.row_bytes()?;
        let tile_rows_max = self.core.vocab_tile_rows.max(1).min(vocab_size);
        let total_logits = m.checked_mul(vocab_size).ok_or_else(|| {
            ModelError::InvalidModel("output logits element count overflow".into())
        })?;
        let mut all_logits = Vec::new();
        all_logits.try_reserve_exact(total_logits).map_err(|_| {
            ModelError::Backend(BackendError::ResourceLimit(format!(
                "failed to allocate {} bytes for vocabulary logits",
                total_logits.saturating_mul(4)
            )))
        })?;
        all_logits.resize(total_logits, 0.0f32);

        let keep = BTreeSet::new();
        let mut row_start = 0usize;
        while row_start < vocab_size {
            let rows = (vocab_size - row_start).min(tile_rows_max);
            let rel_start = (row_start as u64)
                .checked_mul(row_bytes_u64)
                .ok_or_else(|| ModelError::InvalidModel("vocab tile offset overflow".into()))?;
            let tile_bytes_u64 = (rows as u64)
                .checked_mul(row_bytes_u64)
                .ok_or_else(|| ModelError::InvalidModel("vocab tile byte size overflow".into()))?;
            let rel_end = rel_start
                .checked_add(tile_bytes_u64)
                .ok_or_else(|| ModelError::InvalidModel("vocab tile range end overflow".into()))?;
            let tile_bytes = usize::try_from(tile_bytes_u64).map_err(|_| {
                ModelError::InvalidModel("vocab tile byte size exceeds usize".into())
            })?;

            let t_fg = Instant::now();
            let reservation = self.reserve_foreground_bytes(
                tile_bytes_u64,
                &keep,
                "tiled vocabulary projection chunk",
            )?;
            let mut tile_buf = Vec::new();
            if tile_buf.try_reserve_exact(tile_bytes).is_err() {
                drop(reservation);
                return Err(ModelError::Backend(BackendError::ResourceLimit(format!(
                    "failed to allocate {tile_bytes} bytes for vocabulary output tile"
                ))));
            }
            tile_buf.resize(tile_bytes, 0);
            if let Err(err) = self.core.source.read_tensor_range_into(
                out_owner_id,
                rel_start..rel_end,
                &mut tile_buf,
            ) {
                drop(tile_buf);
                drop(reservation);
                if is_fatal_format_error(&err) {
                    self.core.invalidate_session(err.to_string());
                }
                return Err(err.into());
            }
            let tile_weight =
                match backend.upload_weight(spec.encoding, vec![rows, hidden_size], tile_buf) {
                    Ok(w) => w,
                    Err(err) => {
                        drop(reservation);
                        return Err(err.into());
                    }
                };
            let fg_ns = t_fg.elapsed().as_nanos() as u64;
            let lease = self.commit_transient_weight(
                tile_weight,
                tile_bytes_u64,
                reservation,
                tile_bytes_u64,
                1,
                fg_ns,
            )?;

            let tile_logits_tensor = backend.linear(normed, lease.weight(), None)?;
            let tile_logits = backend.tensor_to_f32_vec(&tile_logits_tensor)?;
            drop(tile_logits_tensor);
            drop(lease);

            if m == 1 {
                all_logits[row_start..row_start + rows].copy_from_slice(&tile_logits);
            } else {
                for tok in 0..m {
                    let src = &tile_logits[tok * rows..(tok + 1) * rows];
                    let dst = &mut all_logits
                        [tok * vocab_size + row_start..tok * vocab_size + row_start + rows];
                    dst.copy_from_slice(src);
                }
            }
            row_start += rows;
        }

        Ok(all_logits)
    }

    /// Current complete residency statistics and memory accounting snapshot.
    pub fn stats(&self) -> ResidencyStats {
        let guard = self.core.state.lock().ok();
        let g = guard.as_deref();
        ResidencyStats {
            requested_policy: self.core.requested_policy,
            selected_policy: self.core.selected_policy,
            hybrid_cache_policy: self.core.hybrid_cache_policy,
            source_kind: self.core.source.model_identity().backing_kind,
            layer_granularity: self.core.layer_granularity,
            range_embedding_enabled: self.core.range_embedding_enabled,
            tiled_vocab_active: self.core.tiled_vocab_active,
            vocab_tile_rows: self.core.vocab_tile_rows,
            requested_prefetch_depth: self.core.requested_prefetch_depth,
            effective_prefetch_depth: self.core.effective_prefetch_depth,

            total_model_weight_bytes: self.core.plan.total_unique_weight_bytes,
            total_logical_weight_bytes: self.core.plan.total_logical_weight_bytes,
            shared_model_weight_bytes: self.core.plan.shared_model_weight_bytes,
            router_weight_bytes: self.core.plan.router_weight_bytes,
            total_expert_weight_bytes: self.core.plan.total_expert_weight_bytes,
            minimum_feasible_budget_bytes: self.core.minimum_feasible_budget_bytes,
            configured_budget_bytes: self.core.configured_budget_bytes,

            permanently_resident_bytes: g.map_or(0, |s| s.permanently_resident_bytes),
            pinned_owner_count: g.map_or(0, |s| s.pinned_owner_count),
            pinned_layer_count: g.map_or(0, |s| s.pinned_layer_count),
            active_leased_bytes: g.map_or(0, |s| {
                s.active_leased_bytes
                    .saturating_add(s.transient_active_bytes)
            }),
            prefetched_bytes: g.map_or(0, |s| s.prefetched_bytes),
            evictable_cached_bytes: g.map_or(0, |s| s.evictable_cached_bytes),
            in_flight_reserved_bytes: g.map_or(0, |s| s.in_flight_reserved_bytes),
            temporary_io_buffer_bytes: g.map_or(0, |s| s.temporary_io_buffer_bytes),
            backend_owned_weight_bytes: g.map_or(0, |s| {
                s.backend_owned_weight_bytes
                    .saturating_add(s.transient_active_bytes)
            }),
            mapped_virtual_bytes: self.core.mapped_virtual_bytes,

            currently_resident_expert_bytes: g.map_or(0, |s| s.currently_resident_expert_bytes),
            actively_leased_expert_bytes: g.map_or(0, |s| s.actively_leased_expert_bytes),
            prefetched_expert_bytes: g.map_or(0, |s| s.prefetched_expert_bytes),
            evictable_expert_cache_bytes: g.map_or(0, |s| s.evictable_expert_cache_bytes),
            peak_resident_expert_bytes: g.map_or(0, |s| s.peak_resident_expert_bytes),

            peak_explicitly_resident_bytes: g.map_or(0, |s| s.peak_explicitly_resident_bytes),
            peak_active_lease_bytes: g.map_or(0, |s| s.peak_active_lease_bytes),
            peak_in_flight_bytes: g.map_or(0, |s| s.peak_in_flight_bytes),
            peak_io_buffer_bytes: g.map_or(0, |s| s.peak_io_buffer_bytes),

            acquisitions: g.map_or(0, |s| s.acquisitions),
            cache_hits: g.map_or(0, |s| s.cache_hits),
            cache_hit_bytes: g.map_or(0, |s| s.cache_hit_bytes),
            cache_misses: g.map_or(0, |s| s.cache_misses),
            cache_miss_bytes: g.map_or(0, |s| s.cache_miss_bytes),
            evictions: g.map_or(0, |s| s.evictions),
            evicted_bytes: g.map_or(0, |s| s.evicted_bytes),
            requested_weight_bytes: g.map_or(0, |s| s.requested_weight_bytes),
            user_space_bytes_read: g.map_or(0, |s| s.user_space_bytes_read),
            io_read_ops: g.map_or(0, |s| s.io_read_ops),
            coalesced_read_runs: g.map_or(0, |s| s.coalesced_read_runs),

            expert_acquisitions: g.map_or(0, |s| s.expert_acquisitions),
            expert_cache_hits: g.map_or(0, |s| s.expert_cache_hits),
            expert_cache_hit_bytes: g.map_or(0, |s| s.expert_cache_hit_bytes),
            expert_cache_misses: g.map_or(0, |s| s.expert_cache_misses),
            expert_cache_miss_bytes: g.map_or(0, |s| s.expert_cache_miss_bytes),
            expert_evictions: g.map_or(0, |s| s.expert_evictions),
            expert_evicted_bytes: g.map_or(0, |s| s.expert_evicted_bytes),
            expert_storage_bytes_read: g.map_or(0, |s| s.expert_storage_bytes_read),
            expert_acquisition_ns: g.map_or(0, |s| s.expert_acquisition_ns),
            expert_prefetch_wait_ns: g.map_or(0, |s| s.expert_prefetch_wait_ns),

            prefetch_requests_scheduled: g.map_or(0, |s| s.prefetch_requests_scheduled),
            prefetch_requests_completed: g.map_or(0, |s| s.prefetch_requests_completed),
            prefetch_hits: g.map_or(0, |s| s.prefetch_hits),
            prefetch_misses: g.map_or(0, |s| s.prefetch_misses),
            prefetch_cancelled: g.map_or(0, |s| s.prefetch_cancelled),
            prefetch_wasted_bytes: g.map_or(0, |s| s.prefetch_wasted_bytes),
            prefetch_max_queue_depth: g.map_or(0, |s| s.prefetch_max_queue_depth),

            foreground_load_ns: g.map_or(0, |s| s.foreground_load_ns),
            prefetch_wait_ns: g.map_or(0, |s| s.prefetch_wait_ns),
            background_io_ns: g.map_or(0, |s| s.background_io_ns),
            overlapped_io_ns: g.map_or(0, |s| s.overlapped_io_ns),

            open_timings: self.core.source.open_timings(),
            model_prepare_ns: self.core.model_prepare_ns,
        }
    }

    /// Reset cumulative per-run I/O, hit/miss, eviction, and prefetch counters
    /// while preserving live residency balances (useful for benchmark warmup).
    pub fn reset_runtime_counters(&self) {
        if let Ok(mut guard) = self.core.state.lock() {
            guard.acquisitions = 0;
            guard.cache_hits = 0;
            guard.cache_hit_bytes = 0;
            guard.cache_misses = 0;
            guard.cache_miss_bytes = 0;
            guard.evictions = 0;
            guard.evicted_bytes = 0;
            guard.requested_weight_bytes = 0;
            guard.user_space_bytes_read = 0;
            guard.io_read_ops = 0;
            guard.coalesced_read_runs = 0;
            guard.expert_acquisitions = 0;
            guard.expert_cache_hits = 0;
            guard.expert_cache_hit_bytes = 0;
            guard.expert_cache_misses = 0;
            guard.expert_cache_miss_bytes = 0;
            guard.expert_evictions = 0;
            guard.expert_evicted_bytes = 0;
            guard.expert_storage_bytes_read = 0;
            guard.expert_acquisition_ns = 0;
            guard.expert_prefetch_wait_ns = 0;
            guard.peak_resident_expert_bytes = guard
                .currently_resident_expert_bytes
                .saturating_add(guard.prefetched_expert_bytes);
            guard.prefetch_requests_scheduled = 0;
            guard.prefetch_requests_completed = 0;
            guard.prefetch_hits = 0;
            guard.prefetch_misses = 0;
            guard.prefetch_cancelled = 0;
            guard.prefetch_wasted_bytes = 0;
            guard.prefetch_max_queue_depth = 0;
            guard.foreground_load_ns = 0;
            guard.prefetch_wait_ns = 0;
            guard.background_io_ns = 0;
            guard.overlapped_io_ns = 0;
            guard.peak_explicitly_resident_bytes = guard.total_committed_bytes().unwrap_or(0);
            guard.peak_active_lease_bytes = guard
                .active_leased_bytes
                .saturating_add(guard.transient_active_bytes);
            guard.peak_in_flight_bytes = guard.in_flight_reserved_bytes;
            guard.peak_io_buffer_bytes = guard.temporary_io_buffer_bytes;
        }
    }

    /// Evict all non-pinned, non-leased cached weights (and drop unconsumed
    /// staged prefetch buffers), returning freed bytes.
    pub fn evict_unpinned_idle(&self) -> u64 {
        let mut dropped_weights = Vec::new();
        let mut dropped_staged = Vec::new();
        let mut freed = 0u64;
        if let (Ok(mut cache), Ok(mut budget)) = (self.cache.lock(), self.core.state.lock()) {
            let candidates: Vec<u32> = cache
                .entries
                .iter()
                .filter(|(_, e)| !e.is_pinned && e.active_leases == 0)
                .map(|(&id, _)| id)
                .collect();
            for id in candidates {
                if let Some(entry) = cache.entries.remove(&id) {
                    budget.resident_owner_ids.remove(&id);
                    budget.backend_owned_weight_bytes = budget
                        .backend_owned_weight_bytes
                        .saturating_sub(entry.owned_bytes);
                    budget.evictable_cached_bytes = budget
                        .evictable_cached_bytes
                        .saturating_sub(entry.owned_bytes);
                    budget.evictions = budget.evictions.saturating_add(1);
                    budget.evicted_bytes = budget.evicted_bytes.saturating_add(entry.owned_bytes);
                    if entry.is_expert {
                        budget.currently_resident_expert_bytes = budget
                            .currently_resident_expert_bytes
                            .saturating_sub(entry.owned_bytes);
                        budget.evictable_expert_cache_bytes = budget
                            .evictable_expert_cache_bytes
                            .saturating_sub(entry.owned_bytes);
                        budget.expert_evictions = budget.expert_evictions.saturating_add(1);
                        budget.expert_evicted_bytes = budget
                            .expert_evicted_bytes
                            .saturating_add(entry.owned_bytes);
                    }
                    freed = freed.saturating_add(entry.owned_bytes);
                    dropped_weights.push(entry.weight);
                }
            }
            while let Some(id) = budget.staged_order.pop_front() {
                if let Some(entry) = budget.staged.remove(&id) {
                    budget.prefetched_bytes =
                        budget.prefetched_bytes.saturating_sub(entry.byte_len);
                    if entry.is_expert {
                        budget.prefetched_expert_bytes = budget
                            .prefetched_expert_bytes
                            .saturating_sub(entry.byte_len);
                    }
                    budget.prefetch_wasted_bytes =
                        budget.prefetch_wasted_bytes.saturating_add(entry.byte_len);
                    freed = freed.saturating_add(entry.byte_len);
                    dropped_staged.push(entry.bytes);
                }
            }
        }
        drop(dropped_weights);
        drop(dropped_staged);
        freed
    }

    fn reserve_foreground_bytes(
        &self,
        needed_bytes: u64,
        keep_ids: &BTreeSet<u32>,
        context: &'static str,
    ) -> Result<InFlightReservation> {
        let mut dropped_weights: Vec<B::Weight> = Vec::new();
        let mut dropped_staged: Vec<Vec<u8>> = Vec::new();

        // Loop with waiting on active background prefetch if temporary in-flight
        // prefetch reservations momentarily occupy headroom.
        for _attempt in 0..=8 {
            let wait_targets: Vec<Arc<PrefetchWaiter>>;
            {
                let mut cache = self.cache.lock().map_err(|_| {
                    ModelError::InvalidModel("resident weight cache lock poisoned".into())
                })?;
                let mut budget = self.core.state.lock().map_err(|_| {
                    ModelError::InvalidModel("residency budget lock poisoned".into())
                })?;

                // 1. Evict unconsumed staged prefetch buffers first if needed.
                dropped_staged.extend(budget.evict_staged_for_headroom(
                    self.core.configured_budget_bytes,
                    needed_bytes,
                    keep_ids,
                ));

                // 2. Evict unpinned, unleased cached owners in strict LRU order.
                while budget
                    .total_committed_bytes()
                    .and_then(|c| c.checked_add(needed_bytes))
                    .is_none_or(|t| t > self.core.configured_budget_bytes)
                {
                    let victim = cache
                        .entries
                        .iter()
                        .filter(|(id, e)| {
                            !e.is_pinned && e.active_leases == 0 && !keep_ids.contains(id)
                        })
                        .min_by_key(|(&id, e)| (e.last_touch_seq, id))
                        .map(|(&id, _)| id);
                    let Some(victim_id) = victim else {
                        break;
                    };
                    if let Some(entry) = cache.entries.remove(&victim_id) {
                        budget.resident_owner_ids.remove(&victim_id);
                        budget.backend_owned_weight_bytes = budget
                            .backend_owned_weight_bytes
                            .saturating_sub(entry.owned_bytes);
                        budget.evictable_cached_bytes = budget
                            .evictable_cached_bytes
                            .saturating_sub(entry.owned_bytes);
                        budget.evictions = budget.evictions.saturating_add(1);
                        budget.evicted_bytes =
                            budget.evicted_bytes.saturating_add(entry.owned_bytes);
                        if entry.is_expert {
                            budget.currently_resident_expert_bytes = budget
                                .currently_resident_expert_bytes
                                .saturating_sub(entry.owned_bytes);
                            budget.evictable_expert_cache_bytes = budget
                                .evictable_expert_cache_bytes
                                .saturating_sub(entry.owned_bytes);
                            budget.expert_evictions = budget.expert_evictions.saturating_add(1);
                            budget.expert_evicted_bytes = budget
                                .expert_evicted_bytes
                                .saturating_add(entry.owned_bytes);
                        }
                        dropped_weights.push(entry.weight);
                    }
                }

                let committed = budget.total_committed_bytes().ok_or_else(|| {
                    ModelError::InvalidModel("residency byte accounting overflow".into())
                })?;
                if committed
                    .checked_add(needed_bytes)
                    .is_some_and(|t| t <= self.core.configured_budget_bytes)
                {
                    budget.in_flight_reserved_bytes = budget
                        .in_flight_reserved_bytes
                        .checked_add(needed_bytes)
                        .ok_or_else(|| {
                            ModelError::InvalidModel("in-flight reservation overflow".into())
                        })?;
                    budget.update_peaks();
                    drop(budget);
                    drop(cache);
                    drop(dropped_weights);
                    drop(dropped_staged);
                    return Ok(InFlightReservation {
                        core: Arc::clone(&self.core),
                        bytes: needed_bytes,
                    });
                }

                // If a background prefetch is currently holding in-flight bytes,
                // cancel queued jobs and wait briefly for the active read to settle
                // so its memory can be reclaimed cleanly without exceeding budget.
                if !budget.in_flight_prefetch.is_empty() {
                    budget.cancel_gen = budget.cancel_gen.wrapping_add(1);
                    budget.queue.clear();
                    wait_targets = budget.in_flight_prefetch.values().cloned().collect();
                } else {
                    let configured = self.core.configured_budget_bytes;
                    let pinned = budget.permanently_resident_bytes;
                    let active = budget.active_leased_bytes;
                    drop(budget);
                    drop(cache);
                    drop(dropped_weights);
                    drop(dropped_staged);
                    return Err(ModelError::Backend(BackendError::ResourceLimit(format!(
                        "{context}: cannot reserve {needed_bytes} bytes within weight budget {configured} bytes (committed={committed}, pinned={pinned}, active_leased={active})"
                    ))));
                }
            }
            // Drop evicted handles and wait for in-flight prefetch outside locks.
            dropped_weights.clear();
            dropped_staged.clear();
            for waiter in wait_targets {
                let _ = waiter.wait();
            }
        }

        Err(ModelError::Backend(BackendError::ResourceLimit(format!(
            "{context}: exhausted retries reserving {needed_bytes} bytes within weight budget {} bytes",
            self.core.configured_budget_bytes
        ))))
    }

    fn commit_loaded_owner(
        &self,
        owner_id: u32,
        byte_len: u64,
        is_expert: bool,
        upload_ns: u64,
        weight: B::Weight,
        reservation: InFlightReservation,
    ) -> Result<()> {
        let mut cache = self
            .cache
            .lock()
            .map_err(|_| ModelError::InvalidModel("resident weight cache lock poisoned".into()))?;
        let mut budget = self
            .core
            .state
            .lock()
            .map_err(|_| ModelError::InvalidModel("residency budget lock poisoned".into()))?;
        let committed = reservation.commit();
        budget.in_flight_reserved_bytes = budget.in_flight_reserved_bytes.saturating_sub(committed);
        cache.touch_seq = cache.touch_seq.wrapping_add(1);
        let seq = cache.touch_seq;
        cache.entries.insert(
            owner_id,
            ResidentEntry {
                weight,
                owned_bytes: byte_len,
                is_pinned: false,
                is_expert,
                active_leases: 1,
                last_touch_seq: seq,
            },
        );
        budget.resident_owner_ids.insert(owner_id);
        budget.backend_owned_weight_bytes =
            budget.backend_owned_weight_bytes.saturating_add(byte_len);
        budget.active_leased_bytes = budget.active_leased_bytes.saturating_add(byte_len);
        if is_expert {
            budget.currently_resident_expert_bytes = budget
                .currently_resident_expert_bytes
                .saturating_add(byte_len);
            budget.actively_leased_expert_bytes =
                budget.actively_leased_expert_bytes.saturating_add(byte_len);
            budget.expert_acquisition_ns = budget.expert_acquisition_ns.saturating_add(upload_ns);
        }
        budget.update_peaks();
        Ok(())
    }

    fn commit_transient_weight(
        &self,
        weight: B::Weight,
        byte_len: u64,
        reservation: InFlightReservation,
        bytes_read: u64,
        read_ops: u64,
        fg_ns: u64,
    ) -> Result<TransientWeightLease<B>> {
        let mut budget = self
            .core
            .state
            .lock()
            .map_err(|_| ModelError::InvalidModel("residency budget lock poisoned".into()))?;
        let committed = reservation.commit();
        budget.in_flight_reserved_bytes = budget.in_flight_reserved_bytes.saturating_sub(committed);
        budget.transient_active_bytes = budget.transient_active_bytes.saturating_add(byte_len);
        budget.acquisitions = budget.acquisitions.saturating_add(1);
        budget.requested_weight_bytes = budget.requested_weight_bytes.saturating_add(byte_len);
        budget.cache_misses = budget.cache_misses.saturating_add(1);
        budget.cache_miss_bytes = budget.cache_miss_bytes.saturating_add(byte_len);
        budget.user_space_bytes_read = budget.user_space_bytes_read.saturating_add(bytes_read);
        budget.io_read_ops = budget.io_read_ops.saturating_add(read_ops);
        budget.foreground_load_ns = budget.foreground_load_ns.saturating_add(fg_ns);
        budget.update_peaks();
        Ok(TransientWeightLease {
            weight: Some(weight),
            bytes: byte_len,
            core: Arc::clone(&self.core),
        })
    }

    fn release_owner(&self, owner_id: u32) {
        let mut dropped_weight: Option<B::Weight> = None;
        if let (Ok(mut cache), Ok(mut budget)) = (self.cache.lock(), self.core.state.lock()) {
            let evict_now = match cache.entries.get_mut(&owner_id) {
                Some(entry) => {
                    entry.active_leases = entry.active_leases.saturating_sub(1);
                    if entry.active_leases == 0 {
                        budget.active_leased_bytes =
                            budget.active_leased_bytes.saturating_sub(entry.owned_bytes);
                        if entry.is_expert {
                            budget.actively_leased_expert_bytes = budget
                                .actively_leased_expert_bytes
                                .saturating_sub(entry.owned_bytes);
                        }
                        if entry.is_pinned {
                            false
                        } else {
                            let retain_in_lru = self.core.selected_policy
                                == WeightResidencyPolicy::Hybrid
                                && match self.core.hybrid_cache_policy {
                                    HybridCachePolicy::Lru => true,
                                    HybridCachePolicy::ExpertAware => entry.is_expert,
                                    HybridCachePolicy::StablePinned => false,
                                };
                            if retain_in_lru {
                                budget.evictable_cached_bytes = budget
                                    .evictable_cached_bytes
                                    .saturating_add(entry.owned_bytes);
                                if entry.is_expert {
                                    budget.evictable_expert_cache_bytes = budget
                                        .evictable_expert_cache_bytes
                                        .saturating_add(entry.owned_bytes);
                                }
                                false
                            } else {
                                true
                            }
                        }
                    } else {
                        false
                    }
                }
                None => false,
            };
            if evict_now {
                if let Some(entry) = cache.entries.remove(&owner_id) {
                    budget.resident_owner_ids.remove(&owner_id);
                    budget.backend_owned_weight_bytes = budget
                        .backend_owned_weight_bytes
                        .saturating_sub(entry.owned_bytes);
                    budget.evictions = budget.evictions.saturating_add(1);
                    budget.evicted_bytes = budget.evicted_bytes.saturating_add(entry.owned_bytes);
                    if entry.is_expert {
                        budget.currently_resident_expert_bytes = budget
                            .currently_resident_expert_bytes
                            .saturating_sub(entry.owned_bytes);
                        budget.expert_evictions = budget.expert_evictions.saturating_add(1);
                        budget.expert_evicted_bytes = budget
                            .expert_evicted_bytes
                            .saturating_add(entry.owned_bytes);
                    }
                    dropped_weight = Some(entry.weight);
                }
            }
        }
        // Always drop the weight handle outside the mutex locks.
        drop(dropped_weight);
    }

    /// Inspect pinned owner encodings summary for diagnostics.
    pub fn encoding_summary(&self) -> Vec<(WeightEncoding, usize, u64)> {
        let mut by_enc: BTreeMap<&'static str, (WeightEncoding, usize, u64)> = BTreeMap::new();
        for spec in self.core.plan.owners.values() {
            let entry = by_enc
                .entry(spec.encoding.name())
                .or_insert((spec.encoding, 0, 0));
            entry.1 += 1;
            entry.2 += spec.byte_len;
        }
        by_enc.into_values().collect()
    }
}
