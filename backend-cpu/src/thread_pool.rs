//! Persistent, reusable CPU worker thread pool (`#![forbid(unsafe_code)]`).
//!
//! # Architecture
//!
//! - Spawns `worker_count - 1` persistent OS worker threads once at backend
//!   initialization (`0` OS threads when `worker_count == 1`).
//! - The calling thread always participates as worker `0`, eliminating main-thread
//!   handoff latency and allowing worker `0` to write directly into output slices
//!   without copying.
//! - Each background worker owns a dedicated 64-byte-aligned [`WorkerSlot`] with
//!   private `job_gen` / `done_gen` atomic generation counters to avoid false
//!   sharing and lock contention on the hot path.
//! - Uses a hybrid spin-park wakeup protocol (Dekker `SeqCst` ordering paired
//!   with a `Condvar` for idle sleep): consecutive layers inside a forward pass
//!   dispatch in ~1-3 us without kernel syscalls, while idle pools park at 0% CPU.
//! - Bounded per-worker scratch buffers ([`WorkerScratch`]) are reused across
//!   operations and capped after large one-off calls.
//! - Nested parallelism and concurrent re-entrancy fall back safely to inline
//!   single-threaded execution (zero deadlocks, zero thread oversubscription).
//! - Both `Err(BackendError)` and worker panics (`catch_unwind`) are safely
//!   captured and propagated to the caller without hanging any barrier.
//! - Dropping the pool signals shutdown, wakes all parked workers, and joins
//!   every worker thread cleanly.

use engine_backend::{BackendError, Result};
use engine_cpu_kernels::{packed_panel_stride, GEMM_KC, GEMM_MC};
use std::cell::Cell;
use std::fmt;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Upper safety cap on explicit thread counts to prevent accidental OS resource exhaustion.
pub const MAX_CPU_THREADS: usize = 256;

/// Bounded per-worker retained `out_buf` capacity (`262,144` f32s = `1 MiB`).
/// Covers all standard prefill strips (`mc <= 64`, `n_chunk <= 4096`) and large
/// vocabulary chunks (`49,152 / 2 = 24,576` floats = `96 KiB`) with zero reallocation.
pub const MAX_RETAINED_WORKER_OUT_FLOATS: usize = 262_144;

/// Bounded per-worker retained attention score scratch (`16,384` f32s = `64 KiB`).
pub const MAX_RETAINED_WORKER_SCORES_FLOATS: usize = 16_384;

/// Bounded per-worker `a_pack` activation panel capacity (`GEMM_MC * stride(GEMM_KC)` = `66.0 KiB`).
pub const MAX_RETAINED_WORKER_APACK_FLOATS: usize = GEMM_MC * packed_panel_stride(GEMM_KC);

/// Spin iterations before checking wall-clock idle window.
const WORKER_SPIN_BATCH: u32 = 128;
/// Active spin window for physical-core pools (`worker_count <= physical_cores`).
/// Keeps workers warm between consecutive layers (~50-150 us apart) while
/// parking promptly at 0% CPU when idle.
const WORKER_SPIN_DURATION_PHYS: Duration = Duration::from_micros(200);
/// Shorter spin window when logical threads exceed physical cores (SMT) so
/// idle sibling threads park promptly while letting hardware `PAUSE` yield
/// pipeline resources cleanly without kernel syscall overhead per dispatch.
const WORKER_SPIN_DURATION_SMT: Duration = Duration::from_micros(60);
/// Caller spin window while waiting on worker barrier on physical-core pools.
const CALLER_SPIN_ITERS_PHYS: u32 = 16_384;
/// Caller spin iterations before yielding on SMT-oversubscribed pools.
const CALLER_SPIN_ITERS_SMT: u32 = 4_096;

thread_local! {
    /// Set to `true` while executing inside a thread-pool task so any nested
    /// parallel invocation automatically degrades to inline single-threaded
    /// execution without deadlocking or oversubscribing the pool.
    static IN_WORKER_EXECUTION: Cell<bool> = const { Cell::new(false) };
}

struct InWorkerGuard(bool);

impl InWorkerGuard {
    fn enter() -> Self {
        let prev = IN_WORKER_EXECUTION.with(|flag| {
            let old = flag.get();
            flag.set(true);
            old
        });
        Self(prev)
    }
}

impl Drop for InWorkerGuard {
    fn drop(&mut self) {
        IN_WORKER_EXECUTION.with(|flag| flag.set(self.0));
    }
}

struct PoolBusyGuard<'a>(&'a AtomicBool);

impl Drop for PoolBusyGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// Configurable thread-count selection policy for [`crate::CpuBackend`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ThreadCount {
    /// Physical-core-aware automatic selection (defaults to physical core count).
    #[default]
    Auto,
    /// Explicit total worker count (including calling thread; `1` = single-threaded).
    Fixed(usize),
}

impl ThreadCount {
    pub fn parse_str(s: &str) -> Option<Self> {
        if s.eq_ignore_ascii_case("auto") {
            return Some(Self::Auto);
        }
        let n = s.parse::<usize>().ok()?;
        if n == 0 || n > MAX_CPU_THREADS {
            return None;
        }
        Some(Self::Fixed(n))
    }

    /// Resolve against a physical-core-aware default thread count.
    pub fn resolve(self, auto_default: usize) -> usize {
        match self {
            Self::Auto => auto_default.clamp(1, MAX_CPU_THREADS),
            Self::Fixed(n) => n.clamp(1, MAX_CPU_THREADS),
        }
    }
}

impl fmt::Display for ThreadCount {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Fixed(n) => write!(f, "{n}"),
        }
    }
}

/// Per-worker reusable bounded scratch buffers.
///
/// Each worker owns its own instance in private memory (zero cross-thread
/// sharing during kernel execution) and reuses buffers across model operations.
#[derive(Debug, Default)]
pub struct WorkerScratch {
    /// Conflict-free packed activation panel (`A_pack`, typically `<= 66 KiB`).
    pub a_pack: Vec<f32>,
    /// Private contiguous output tile/chunk buffer for background workers.
    pub out_buf: Vec<f32>,
    /// Recorded `(row_start, row_end, out_buf_offset)` spans completed by this
    /// worker during dynamic tile work-stealing (reused across calls).
    pub tile_spans: Vec<(usize, usize, usize)>,
    /// Recorded `(proj_idx, row_start, row_end, out_buf_offset)` spans completed
    /// during dynamic grouped-projection work-stealing (reused across calls).
    pub grouped_tile_spans: Vec<(usize, usize, usize, usize)>,
    /// Private attention softmax score scratch (`<= 64 KiB` retained).
    pub scores_buf: Vec<f32>,
    /// Optional per-worker attention sub-stage timings `[qk_ns, softmax_ns, pv_ns]`
    /// populated only when profiling is enabled.
    pub attn_stage_ns: [u64; 3],
    /// Peak aggregate capacity bytes ever observed on this worker.
    peak_bytes: u64,
    /// Peak attention score scratch capacity bytes ever observed on this worker.
    peak_attn_scratch_bytes: u64,
}

impl WorkerScratch {
    pub fn new() -> Self {
        Self::default()
    }

    /// Ensure `out_buf` has at least `len` elements without zero-filling already
    /// initialized prefix capacity on every call.
    #[inline]
    pub(crate) fn ensure_out_len(&mut self, len: usize) {
        if self.out_buf.len() < len {
            self.out_buf.resize(len, 0.0f32);
        }
    }

    /// Current allocated capacity across all scratch vectors on this worker.
    pub fn current_capacity_bytes(&self) -> u64 {
        let floats = self.a_pack.capacity() + self.out_buf.capacity() + self.scores_buf.capacity();
        (floats * std::mem::size_of::<f32>()
            + self.tile_spans.capacity() * std::mem::size_of::<(usize, usize, usize)>()
            + self.grouped_tile_spans.capacity()
                * std::mem::size_of::<(usize, usize, usize, usize)>()) as u64
    }

    /// Current attention score scratch capacity bytes on this worker.
    pub fn current_attn_scratch_bytes(&self) -> u64 {
        (self.scores_buf.capacity() * std::mem::size_of::<f32>()) as u64
    }

    /// Peak capacity bytes ever reached on this worker.
    pub fn peak_bytes(&self) -> u64 {
        self.peak_bytes.max(self.current_capacity_bytes())
    }

    /// Peak attention score scratch bytes ever reached on this worker.
    pub fn peak_attn_scratch_bytes(&self) -> u64 {
        self.peak_attn_scratch_bytes
            .max(self.current_attn_scratch_bytes())
    }

    pub(crate) fn update_peak(&mut self) -> u64 {
        let cur = self.current_capacity_bytes();
        if cur > self.peak_bytes {
            self.peak_bytes = cur;
        }
        let attn_cur = self.current_attn_scratch_bytes();
        if attn_cur > self.peak_attn_scratch_bytes {
            self.peak_attn_scratch_bytes = attn_cur;
        }
        self.peak_bytes
    }

    /// Enforce strict retention caps after a call completes so one-off large
    /// uncached workloads never pin unbounded scratch memory.
    pub(crate) fn enforce_retention_bounds(&mut self) {
        let _ = self.update_peak();
        if self.out_buf.capacity() > MAX_RETAINED_WORKER_OUT_FLOATS {
            self.out_buf = Vec::new();
        }
        if self.scores_buf.capacity() > MAX_RETAINED_WORKER_SCORES_FLOATS {
            self.scores_buf = Vec::new();
        }
        if self.a_pack.capacity() > MAX_RETAINED_WORKER_APACK_FLOATS * 2 {
            self.a_pack = Vec::new();
        }
    }
}

type WorkerJobFn = dyn Fn(usize, usize, &mut WorkerScratch) -> Result<()> + Send + Sync + 'static;

enum WorkerOutcome {
    Ok,
    Err(BackendError),
    Panicked(String),
}

struct WorkerState {
    job: Option<Arc<WorkerJobFn>>,
    active_workers: usize,
    measure_active: bool,
    last_active_ns: u64,
    outcome: WorkerOutcome,
    scratch: WorkerScratch,
}

impl Default for WorkerState {
    fn default() -> Self {
        Self {
            job: None,
            active_workers: 1,
            measure_active: false,
            last_active_ns: 0,
            outcome: WorkerOutcome::Ok,
            scratch: WorkerScratch::new(),
        }
    }
}

/// Cache-line-isolated per-worker coordination slot (`64`-byte aligned to
/// eliminate false sharing between adjacent workers).
///
/// Combines job handoff, outcome, and per-worker scratch under one uncontended
/// mutex accessed strictly before `job_gen` release and after `done_gen` acquire.
#[repr(align(64))]
struct WorkerSlot {
    job_gen: AtomicU64,
    done_gen: AtomicU64,
    is_parked: AtomicBool,
    scratch_peak_bytes: AtomicU64,
    attn_scratch_peak_bytes: AtomicU64,
    state: Mutex<WorkerState>,
}

impl WorkerSlot {
    fn new() -> Self {
        Self {
            job_gen: AtomicU64::new(0),
            done_gen: AtomicU64::new(0),
            is_parked: AtomicBool::new(false),
            scratch_peak_bytes: AtomicU64::new(0),
            attn_scratch_peak_bytes: AtomicU64::new(0),
            state: Mutex::new(WorkerState::default()),
        }
    }
}

/// Snapshot of runtime thread-pool counters and memory residency.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ThreadPoolStats {
    /// Total worker capacity (including calling thread as worker `0`).
    pub worker_count: usize,
    /// Persistent OS background worker threads (`worker_count - 1`).
    pub background_threads: usize,
    /// Number of parallel multi-worker dispatches executed on this pool.
    pub parallel_dispatches: u64,
    /// Number of inline single-threaded executions (1T mode, below threshold, or nested).
    pub serial_executions: u64,
    /// Sum of peak scratch buffer capacities across worker `0` and all background workers.
    pub peak_worker_scratch_bytes: u64,
    /// Sum of peak attention score scratch capacities across all workers.
    pub peak_attention_scratch_bytes: u64,
    /// Cumulative scheduling/barrier synchronization overhead (recorded when timing enabled).
    pub recorded_sync_ns: u64,
    /// Number of profiled parallel dispatches where per-worker active time was recorded.
    pub imbalance_samples: u64,
    /// Sum across profiled dispatches of the slowest worker's active execution time (ns).
    pub worker_max_active_ns_sum: u64,
    /// Sum across profiled dispatches of the fastest worker's active execution time (ns).
    pub worker_min_active_ns_sum: u64,
    /// Sum across profiled dispatches of `(max_worker_ns - min_worker_ns)` (ns).
    pub worker_imbalance_ns_sum: u64,
}

impl ThreadPoolStats {
    /// Aggregate load-imbalance ratio `(max - min) / max` across profiled dispatches (`0.0` = perfectly balanced).
    pub fn worker_imbalance_ratio(&self) -> f64 {
        if self.worker_max_active_ns_sum == 0 {
            0.0
        } else {
            (self.worker_imbalance_ns_sum as f64) / (self.worker_max_active_ns_sum as f64)
        }
    }
}

struct PoolShared {
    worker_count: usize,
    is_smt_oversubscribed: bool,
    shutdown: AtomicBool,
    busy: AtomicBool,
    next_gen: AtomicU64,
    wake_mu: Mutex<()>,
    wake_cv: Condvar,
    /// Background worker slots: index `0` corresponds to worker_id `1`, etc.
    slots: Vec<WorkerSlot>,
    /// Persistent scratch owned by worker `0` (the calling thread).
    worker0_scratch: Mutex<WorkerScratch>,
    worker0_peak_bytes: AtomicU64,
    worker0_attn_peak_bytes: AtomicU64,
    parallel_dispatches: AtomicU64,
    serial_executions: AtomicU64,
    recorded_sync_ns: AtomicU64,
    imbalance_samples: AtomicU64,
    worker_max_active_ns_sum: AtomicU64,
    worker_min_active_ns_sum: AtomicU64,
    worker_imbalance_ns_sum: AtomicU64,
}

/// Persistent reusable CPU worker thread pool with caller-as-worker-0 execution.
pub struct CpuThreadPool {
    shared: Arc<PoolShared>,
    handles: Mutex<Vec<JoinHandle<()>>>,
}

impl fmt::Debug for CpuThreadPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CpuThreadPool")
            .field("worker_count", &self.shared.worker_count)
            .field(
                "background_threads",
                &self.shared.worker_count.saturating_sub(1),
            )
            .field(
                "parallel_dispatches",
                &self.shared.parallel_dispatches.load(Ordering::Relaxed),
            )
            .finish()
    }
}

impl CpuThreadPool {
    /// Create a new reusable CPU worker pool with `worker_count` total workers
    /// (1 calling thread + `worker_count - 1` persistent OS worker threads).
    ///
    /// - `worker_count == 1` spawns **zero** background OS threads.
    /// - `worker_count == 0` or `> MAX_CPU_THREADS` returns `Err(BackendError::InvalidArgument)`.
    /// - OS thread creation failures clean up any already-spawned threads and
    ///   propagate an explicit `Err(BackendError::ResourceLimit)`.
    pub fn try_new(worker_count: usize) -> Result<Self> {
        if worker_count == 0 || worker_count > MAX_CPU_THREADS {
            return Err(BackendError::InvalidArgument {
                op: "CpuThreadPool::try_new",
                message: format!(
                    "worker_count must be in 1..={MAX_CPU_THREADS}, got {worker_count}"
                ),
            });
        }

        let bg_count = worker_count - 1;
        let mut slots = Vec::with_capacity(bg_count);
        for _ in 0..bg_count {
            slots.push(WorkerSlot::new());
        }

        let physical_cores = crate::features::CpuCapabilities::detect().physical_cores;
        let shared = Arc::new(PoolShared {
            worker_count,
            is_smt_oversubscribed: worker_count > physical_cores,
            shutdown: AtomicBool::new(false),
            busy: AtomicBool::new(false),
            next_gen: AtomicU64::new(0),
            wake_mu: Mutex::new(()),
            wake_cv: Condvar::new(),
            slots,
            worker0_scratch: Mutex::new(WorkerScratch::new()),
            worker0_peak_bytes: AtomicU64::new(0),
            worker0_attn_peak_bytes: AtomicU64::new(0),
            parallel_dispatches: AtomicU64::new(0),
            serial_executions: AtomicU64::new(0),
            recorded_sync_ns: AtomicU64::new(0),
            imbalance_samples: AtomicU64::new(0),
            worker_max_active_ns_sum: AtomicU64::new(0),
            worker_min_active_ns_sum: AtomicU64::new(0),
            worker_imbalance_ns_sum: AtomicU64::new(0),
        });

        let mut handles = Vec::with_capacity(bg_count);
        for slot_idx in 0..bg_count {
            let worker_id = slot_idx + 1;
            let shared_clone = Arc::clone(&shared);
            let spawn_res = thread::Builder::new()
                .name(format!("engine-cpu-w{worker_id}"))
                .spawn(move || worker_loop(shared_clone, slot_idx, worker_id));
            match spawn_res {
                Ok(handle) => handles.push(handle),
                Err(err) => {
                    // Clean shutdown of already-spawned workers before returning error.
                    shared.shutdown.store(true, Ordering::SeqCst);
                    if let Ok(_guard) = shared.wake_mu.lock() {
                        shared.wake_cv.notify_all();
                    }
                    for h in handles {
                        let _ = h.join();
                    }
                    return Err(BackendError::ResourceLimit(format!(
                        "failed to spawn CPU worker thread {worker_id}/{bg_count}: {err}"
                    )));
                }
            }
        }

        Ok(Self {
            shared,
            handles: Mutex::new(handles),
        })
    }

    /// Total worker count (including calling thread as worker `0`).
    #[inline]
    pub fn worker_count(&self) -> usize {
        self.shared.worker_count
    }

    /// Number of persistent background OS worker threads (`worker_count - 1`).
    #[inline]
    pub fn background_threads(&self) -> usize {
        self.shared.worker_count.saturating_sub(1)
    }

    /// Snapshot current pool statistics and peak worker scratch residency.
    pub fn stats(&self) -> ThreadPoolStats {
        let mut peak_bytes = self.shared.worker0_peak_bytes.load(Ordering::Relaxed);
        let mut attn_peak_bytes = self.shared.worker0_attn_peak_bytes.load(Ordering::Relaxed);
        for slot in &self.shared.slots {
            peak_bytes = peak_bytes.saturating_add(slot.scratch_peak_bytes.load(Ordering::Relaxed));
            attn_peak_bytes = attn_peak_bytes
                .saturating_add(slot.attn_scratch_peak_bytes.load(Ordering::Relaxed));
        }
        ThreadPoolStats {
            worker_count: self.shared.worker_count,
            background_threads: self.background_threads(),
            parallel_dispatches: self.shared.parallel_dispatches.load(Ordering::Relaxed),
            serial_executions: self.shared.serial_executions.load(Ordering::Relaxed),
            peak_worker_scratch_bytes: peak_bytes,
            peak_attention_scratch_bytes: attn_peak_bytes,
            recorded_sync_ns: self.shared.recorded_sync_ns.load(Ordering::Relaxed),
            imbalance_samples: self.shared.imbalance_samples.load(Ordering::Relaxed),
            worker_max_active_ns_sum: self.shared.worker_max_active_ns_sum.load(Ordering::Relaxed),
            worker_min_active_ns_sum: self.shared.worker_min_active_ns_sum.load(Ordering::Relaxed),
            worker_imbalance_ns_sum: self.shared.worker_imbalance_ns_sum.load(Ordering::Relaxed),
        }
    }

    /// Returns `true` when this pool exceeds detected physical CPU cores (SMT).
    #[inline]
    pub fn is_smt_oversubscribed(&self) -> bool {
        self.shared.is_smt_oversubscribed
    }

    /// Peak aggregate attention score scratch bytes across all workers.
    pub fn peak_attention_scratch_bytes(&self) -> u64 {
        let mut total = self.shared.worker0_attn_peak_bytes.load(Ordering::Relaxed);
        for slot in &self.shared.slots {
            total = total.saturating_add(slot.attn_scratch_peak_bytes.load(Ordering::Relaxed));
        }
        total
    }

    /// Peak aggregate worker scratch bytes across all workers (including worker `0`).
    pub fn peak_worker_scratch_bytes(&self) -> u64 {
        let mut total = self.shared.worker0_peak_bytes.load(Ordering::Relaxed);
        for slot in &self.shared.slots {
            total = total.saturating_add(slot.scratch_peak_bytes.load(Ordering::Relaxed));
        }
        total
    }

    /// Peak `a_pack` buffer bytes observed on any single worker (bounded `<= 66 KiB`).
    pub fn peak_a_pack_bytes_per_worker(&self) -> u64 {
        let mut max_bytes = self.shared.worker0_scratch.lock().map_or(0, |s| {
            (s.a_pack.capacity() * std::mem::size_of::<f32>()) as u64
        });
        for slot in &self.shared.slots {
            if let Ok(st) = slot.state.lock() {
                max_bytes = max_bytes
                    .max((st.scratch.a_pack.capacity() * std::mem::size_of::<f32>()) as u64);
            }
        }
        max_bytes
    }

    /// Reset peak worker scratch high-water marks to current retained capacities.
    pub fn reset_scratch_peak(&self) {
        if let Ok(mut s) = self.shared.worker0_scratch.lock() {
            let cur = s.current_capacity_bytes();
            let attn_cur = s.current_attn_scratch_bytes();
            s.peak_bytes = cur;
            s.peak_attn_scratch_bytes = attn_cur;
            self.shared.worker0_peak_bytes.store(cur, Ordering::Relaxed);
            self.shared
                .worker0_attn_peak_bytes
                .store(attn_cur, Ordering::Relaxed);
        }
        for slot in &self.shared.slots {
            if let Ok(mut st) = slot.state.lock() {
                let cur = st.scratch.current_capacity_bytes();
                let attn_cur = st.scratch.current_attn_scratch_bytes();
                st.scratch.peak_bytes = cur;
                st.scratch.peak_attn_scratch_bytes = attn_cur;
                slot.scratch_peak_bytes.store(cur, Ordering::Relaxed);
                slot.attn_scratch_peak_bytes
                    .store(attn_cur, Ordering::Relaxed);
            }
        }
        self.shared.recorded_sync_ns.store(0, Ordering::Relaxed);
        self.shared.imbalance_samples.store(0, Ordering::Relaxed);
        self.shared
            .worker_max_active_ns_sum
            .store(0, Ordering::Relaxed);
        self.shared
            .worker_min_active_ns_sum
            .store(0, Ordering::Relaxed);
        self.shared
            .worker_imbalance_ns_sum
            .store(0, Ordering::Relaxed);
    }

    /// Execute work across up to `requested_workers` threads (`1..=worker_count`).
    ///
    /// - Worker `0` executes `worker0_fn(actual_workers, &mut w0_scratch)` directly
    ///   on the calling thread (so it may borrow non-`'static` slices and write
    ///   directly into caller output buffers with zero copies).
    /// - Background workers `1..actual_workers` execute
    ///   `bg_worker_fn(worker_id, actual_workers, &mut worker_scratch)` in parallel.
    /// - After all background workers reach the barrier, `collect_fn(worker_id, &worker_scratch)`
    ///   is invoked on the calling thread for each `worker_id` in `1..actual_workers`
    ///   (only when no worker returned an error or panicked).
    /// - When `actual_workers == 1`, nested inside another worker task, or if the
    ///   pool is concurrently busy on another caller thread, runs `worker0_fn(1, ...)`
    ///   inline with zero thread synchronization or `Arc` allocation.
    ///
    /// Returns `(actual_workers_used, sync_overhead_ns)` on success (`sync_overhead_ns`
    /// is populated only when `measure_sync` is `true`).
    pub fn execute_split<Ctx: ?Sized, W0, FW, C>(
        &self,
        requested_workers: usize,
        measure_sync: bool,
        ctx: &mut Ctx,
        worker0_fn: W0,
        bg_worker_fn: FW,
        mut collect_fn: C,
    ) -> Result<(usize, u64)>
    where
        W0: FnOnce(&mut Ctx, usize, &mut WorkerScratch) -> Result<()>,
        FW: Fn(usize, usize, &mut WorkerScratch) -> Result<()> + Send + Sync + 'static,
        C: FnMut(&mut Ctx, usize, usize, &WorkerScratch) -> Result<()>,
    {
        let target_workers = requested_workers.clamp(1, self.shared.worker_count);
        let nested = IN_WORKER_EXECUTION.with(Cell::get);

        // Fast inline single-threaded path: zero Arc alloc, zero barrier, zero copy.
        if target_workers <= 1 || nested {
            return self.execute_inline(nested, ctx, worker0_fn);
        }

        // Prevent concurrent oversubscription if two external threads share the same pool.
        if self
            .shared
            .busy
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            return self.execute_inline(true, ctx, worker0_fn);
        }
        let _busy_guard = PoolBusyGuard(&self.shared.busy);

        let t_dispatch = measure_sync.then(Instant::now);
        let bg_active = target_workers - 1;
        let job_arc: Arc<WorkerJobFn> = Arc::new(bg_worker_fn);
        let generation = self.shared.next_gen.fetch_add(1, Ordering::Relaxed) + 1;

        let mut any_parked = false;
        for slot in self.shared.slots.iter().take(bg_active) {
            {
                let mut st = slot.state.lock().map_err(|_| BackendError::Execution {
                    op: "thread_pool",
                    message: "worker state lock poisoned".into(),
                })?;
                st.job = Some(Arc::clone(&job_arc));
                st.active_workers = target_workers;
                st.measure_active = measure_sync;
                st.last_active_ns = 0;
                st.outcome = WorkerOutcome::Ok;
            }
            // Dekker step 1 (SeqCst): publish new generation before observing `is_parked`.
            slot.job_gen.store(generation, Ordering::SeqCst);
            if slot.is_parked.load(Ordering::SeqCst) {
                any_parked = true;
            }
        }
        if any_parked {
            if let Ok(_guard) = self.shared.wake_mu.lock() {
                self.shared.wake_cv.notify_all();
            }
        }
        let dispatch_ns = t_dispatch.map_or(0, |t| t.elapsed().as_nanos() as u64);

        self.shared
            .parallel_dispatches
            .fetch_add(1, Ordering::Relaxed);

        // Execute worker 0 inline on the calling thread while background workers run.
        let t_w0 = measure_sync.then(Instant::now);
        let w0_outcome = {
            let _in_worker = InWorkerGuard::enter();
            match self.shared.worker0_scratch.lock() {
                Ok(mut scratch) => {
                    let res = catch_unwind(AssertUnwindSafe(|| {
                        worker0_fn(ctx, target_workers, &mut scratch)
                    }));
                    let peak = scratch.update_peak();
                    let attn_peak = scratch.peak_attn_scratch_bytes();
                    scratch.enforce_retention_bounds();
                    self.shared
                        .worker0_peak_bytes
                        .fetch_max(peak, Ordering::Relaxed);
                    self.shared
                        .worker0_attn_peak_bytes
                        .fetch_max(attn_peak, Ordering::Relaxed);
                    match res {
                        Ok(Ok(())) => WorkerOutcome::Ok,
                        Ok(Err(e)) => WorkerOutcome::Err(e),
                        Err(payload) => WorkerOutcome::Panicked(panic_payload_to_string(payload)),
                    }
                }
                Err(_) => WorkerOutcome::Err(BackendError::Execution {
                    op: "thread_pool",
                    message: "worker 0 scratch lock poisoned".into(),
                }),
            }
        };
        let w0_active_ns = t_w0.map_or(0, |t| t.elapsed().as_nanos() as u64);
        let mut min_worker_ns = w0_active_ns;
        let mut max_worker_ns = w0_active_ns;

        // Always wait for ALL dispatched background workers to finish before
        // returning (even if worker 0 failed or panicked) so no worker continues
        // accessing state after this call exits.
        let t_barrier = measure_sync.then(Instant::now);
        let mut first_error: Option<BackendError> = match w0_outcome {
            WorkerOutcome::Ok => None,
            WorkerOutcome::Err(e) => Some(e),
            WorkerOutcome::Panicked(msg) => Some(BackendError::Execution {
                op: "thread_pool",
                message: format!("worker 0 panicked: {msg}"),
            }),
        };

        let caller_spin_limit = if self.shared.is_smt_oversubscribed {
            CALLER_SPIN_ITERS_SMT
        } else {
            CALLER_SPIN_ITERS_PHYS
        };

        for (slot_idx, slot) in self.shared.slots.iter().take(bg_active).enumerate() {
            let worker_id = slot_idx + 1;
            let mut spins = 0u32;
            while slot.done_gen.load(Ordering::Acquire) < generation {
                if spins < caller_spin_limit {
                    std::hint::spin_loop();
                    spins += 1;
                } else {
                    thread::yield_now();
                }
            }

            // Single uncontended lock: inspect outcome, collect output scratch, enforce bounds.
            match slot.state.lock() {
                Ok(mut st) => {
                    st.job = None;
                    if measure_sync {
                        min_worker_ns = min_worker_ns.min(st.last_active_ns);
                        max_worker_ns = max_worker_ns.max(st.last_active_ns);
                    }
                    let outcome = std::mem::replace(&mut st.outcome, WorkerOutcome::Ok);
                    if first_error.is_none() {
                        match outcome {
                            WorkerOutcome::Ok => {}
                            WorkerOutcome::Err(e) => first_error = Some(e),
                            WorkerOutcome::Panicked(msg) => {
                                first_error = Some(BackendError::Execution {
                                    op: "thread_pool",
                                    message: format!("worker {worker_id} panicked: {msg}"),
                                });
                            }
                        }
                    }
                    if first_error.is_none() {
                        if let Err(e) = collect_fn(ctx, worker_id, target_workers, &st.scratch) {
                            first_error = Some(e);
                        }
                    }
                    st.scratch.enforce_retention_bounds();
                }
                Err(_) => {
                    if first_error.is_none() {
                        first_error = Some(BackendError::Execution {
                            op: "thread_pool",
                            message: format!("worker {worker_id} state lock poisoned"),
                        });
                    }
                }
            }
        }
        let barrier_ns = t_barrier.map_or(0, |t| t.elapsed().as_nanos() as u64);
        let sync_ns = dispatch_ns.saturating_add(barrier_ns);
        if measure_sync {
            self.shared
                .recorded_sync_ns
                .fetch_add(sync_ns, Ordering::Relaxed);
            self.shared
                .imbalance_samples
                .fetch_add(1, Ordering::Relaxed);
            self.shared
                .worker_max_active_ns_sum
                .fetch_add(max_worker_ns, Ordering::Relaxed);
            self.shared
                .worker_min_active_ns_sum
                .fetch_add(min_worker_ns, Ordering::Relaxed);
            self.shared.worker_imbalance_ns_sum.fetch_add(
                max_worker_ns.saturating_sub(min_worker_ns),
                Ordering::Relaxed,
            );
        }

        if let Some(err) = first_error {
            return Err(err);
        }
        Ok((target_workers, sync_ns))
    }

    fn execute_inline<Ctx: ?Sized, W0>(
        &self,
        use_temp_scratch: bool,
        ctx: &mut Ctx,
        worker0_fn: W0,
    ) -> Result<(usize, u64)>
    where
        W0: FnOnce(&mut Ctx, usize, &mut WorkerScratch) -> Result<()>,
    {
        self.shared
            .serial_executions
            .fetch_add(1, Ordering::Relaxed);
        if use_temp_scratch {
            let mut local_scratch = WorkerScratch::new();
            worker0_fn(ctx, 1, &mut local_scratch)?;
            return Ok((1, 0));
        }
        let mut scratch =
            self.shared
                .worker0_scratch
                .lock()
                .map_err(|_| BackendError::Execution {
                    op: "thread_pool",
                    message: "worker 0 scratch lock poisoned".into(),
                })?;
        let res = worker0_fn(ctx, 1, &mut scratch);
        let peak = scratch.update_peak();
        let attn_peak = scratch.peak_attn_scratch_bytes();
        scratch.enforce_retention_bounds();
        self.shared
            .worker0_peak_bytes
            .fetch_max(peak, Ordering::Relaxed);
        self.shared
            .worker0_attn_peak_bytes
            .fetch_max(attn_peak, Ordering::Relaxed);
        res?;
        Ok((1, 0))
    }

    /// Measure bare thread-pool dispatch + barrier round-trip overhead with a
    /// no-op job across `active_workers` threads (used for 5C scheduling benchmarks).
    pub fn benchmark_dispatch_noop(&self, active_workers: usize, iters: usize) -> Result<f64> {
        let workers = active_workers.clamp(1, self.shared.worker_count);
        let mut unit = ();
        // Warmup so workers are spinning hot just like inside a model forward pass.
        for _ in 0..8 {
            let _ = self.execute_split(
                workers,
                false,
                &mut unit,
                |_, _, _| Ok(()),
                |_, _, _| Ok(()),
                |_, _, _, _| Ok(()),
            )?;
        }
        let t0 = Instant::now();
        for _ in 0..iters {
            let _ = self.execute_split(
                workers,
                false,
                &mut unit,
                |_, _, _| Ok(()),
                |_, _, _| Ok(()),
                |_, _, _, _| Ok(()),
            )?;
        }
        Ok(t0.elapsed().as_secs_f64() * 1e6 / (iters.max(1) as f64))
    }
}

impl Drop for CpuThreadPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        if let Ok(_guard) = self.shared.wake_mu.lock() {
            self.shared.wake_cv.notify_all();
        }
        if let Ok(mut handles) = self.handles.lock() {
            for handle in handles.drain(..) {
                let _ = handle.join();
            }
        }
    }
}

fn worker_loop(shared: Arc<PoolShared>, slot_idx: usize, worker_id: usize) {
    let slot = &shared.slots[slot_idx];
    let mut last_gen = 0u64;
    let spin_duration = if shared.is_smt_oversubscribed {
        WORKER_SPIN_DURATION_SMT
    } else {
        WORKER_SPIN_DURATION_PHYS
    };

    loop {
        // Phase 1: Hot spin briefly to achieve sub-microsecond dispatch latency
        // between consecutive operators in a transformer forward pass. On SMT
        // pools (`worker_count > physical_cores`), yield between short batches
        // so idle logical threads never starve sibling threads on the same core.
        let mut target_gen = slot.job_gen.load(Ordering::Acquire);
        if target_gen <= last_gen {
            let spin_start = Instant::now();
            loop {
                for _ in 0..WORKER_SPIN_BATCH {
                    std::hint::spin_loop();
                    target_gen = slot.job_gen.load(Ordering::Acquire);
                    if target_gen > last_gen || shared.shutdown.load(Ordering::Acquire) {
                        break;
                    }
                }
                if target_gen > last_gen || shared.shutdown.load(Ordering::Acquire) {
                    break;
                }
                if spin_start.elapsed() >= spin_duration {
                    break;
                }
            }
        }

        // Phase 2: Park on Condvar when idle (0% CPU) using Dekker SeqCst protocol.
        while target_gen <= last_gen {
            if shared.shutdown.load(Ordering::SeqCst) {
                return;
            }
            slot.is_parked.store(true, Ordering::SeqCst);
            target_gen = slot.job_gen.load(Ordering::SeqCst);
            if target_gen > last_gen || shared.shutdown.load(Ordering::SeqCst) {
                slot.is_parked.store(false, Ordering::Release);
                break;
            }
            let Ok(mut guard) = shared.wake_mu.lock() else {
                return;
            };
            loop {
                target_gen = slot.job_gen.load(Ordering::SeqCst);
                if target_gen > last_gen || shared.shutdown.load(Ordering::SeqCst) {
                    break;
                }
                guard = match shared.wake_cv.wait(guard) {
                    Ok(g) => g,
                    Err(_) => return,
                };
            }
            drop(guard);
            slot.is_parked.store(false, Ordering::Release);
        }

        if shared.shutdown.load(Ordering::Acquire) && target_gen <= last_gen {
            return;
        }

        // Phase 3: Single uncontended lock: take job, execute with panic isolation, record outcome.
        if let Ok(mut st) = slot.state.lock() {
            let active_workers = st.active_workers;
            let measure_active = st.measure_active;
            let job_opt = st.job.take();
            if let Some(job) = job_opt {
                let _in_worker = InWorkerGuard::enter();
                let t_run = measure_active.then(Instant::now);
                let res = catch_unwind(AssertUnwindSafe(|| {
                    job(worker_id, active_workers, &mut st.scratch)
                }));
                st.last_active_ns = t_run.map_or(0, |t| t.elapsed().as_nanos() as u64);
                let peak = st.scratch.update_peak();
                let attn_peak = st.scratch.peak_attn_scratch_bytes();
                slot.scratch_peak_bytes.fetch_max(peak, Ordering::Relaxed);
                slot.attn_scratch_peak_bytes
                    .fetch_max(attn_peak, Ordering::Relaxed);
                st.outcome = match res {
                    Ok(Ok(())) => WorkerOutcome::Ok,
                    Ok(Err(e)) => WorkerOutcome::Err(e),
                    Err(payload) => WorkerOutcome::Panicked(panic_payload_to_string(payload)),
                };
            } else {
                st.outcome = WorkerOutcome::Ok;
            }
        }

        last_gen = target_gen;
        slot.done_gen.store(target_gen, Ordering::Release);
    }
}

fn panic_payload_to_string(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&'static str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "non-string panic payload".to_string()
    }
}

/// Compute balanced, alignment-friendly `[start, end)` partition ranges for
/// `total` items split across `workers` threads.
///
/// Each non-final chunk is rounded to a multiple of `align` (when `total >= workers * align`),
/// preventing false sharing (e.g. `align = 16` = 64-byte FP32 cache line and `4 * NR=4`)
/// and eliminating SIMD tail loops on non-final workers while handling arbitrary
/// uneven boundaries cleanly on the final worker.
#[inline]
pub fn partition_range(
    total: usize,
    worker_id: usize,
    workers: usize,
    align: usize,
) -> (usize, usize) {
    if total == 0 || workers == 0 || worker_id >= workers {
        return (0, 0);
    }
    if workers == 1 {
        return (0, total);
    }
    let align = align.max(1);
    if total >= workers * align {
        let total_units = total / align;
        let base_units = total_units / workers;
        let rem_units = total_units % workers;
        let start_units = worker_id * base_units + worker_id.min(rem_units);
        let count_units = base_units + usize::from(worker_id < rem_units);
        let start = start_units * align;
        let end = if worker_id + 1 == workers {
            total
        } else {
            (start_units + count_units) * align
        };
        (start, end)
    } else {
        let base = total / workers;
        let rem = total % workers;
        let start = worker_id * base + worker_id.min(rem);
        let end = start + base + usize::from(worker_id < rem);
        (start, end)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn single_thread_pool_spawns_zero_background_threads_and_rejects_zero() {
        assert!(CpuThreadPool::try_new(0).is_err());
        assert!(CpuThreadPool::try_new(MAX_CPU_THREADS + 1).is_err());

        let pool = CpuThreadPool::try_new(1).unwrap();
        assert_eq!(pool.worker_count(), 1);
        assert_eq!(pool.background_threads(), 0);

        let mut acc = 0usize;
        let (used, _) = pool
            .execute_split(
                4,
                false,
                &mut acc,
                |acc, workers, _| {
                    assert_eq!(workers, 1);
                    *acc = 42;
                    Ok(())
                },
                |_, _, _| unreachable!("background worker must never run on 1T pool"),
                |_, _, _, _| unreachable!(),
            )
            .unwrap();
        assert_eq!(used, 1);
        assert_eq!(acc, 42);
    }

    #[test]
    fn workers_are_reused_across_operations_and_shut_down_cleanly() {
        let pool = CpuThreadPool::try_new(4).unwrap();
        assert_eq!(pool.worker_count(), 4);
        assert_eq!(pool.background_threads(), 3);

        let mut sums = [0.0f32; 4];
        for iter in 0..50usize {
            let (used, _) = pool
                .execute_split(
                    4,
                    true,
                    &mut sums,
                    |sums, w, _| {
                        assert_eq!(w, 4);
                        sums[0] += iter as f32;
                        Ok(())
                    },
                    move |wid, w, scratch| {
                        assert_eq!(w, 4);
                        scratch.out_buf.clear();
                        scratch.out_buf.push((iter * 10 + wid) as f32);
                        Ok(())
                    },
                    |sums, wid, _, scratch| {
                        sums[wid] += scratch.out_buf[0];
                        Ok(())
                    },
                )
                .unwrap();
            assert_eq!(used, 4);
        }
        let stats = pool.stats();
        assert_eq!(stats.parallel_dispatches, 50);
        assert!(stats.peak_worker_scratch_bytes > 0);
        // Expected sum for worker 0: sum(0..50) = 1225
        assert_eq!(sums[0], 1225.0);
        assert_eq!(sums[1], 12250.0 + 50.0);
        assert_eq!(sums[2], 12250.0 + 100.0);
        assert_eq!(sums[3], 12250.0 + 150.0);

        // Sleep briefly to exercise idle Condvar park + wake path.
        thread::sleep(Duration::from_millis(2));
        let mut unit = ();
        let (used_after_idle, _) = pool
            .execute_split(
                4,
                false,
                &mut unit,
                |_, _, _| Ok(()),
                |_, _, scratch| {
                    scratch.out_buf.clear();
                    scratch.out_buf.push(7.0);
                    Ok(())
                },
                |_, _, _, scratch| {
                    assert_eq!(scratch.out_buf[0], 7.0);
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(used_after_idle, 4);
        // Drop joins all 3 background threads cleanly.
        drop(pool);
    }

    #[test]
    fn propagates_worker_errors_and_recovers_from_worker_panics() {
        let pool = CpuThreadPool::try_new(4).unwrap();
        let mut unit = ();

        // Propagate BackendError returned by a background worker.
        let err = pool
            .execute_split(
                4,
                false,
                &mut unit,
                |_, _, _| Ok(()),
                |wid, _, _| {
                    if wid == 2 {
                        Err(BackendError::ResourceLimit("simulated worker fault".into()))
                    } else {
                        Ok(())
                    }
                },
                |_, _, _, _| Ok(()),
            )
            .unwrap_err();
        assert!(matches!(err, BackendError::ResourceLimit(_)));

        // Catch and propagate a panic in a background worker without hanging.
        let panic_err = pool
            .execute_split(
                4,
                false,
                &mut unit,
                |_, _, _| Ok(()),
                |wid, _, _| {
                    if wid == 3 {
                        panic!("simulated worker panic");
                    }
                    Ok(())
                },
                |_, _, _, _| Ok(()),
            )
            .unwrap_err();
        assert!(matches!(panic_err, BackendError::Execution { .. }));
        assert!(panic_err.to_string().contains("simulated worker panic"));

        // Pool remains completely healthy and reusable after both errors and panics!
        let counter = Arc::new(AtomicUsize::new(0));
        let c_bg = Arc::clone(&counter);
        let (used, _) = pool
            .execute_split(
                4,
                false,
                &mut unit,
                |_, _, _| {
                    counter.fetch_add(1, Ordering::Relaxed);
                    Ok(())
                },
                move |_, _, _| {
                    c_bg.fetch_add(1, Ordering::Relaxed);
                    Ok(())
                },
                |_, _, _, _| Ok(()),
            )
            .unwrap();
        assert_eq!(used, 4);
        assert_eq!(counter.load(Ordering::Relaxed), 4);
    }

    #[test]
    fn nested_parallel_dispatch_degrades_safely_without_deadlock() {
        let pool = Arc::new(CpuThreadPool::try_new(4).unwrap());
        let p_bg = Arc::clone(&pool);
        let p_w0 = Arc::clone(&pool);
        let nested_ran = Arc::new(AtomicUsize::new(0));
        let n_w0 = Arc::clone(&nested_ran);
        let n_bg = Arc::clone(&nested_ran);
        let mut unit = ();

        let (used, _) = pool
            .execute_split(
                4,
                false,
                &mut unit,
                move |_, _, _| {
                    let mut u = ();
                    let (inner_used, _) = p_w0.execute_split(
                        4,
                        false,
                        &mut u,
                        |_, w, _| {
                            assert_eq!(w, 1, "nested dispatch must fall back to 1T");
                            n_w0.fetch_add(1, Ordering::Relaxed);
                            Ok(())
                        },
                        |_, _, _| unreachable!(),
                        |_, _, _, _| unreachable!(),
                    )?;
                    assert_eq!(inner_used, 1);
                    Ok(())
                },
                move |_, _, _| {
                    let mut u = ();
                    let (inner_used, _) = p_bg.execute_split(
                        4,
                        false,
                        &mut u,
                        |_, w, _| {
                            assert_eq!(w, 1, "nested dispatch must fall back to 1T");
                            n_bg.fetch_add(1, Ordering::Relaxed);
                            Ok(())
                        },
                        |_, _, _| unreachable!(),
                        |_, _, _, _| unreachable!(),
                    )?;
                    assert_eq!(inner_used, 1);
                    Ok(())
                },
                |_, _, _, _| Ok(()),
            )
            .unwrap();
        assert_eq!(used, 4);
        assert_eq!(nested_ran.load(Ordering::Relaxed), 4);
    }

    #[test]
    fn partition_range_covers_exact_bounds_for_uneven_sizes() {
        for total in [
            0usize, 1, 2, 3, 4, 5, 7, 15, 16, 17, 33, 65, 192, 576, 49_152,
        ] {
            for workers in [1usize, 2, 3, 4, 8] {
                for align in [1usize, 2, 4, 16, 64] {
                    let mut covered = 0usize;
                    let mut prev_end = 0usize;
                    for w in 0..workers {
                        let (s, e) = partition_range(total, w, workers, align);
                        assert!(s <= e && e <= total);
                        assert_eq!(s, prev_end);
                        if total >= workers * align && w + 1 < workers {
                            assert_eq!((e - s) % align, 0);
                        }
                        covered += e - s;
                        prev_end = e;
                    }
                    assert_eq!(
                        covered, total,
                        "total={total} workers={workers} align={align}"
                    );
                }
            }
        }
    }
}
