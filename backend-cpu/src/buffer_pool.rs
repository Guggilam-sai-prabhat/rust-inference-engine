//! Bounded activation buffer pool for steady-state CPU tensor reuse
//! (`#![forbid(unsafe_code)]`).
//!
//! Eliminates per-operator `Vec<f32>` heap churn and avoids the extra allocation
//! and copy performed by `Arc::<[f32]>::from(Vec<f32>)`. When the last `Arc`
//! referencing a [`PooledBuffer`] drops, its backing `Vec<f32>` is returned to
//! the owning [`CpuBufferPool`] if within the pool's strict memory bounds;
//! otherwise it is freed immediately so peak RSS stays bounded after large
//! prefills.

use std::ops::Deref;
use std::sync::{Arc, Mutex, Weak};

/// Maximum aggregate bytes retained inside one [`CpuBufferPool`] (`16 MiB`).
pub(crate) const MAX_POOL_RETAINED_BYTES: usize = 16 * 1024 * 1024;
/// Maximum number of individual buffers cached simultaneously.
pub(crate) const MAX_POOL_BUFFERS: usize = 24;
/// Maximum single buffer size eligible for pooling (`4 MiB` = 1,048,576 f32s).
/// Larger one-off allocations (e.g. huge uncached full-vocab logits) are freed
/// immediately on drop instead of pinning memory in the pool.
pub(crate) const MAX_SINGLE_POOLED_BYTES: usize = 4 * 1024 * 1024;

#[derive(Debug, Default)]
struct PoolInner {
    free_list: Vec<Vec<f32>>,
    retained_bytes: usize,
    peak_retained_bytes: u64,
    alloc_misses: u64,
    reuse_hits: u64,
}

/// Snapshot of activation buffer-pool occupancy and reuse efficiency.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BufferPoolStats {
    pub retained_bytes: u64,
    pub peak_retained_bytes: u64,
    pub cached_buffers: usize,
    pub reuse_hits: u64,
    pub alloc_misses: u64,
}

/// Bounded, thread-safe pool of reusable `Vec<f32>` activation buffers.
#[derive(Debug)]
pub(crate) struct CpuBufferPool {
    inner: Mutex<PoolInner>,
}

impl CpuBufferPool {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: Mutex::new(PoolInner::default()),
        })
    }

    /// Checkout a `Vec<f32>` of exact length `len` filled with `0.0f32`.
    ///
    /// Returns `(buf, allocated_fresh)` so the profiler can distinguish genuine
    /// OS/allocator heap allocations from zero-allocation pool hits.
    pub(crate) fn checkout_zeroed(self: &Arc<Self>, len: usize) -> (Vec<f32>, bool) {
        if let Ok(mut guard) = self.inner.lock() {
            // Best-fit selection: pick the smallest cached buffer with capacity >= len
            // and capacity <= max(2 * len, len + 4096) so tiny vectors don't pin huge buffers.
            let max_acceptable = len.saturating_mul(2).max(len.saturating_add(4096));
            let mut best_idx: Option<usize> = None;
            let mut best_cap = usize::MAX;
            for (idx, buf) in guard.free_list.iter().enumerate() {
                let cap = buf.capacity();
                if cap >= len && cap <= max_acceptable && cap < best_cap {
                    best_cap = cap;
                    best_idx = Some(idx);
                    if cap == len {
                        break;
                    }
                }
            }
            if let Some(idx) = best_idx {
                let mut buf = guard.free_list.swap_remove(idx);
                let bytes = buf.capacity() * std::mem::size_of::<f32>();
                guard.retained_bytes = guard.retained_bytes.saturating_sub(bytes);
                guard.reuse_hits = guard.reuse_hits.saturating_add(1);
                drop(guard);
                buf.clear();
                buf.resize(len, 0.0f32);
                return (buf, false);
            }
            guard.alloc_misses = guard.alloc_misses.saturating_add(1);
        }
        (vec![0.0f32; len], true)
    }

    /// Checkout a `Vec<f32>` with capacity at least `len` and length `0`.
    pub(crate) fn checkout_empty(self: &Arc<Self>, cap: usize) -> (Vec<f32>, bool) {
        if let Ok(mut guard) = self.inner.lock() {
            let max_acceptable = cap.saturating_mul(2).max(cap.saturating_add(4096));
            let mut best_idx: Option<usize> = None;
            let mut best_cap = usize::MAX;
            for (idx, buf) in guard.free_list.iter().enumerate() {
                let c = buf.capacity();
                if c >= cap && c <= max_acceptable && c < best_cap {
                    best_cap = c;
                    best_idx = Some(idx);
                    if c == cap {
                        break;
                    }
                }
            }
            if let Some(idx) = best_idx {
                let mut buf = guard.free_list.swap_remove(idx);
                let bytes = buf.capacity() * std::mem::size_of::<f32>();
                guard.retained_bytes = guard.retained_bytes.saturating_sub(bytes);
                guard.reuse_hits = guard.reuse_hits.saturating_add(1);
                drop(guard);
                buf.clear();
                return (buf, false);
            }
            guard.alloc_misses = guard.alloc_misses.saturating_add(1);
        }
        (Vec::with_capacity(cap), true)
    }

    /// Wrap a finished `Vec<f32>` in an `Arc<PooledBuffer>` that returns its
    /// backing allocation to this pool when the last handle drops.
    pub(crate) fn wrap(self: &Arc<Self>, data: Vec<f32>) -> Arc<PooledBuffer> {
        Arc::new(PooledBuffer {
            data,
            pool: Some(Arc::downgrade(self)),
        })
    }

    fn return_buffer(&self, mut buf: Vec<f32>) {
        let bytes = buf.capacity() * std::mem::size_of::<f32>();
        if bytes == 0 || bytes > MAX_SINGLE_POOLED_BYTES {
            return;
        }
        buf.clear();
        if let Ok(mut guard) = self.inner.lock() {
            if guard.free_list.len() < MAX_POOL_BUFFERS
                && guard.retained_bytes.saturating_add(bytes) <= MAX_POOL_RETAINED_BYTES
            {
                guard.retained_bytes += bytes;
                guard.peak_retained_bytes =
                    guard.peak_retained_bytes.max(guard.retained_bytes as u64);
                guard.free_list.push(buf);
            }
        }
    }

    pub(crate) fn stats(&self) -> BufferPoolStats {
        match self.inner.lock() {
            Ok(guard) => BufferPoolStats {
                retained_bytes: guard.retained_bytes as u64,
                peak_retained_bytes: guard.peak_retained_bytes,
                cached_buffers: guard.free_list.len(),
                reuse_hits: guard.reuse_hits,
                alloc_misses: guard.alloc_misses,
            },
            Err(_) => BufferPoolStats::default(),
        }
    }
}

/// Shared, read-only FP32 activation buffer that returns its `Vec<f32>` to
/// its owning [`CpuBufferPool`] on drop when created by `CpuBackend`.
#[derive(Debug)]
pub(crate) struct PooledBuffer {
    data: Vec<f32>,
    pool: Option<Weak<CpuBufferPool>>,
}

impl PooledBuffer {
    pub(crate) fn unpooled(data: Vec<f32>) -> Arc<Self> {
        Arc::new(Self { data, pool: None })
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[f32] {
        &self.data
    }
}

impl Deref for PooledBuffer {
    type Target = [f32];

    #[inline]
    fn deref(&self) -> &[f32] {
        &self.data
    }
}

impl Drop for PooledBuffer {
    fn drop(&mut self) {
        if let Some(weak) = &self.pool {
            if let Some(pool) = weak.upgrade() {
                let buf = std::mem::take(&mut self.data);
                pool.return_buffer(buf);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buffer_pool_recycles_within_bounds_and_drops_oversized() {
        let pool = CpuBufferPool::new();
        {
            let (mut v, fresh) = pool.checkout_zeroed(1024);
            assert!(fresh);
            v[0] = 42.0;
            let handle = pool.wrap(v);
            assert_eq!(handle[0], 42.0);
        }
        let st1 = pool.stats();
        assert_eq!(st1.cached_buffers, 1);
        assert_eq!(st1.alloc_misses, 1);

        // Second checkout of the same size reuses the buffer zeroed.
        let (v2, fresh2) = pool.checkout_zeroed(1024);
        assert!(!fresh2);
        assert_eq!(v2[0], 0.0);
        assert_eq!(pool.stats().reuse_hits, 1);

        // Oversized buffer (> MAX_SINGLE_POOLED_BYTES) is dropped instead of pinned.
        let big_len = (MAX_SINGLE_POOLED_BYTES / 4) + 1024;
        {
            let (big, fresh) = pool.checkout_zeroed(big_len);
            assert!(fresh);
            let _handle = pool.wrap(big);
        }
        assert_eq!(pool.stats().cached_buffers, 0);
        assert!(pool.stats().retained_bytes <= MAX_POOL_RETAINED_BYTES as u64);
    }
}
