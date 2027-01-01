//! In-flight resource retention and deferred-release reclamation helpers (`0` unsafe blocks).
//!
//! Guarantees that GPU resources (buffers, allocations, staging leases,
//! descriptor sets, pipelines) remain alive until the GPU submission referencing
//! them completes, even if external application handles are dropped earlier.

use std::collections::VecDeque;

/// Submission-keyed deferred resource reclamation queue (pure safe Rust, unit-testable
/// independently of Vulkan hardware).
#[derive(Debug)]
pub struct DeferredReleaseQueue<T> {
    entries: VecDeque<DeferredEntry<T>>,
    retained_bytes: u64,
    peak_retained_bytes: u64,
    reclaimed_count: u64,
}

#[derive(Debug)]
struct DeferredEntry<T> {
    submission_id: u64,
    bytes: u64,
    resource: T,
}

impl<T> Default for DeferredReleaseQueue<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> DeferredReleaseQueue<T> {
    pub fn new() -> Self {
        Self {
            entries: VecDeque::new(),
            retained_bytes: 0,
            peak_retained_bytes: 0,
            reclaimed_count: 0,
        }
    }

    /// Defer dropping `resource` until `submission_id` has completed.
    pub fn defer(&mut self, submission_id: u64, bytes: u64, resource: T) {
        self.retained_bytes = self.retained_bytes.saturating_add(bytes);
        self.peak_retained_bytes = self.peak_retained_bytes.max(self.retained_bytes);
        self.entries.push_back(DeferredEntry {
            submission_id,
            bytes,
            resource,
        });
    }

    /// Reclaim all entries whose `submission_id <= completed_submission_id`.
    /// Returns the number of reclaimed resources.
    pub fn reclaim_up_to(&mut self, completed_submission_id: u64) -> usize {
        let mut reclaimed = 0usize;
        let mut remaining = VecDeque::with_capacity(self.entries.len());
        while let Some(entry) = self.entries.pop_front() {
            if entry.submission_id <= completed_submission_id {
                self.retained_bytes = self.retained_bytes.saturating_sub(entry.bytes);
                drop(entry.resource);
                reclaimed += 1;
                self.reclaimed_count += 1;
            } else {
                remaining.push_back(entry);
            }
        }
        self.entries = remaining;
        reclaimed
    }

    /// Reclaim entries strictly matching one specific `submission_id`.
    pub fn reclaim_submission(&mut self, submission_id: u64) -> usize {
        let mut reclaimed = 0usize;
        let mut remaining = VecDeque::with_capacity(self.entries.len());
        while let Some(entry) = self.entries.pop_front() {
            if entry.submission_id == submission_id {
                self.retained_bytes = self.retained_bytes.saturating_sub(entry.bytes);
                drop(entry.resource);
                reclaimed += 1;
                self.reclaimed_count += 1;
            } else {
                remaining.push_back(entry);
            }
        }
        self.entries = remaining;
        reclaimed
    }

    /// Reclaim all entries (valid only after all GPU work has completed or device is lost/idle).
    pub fn reclaim_all(&mut self) -> usize {
        let mut reclaimed = 0usize;
        while let Some(entry) = self.entries.pop_front() {
            self.retained_bytes = self.retained_bytes.saturating_sub(entry.bytes);
            drop(entry.resource);
            reclaimed += 1;
            self.reclaimed_count += 1;
        }
        reclaimed
    }

    pub fn pending_count(&self) -> usize {
        self.entries.len()
    }

    pub fn retained_bytes(&self) -> u64 {
        self.retained_bytes
    }

    pub fn peak_retained_bytes(&self) -> u64 {
        self.peak_retained_bytes
    }

    pub fn total_reclaimed(&self) -> u64 {
        self.reclaimed_count
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    struct DropCounter(Arc<AtomicUsize>);
    impl Drop for DropCounter {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn deferred_release_queue_retains_until_submission_completion() {
        let drops = Arc::new(AtomicUsize::new(0));
        let mut q = DeferredReleaseQueue::new();

        q.defer(1, 1024, DropCounter(Arc::clone(&drops)));
        q.defer(2, 2048, DropCounter(Arc::clone(&drops)));
        q.defer(3, 4096, DropCounter(Arc::clone(&drops)));
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        assert_eq!(q.retained_bytes(), 7168);
        assert_eq!(q.pending_count(), 3);

        // Reclaiming submission 1 drops ONLY submission 1's resource.
        assert_eq!(q.reclaim_up_to(1), 1);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        assert_eq!(q.retained_bytes(), 6144);
        assert_eq!(q.pending_count(), 2);

        // Reclaiming submission 3 drops remaining resources and resets bytes to 0.
        assert_eq!(q.reclaim_up_to(3), 2);
        assert_eq!(drops.load(Ordering::SeqCst), 3);
        assert_eq!(q.retained_bytes(), 0);
        assert_eq!(q.peak_retained_bytes(), 7168);
        assert_eq!(q.total_reclaimed(), 3);
    }
}
