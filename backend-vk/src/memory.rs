//! Pure safe GPU memory topology, budget ledger, alignment arithmetic, and
//! non-coherent mapped-range calculations (`0` unsafe blocks).

use crate::capabilities::{VkMemoryHeapInfo, VkMemoryTypeInfo};
use crate::config::{VkMemoryBudgetConfig, DEFAULT_MAX_SCRATCH_BYTES};
use crate::error::{VkBackendError, VkResult};
use serde::{Deserialize, Serialize};
use std::fmt;

/// Semantic ownership role of a [`crate::VkBuffer`] for separated memory & budget accounting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VkBufferRole {
    /// General compute/transfer buffer (Runtime 6A raw API default).
    #[default]
    General,
    /// Immutable device-resident model weight (`VkWeight`).
    ResidentWeight,
    /// Device-resident FP32 activation tensor (`VkTensor`).
    Activation,
    /// Bounded transient operator scratch (e.g., token IDs, temporary buffers).
    Scratch,
    /// Bounded host-visible staging buffer (`VkStagingPool`).
    Staging,
    /// Device-resident FP32 KV cache buffer (`VkKvCache`).
    KvCache,
}

/// Logical memory placement category requested by an engine buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VkMemoryLocation {
    /// Optimal GPU-resident compute buffer (prefers `DEVICE_LOCAL` VRAM on discrete GPUs).
    DeviceLocal,
    /// Host-to-device staging buffer (`HOST_VISIBLE`, prefers `HOST_COHERENT`).
    UploadStaging,
    /// Device-to-host readback staging buffer (`HOST_VISIBLE`, prefers `HOST_CACHED`).
    ReadbackStaging,
    /// Host-visible compute-accessible buffer (for small shared/direct buffers).
    HostVisibleCompute,
}

impl VkMemoryLocation {
    pub const fn is_staging(self) -> bool {
        matches!(self, Self::UploadStaging | Self::ReadbackStaging)
    }

    pub const fn requires_host_visible(self) -> bool {
        !matches!(self, Self::DeviceLocal)
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DeviceLocal => "device_local",
            Self::UploadStaging => "upload_staging",
            Self::ReadbackStaging => "readback_staging",
            Self::HostVisibleCompute => "host_visible_compute",
        }
    }
}

impl fmt::Display for VkMemoryLocation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Checked alignment rounding (`ceil(value / alignment) * alignment`).
pub fn align_up(value: u64, alignment: u64) -> VkResult<u64> {
    if alignment <= 1 {
        return Ok(value);
    }
    let rem = value % alignment;
    if rem == 0 {
        Ok(value)
    } else {
        value
            .checked_add(alignment - rem)
            .ok_or(VkBackendError::ArithmeticOverflow { op: "align_up" })
    }
}

/// Greatest common divisor for checked alignment composition.
fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Checked least common multiple of two alignments (treats `0` as `1`).
pub fn lcm_alignment(a: u64, b: u64) -> VkResult<u64> {
    let a = a.max(1);
    let b = b.max(1);
    let g = gcd_u64(a, b);
    (a / g)
        .checked_mul(b)
        .ok_or(VkBackendError::ArithmeticOverflow {
            op: "lcm_alignment",
        })
}

/// Validated, atom-aligned byte range for `vkFlushMappedMemoryRanges` /
/// `vkInvalidateMappedMemoryRanges`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AlignedNonCoherentRange {
    /// Offset relative to the start of the backing `VkDeviceMemory` allocation.
    pub offset: u64,
    /// Size in bytes (either a multiple of `non_coherent_atom_size` or clamped
    /// exactly to `allocation_size - offset`, satisfying Vulkan VUID 01390).
    pub size: u64,
}

/// Compute a spec-valid non-coherent flush/invalidate range for `[offset, offset + size)`
/// inside a backing `VkDeviceMemory` of length `allocation_size`.
///
/// Returns `Ok(None)` for empty (`size == 0`) operations so no invalid 0-byte
/// `VkMappedMemoryRange` is ever submitted.
pub fn align_non_coherent_range(
    offset: u64,
    size: u64,
    non_coherent_atom_size: u64,
    allocation_size: u64,
) -> VkResult<Option<AlignedNonCoherentRange>> {
    if size == 0 {
        if offset > allocation_size {
            return Err(VkBackendError::InvalidBufferRange {
                op: "align_non_coherent_range",
                message: format!(
                    "offset {offset} exceeds backing allocation size {allocation_size}"
                ),
            });
        }
        return Ok(None);
    }

    let end = offset
        .checked_add(size)
        .ok_or(VkBackendError::ArithmeticOverflow {
            op: "align_non_coherent_range",
        })?;
    if end > allocation_size {
        return Err(VkBackendError::InvalidBufferRange {
            op: "align_non_coherent_range",
            message: format!(
                "range [{offset}, {end}) exceeds backing allocation size {allocation_size}"
            ),
        });
    }

    let atom = non_coherent_atom_size.max(1);
    let aligned_start = (offset / atom) * atom;
    let aligned_end = match align_up(end, atom) {
        Ok(rounded) => rounded.min(allocation_size),
        Err(_) => allocation_size,
    };
    let aligned_size =
        aligned_end
            .checked_sub(aligned_start)
            .ok_or(VkBackendError::ArithmeticOverflow {
                op: "align_non_coherent_range",
            })?;

    Ok(Some(AlignedNonCoherentRange {
        offset: aligned_start,
        size: aligned_size,
    }))
}

/// Select the best supported Vulkan memory type matching `type_bits` and `location`.
///
/// Never hard-codes memory type indices; respects discrete VRAM vs unified memory
/// architectures cleanly.
pub fn select_memory_type(
    types: &[VkMemoryTypeInfo],
    type_bits: u32,
    location: VkMemoryLocation,
) -> VkResult<VkMemoryTypeInfo> {
    let eligible: Vec<VkMemoryTypeInfo> = types
        .iter()
        .copied()
        .filter(|mt| mt.index < 32 && (type_bits & (1u32 << mt.index)) != 0)
        .collect();

    if eligible.is_empty() {
        return Err(VkBackendError::DriverAllocationFailed {
            code: ash::vk::Result::ERROR_FEATURE_NOT_PRESENT.as_raw(),
            requested_bytes: 0,
            memory_type_index: u32::MAX,
            message: format!(
                "no Vulkan memory type matches memoryTypeBits=0x{type_bits:x} for {location}"
            ),
        });
    }

    let pick = match location {
        VkMemoryLocation::DeviceLocal => eligible
            .iter()
            .find(|m| m.device_local && !m.host_visible)
            .or_else(|| eligible.iter().find(|m| m.device_local))
            .or_else(|| eligible.first()),
        VkMemoryLocation::UploadStaging => eligible
            .iter()
            .find(|m| m.host_visible && m.host_coherent && !m.device_local && !m.host_cached)
            .or_else(|| {
                eligible
                    .iter()
                    .find(|m| m.host_visible && m.host_coherent && !m.device_local)
            })
            .or_else(|| eligible.iter().find(|m| m.host_visible && m.host_coherent))
            .or_else(|| eligible.iter().find(|m| m.host_visible)),
        VkMemoryLocation::ReadbackStaging => eligible
            .iter()
            .find(|m| m.host_visible && m.host_cached && m.host_coherent && !m.device_local)
            .or_else(|| {
                eligible
                    .iter()
                    .find(|m| m.host_visible && m.host_cached && m.host_coherent)
            })
            .or_else(|| eligible.iter().find(|m| m.host_visible && m.host_cached))
            .or_else(|| eligible.iter().find(|m| m.host_visible && m.host_coherent))
            .or_else(|| eligible.iter().find(|m| m.host_visible)),
        VkMemoryLocation::HostVisibleCompute => eligible
            .iter()
            .find(|m| m.device_local && m.host_visible && m.host_coherent)
            .or_else(|| eligible.iter().find(|m| m.host_visible && m.host_coherent))
            .or_else(|| eligible.iter().find(|m| m.host_visible)),
    };

    pick.copied().ok_or_else(|| {
        VkBackendError::DriverAllocationFailed {
            code: ash::vk::Result::ERROR_MEMORY_MAP_FAILED.as_raw(),
            requested_bytes: 0,
            memory_type_index: u32::MAX,
            message: format!(
                "no suitable Vulkan memory type available for {location} (type_bits=0x{type_bits:x})"
            ),
        }
    })
}

/// Per-physical-heap memory accounting snapshot (never double-counts unified heaps).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VkHeapAccounting {
    pub heap_index: u32,
    pub heap_size_bytes: u64,
    pub device_local: bool,
    pub live_suballocation_bytes: u64,
    pub backing_allocation_bytes: u64,
    pub advisory_driver_budget_bytes: Option<u64>,
    pub advisory_driver_usage_bytes: Option<u64>,
}

/// Engine-owned GPU memory diagnostics snapshot.
///
/// Tracks engine-owned Vulkan allocations separately from driver-internal memory.
/// Reusable pool capacity is explicitly distinguished from live logical allocations.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VkMemoryStats {
    /// Sum of logical buffer sizes requested by live buffers.
    pub logical_buffer_bytes: u64,
    /// Sum of aligned suballocation / dedicated bytes actively owned by live buffers.
    pub live_allocation_bytes: u64,
    /// Total bytes backed by live `VkDeviceMemory` slabs + dedicated allocations.
    pub backing_allocation_bytes: u64,
    /// Free capacity currently retained inside bounded slabs for fast reuse (not a leak).
    pub reusable_pool_bytes: u64,
    /// Difference between live aligned allocation bytes and logical requested bytes
    /// (alignment & non-coherent atom rounding overhead).
    pub alignment_overhead_bytes: u64,
    /// Peak `live_allocation_bytes` observed over the context lifetime.
    pub peak_live_allocation_bytes: u64,
    /// Peak `backing_allocation_bytes` observed over the context lifetime.
    pub peak_backing_allocation_bytes: u64,
    /// Live bytes placed on `DeviceLocal` memory category.
    pub device_local_bytes: u64,
    /// Live bytes placed on host-visible categories (including staging).
    pub host_visible_bytes: u64,
    /// Live bytes placed specifically on staging categories (`UploadStaging` + `ReadbackStaging`).
    pub staging_bytes: u64,
    /// Sum of logical payload bytes of unique resident `VkWeight` allocations.
    pub unique_resident_weight_logical_bytes: u64,
    /// Sum of physical aligned allocation bytes of unique resident `VkWeight` allocations.
    pub unique_resident_weight_physical_bytes: u64,
    /// Sum of logical bytes of currently allocated device-local KV cache buffers.
    pub kv_cache_logical_bytes: u64,
    /// Sum of physical aligned allocation bytes of currently allocated KV cache buffers.
    pub kv_cache_physical_bytes: u64,
    /// Peak `kv_cache_physical_bytes` observed (including growth migration overlap).
    pub peak_kv_cache_physical_bytes: u64,
    /// Sum of logical bytes of currently live activation (`VkTensor`) buffers.
    pub logical_activation_bytes: u64,
    /// Sum of physical aligned allocation bytes of currently live activation (`VkTensor`) buffers.
    pub physical_activation_allocation_bytes: u64,
    /// Peak `physical_activation_allocation_bytes` observed.
    pub peak_activation_allocation_bytes: u64,
    /// Currently live transient scratch allocation bytes.
    pub scratch_bytes: u64,
    /// Peak transient scratch allocation bytes observed.
    pub peak_scratch_bytes: u64,
    /// Configured engine hard budget ceiling for transient scratch bytes.
    pub budget_scratch_bytes: u64,
    /// Deduplicated bytes retained by recorded-but-unsubmitted command batches.
    pub recorded_unsubmitted_bytes: u64,
    /// Peak `recorded_unsubmitted_bytes` observed.
    pub peak_recorded_unsubmitted_bytes: u64,
    /// Deduplicated transient/non-weight bytes currently referenced by uncompleted GPU submissions.
    pub in_flight_transient_bytes: u64,
    /// Deduplicated already-resident weight bytes referenced by uncompleted GPU submissions.
    pub in_flight_resident_weight_bytes: u64,
    /// Deduplicated persistent KV cache bytes referenced by uncompleted GPU submissions.
    pub in_flight_kv_cache_bytes: u64,
    /// Number of times a single resident weight exceeding `max_in_flight_bytes` was admitted
    /// via the documented drain-and-isolate policy.
    pub isolated_oversized_weight_admissions: u64,
    /// Total deduplicated bytes currently referenced by uncompleted GPU submissions
    /// (`in_flight_transient_bytes + in_flight_resident_weight_bytes`).
    pub in_flight_bytes: u64,
    /// Peak `in_flight_bytes` observed over the context lifetime.
    pub peak_in_flight_bytes: u64,
    /// Bytes whose external user handles were dropped while still retained by in-flight GPU work.
    pub deferred_release_bytes: u64,
    /// Peak `deferred_release_bytes` observed.
    pub peak_deferred_release_bytes: u64,
    /// Number of currently live logical buffer allocations.
    pub allocation_count: u32,
    /// Peak live logical buffer allocations.
    pub peak_allocation_count: u32,
    /// Number of underlying driver `VkDeviceMemory` objects currently allocated.
    pub backing_vk_allocation_count: u32,
    /// Configured engine hard budget ceiling for device-local memory.
    pub budget_device_local_bytes: u64,
    /// Configured engine hard budget ceiling for host-visible memory.
    pub budget_host_visible_bytes: u64,
    /// Configured engine hard budget ceiling for staging memory.
    pub budget_staging_bytes: u64,
    /// Configured engine hard budget ceiling for in-flight memory.
    pub budget_in_flight_bytes: u64,
    /// Per-physical-heap accounting without double-counting UMA shared heaps.
    pub per_heap: Vec<VkHeapAccounting>,
}

/// Token proving a backing `VkDeviceMemory` budget reservation was admitted before
/// invoking `vkAllocateMemory`. Must be either committed or explicitly rolled back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BackingReservation {
    pub heap_index: u32,
    pub location: VkMemoryLocation,
    pub bytes: u64,
    pub counts_towards_device_local_budget: bool,
    pub counts_towards_host_visible_budget: bool,
    pub counts_towards_staging_budget: bool,
}

/// Pure safe accounting ledger enforcing configured GPU budgets and tracking
/// live allocations, reusable slabs, in-flight retention, and deferred release.
#[derive(Debug)]
pub struct VkBudgetLedger {
    config: VkMemoryBudgetConfig,
    max_scratch_bytes: u64,
    effective_max_allocations: u32,
    heaps: Vec<VkHeapAccounting>,

    logical_buffer_bytes: u64,
    live_allocation_bytes: u64,
    backing_allocation_bytes: u64,
    peak_live_allocation_bytes: u64,
    peak_backing_allocation_bytes: u64,

    // Budget category totals tracked on actual backing bytes so driver/slab
    // memory never silently exceeds configured engine limits.
    backing_device_local_bytes: u64,
    backing_host_visible_bytes: u64,
    backing_staging_bytes: u64,

    live_device_local_bytes: u64,
    live_host_visible_bytes: u64,
    live_staging_bytes: u64,

    unique_resident_weight_logical_bytes: u64,
    unique_resident_weight_physical_bytes: u64,
    kv_cache_logical_bytes: u64,
    kv_cache_physical_bytes: u64,
    peak_kv_cache_physical_bytes: u64,
    logical_activation_bytes: u64,
    physical_activation_allocation_bytes: u64,
    peak_activation_allocation_bytes: u64,
    scratch_bytes: u64,
    peak_scratch_bytes: u64,

    recorded_unsubmitted_bytes: u64,
    peak_recorded_unsubmitted_bytes: u64,

    in_flight_transient_bytes: u64,
    in_flight_resident_weight_bytes: u64,
    in_flight_kv_cache_bytes: u64,
    isolated_oversized_weight_admissions: u64,
    in_flight_bytes: u64,
    peak_in_flight_bytes: u64,
    deferred_release_bytes: u64,
    peak_deferred_release_bytes: u64,

    live_allocation_count: u32,
    peak_allocation_count: u32,
    backing_vk_allocation_count: u32,
}

impl VkBudgetLedger {
    pub fn new(
        config: VkMemoryBudgetConfig,
        device_heaps: &[VkMemoryHeapInfo],
        device_max_memory_allocations: u32,
    ) -> Self {
        Self::with_scratch_budget(
            config,
            DEFAULT_MAX_SCRATCH_BYTES,
            device_heaps,
            device_max_memory_allocations,
        )
    }

    pub fn with_scratch_budget(
        config: VkMemoryBudgetConfig,
        max_scratch_bytes: u64,
        device_heaps: &[VkMemoryHeapInfo],
        device_max_memory_allocations: u32,
    ) -> Self {
        let effective_max_allocations = config
            .max_allocation_count
            .min(device_max_memory_allocations.max(1));
        let heaps = device_heaps
            .iter()
            .map(|h| VkHeapAccounting {
                heap_index: h.index,
                heap_size_bytes: h.size_bytes,
                device_local: h.device_local,
                live_suballocation_bytes: 0,
                backing_allocation_bytes: 0,
                advisory_driver_budget_bytes: h.advisory_budget_bytes,
                advisory_driver_usage_bytes: h.advisory_usage_bytes,
            })
            .collect();
        Self {
            config,
            max_scratch_bytes: max_scratch_bytes.max(1),
            effective_max_allocations,
            heaps,
            logical_buffer_bytes: 0,
            live_allocation_bytes: 0,
            backing_allocation_bytes: 0,
            peak_live_allocation_bytes: 0,
            peak_backing_allocation_bytes: 0,
            backing_device_local_bytes: 0,
            backing_host_visible_bytes: 0,
            backing_staging_bytes: 0,
            live_device_local_bytes: 0,
            live_host_visible_bytes: 0,
            live_staging_bytes: 0,
            unique_resident_weight_logical_bytes: 0,
            unique_resident_weight_physical_bytes: 0,
            kv_cache_logical_bytes: 0,
            kv_cache_physical_bytes: 0,
            peak_kv_cache_physical_bytes: 0,
            logical_activation_bytes: 0,
            physical_activation_allocation_bytes: 0,
            peak_activation_allocation_bytes: 0,
            scratch_bytes: 0,
            peak_scratch_bytes: 0,
            recorded_unsubmitted_bytes: 0,
            peak_recorded_unsubmitted_bytes: 0,
            in_flight_transient_bytes: 0,
            in_flight_resident_weight_bytes: 0,
            in_flight_kv_cache_bytes: 0,
            isolated_oversized_weight_admissions: 0,
            in_flight_bytes: 0,
            peak_in_flight_bytes: 0,
            deferred_release_bytes: 0,
            peak_deferred_release_bytes: 0,
            live_allocation_count: 0,
            peak_allocation_count: 0,
            backing_vk_allocation_count: 0,
        }
    }

    pub fn config(&self) -> &VkMemoryBudgetConfig {
        &self.config
    }

    pub fn effective_max_allocations(&self) -> u32 {
        self.effective_max_allocations
    }

    /// Reserve budget for a new backing `VkDeviceMemory` allocation BEFORE calling the driver.
    pub fn reserve_backing(
        &mut self,
        heap_index: u32,
        location: VkMemoryLocation,
        bytes: u64,
    ) -> VkResult<BackingReservation> {
        if self.backing_vk_allocation_count >= self.effective_max_allocations {
            return Err(VkBackendError::AllocationCountExceeded {
                current: self.backing_vk_allocation_count,
                max: self.effective_max_allocations,
            });
        }

        // Classify budget buckets strictly by logical placement (never double-counting
        // a unified UMA heap into both device_local AND host_visible simultaneously).
        let counts_dl = matches!(location, VkMemoryLocation::DeviceLocal);
        let counts_hv = !counts_dl;
        let counts_staging = location.is_staging();

        if counts_dl {
            let next = self.backing_device_local_bytes.checked_add(bytes).ok_or(
                VkBackendError::ArithmeticOverflow {
                    op: "reserve_backing.device_local",
                },
            )?;
            if next > self.config.max_device_local_bytes {
                return Err(VkBackendError::BudgetExceeded {
                    category: "device_local",
                    requested_bytes: bytes,
                    current_bytes: self.backing_device_local_bytes,
                    budget_bytes: self.config.max_device_local_bytes,
                });
            }
        }
        if counts_hv {
            let next = self.backing_host_visible_bytes.checked_add(bytes).ok_or(
                VkBackendError::ArithmeticOverflow {
                    op: "reserve_backing.host_visible",
                },
            )?;
            if next > self.config.max_host_visible_bytes {
                return Err(VkBackendError::BudgetExceeded {
                    category: "host_visible",
                    requested_bytes: bytes,
                    current_bytes: self.backing_host_visible_bytes,
                    budget_bytes: self.config.max_host_visible_bytes,
                });
            }
        }
        if counts_staging {
            let next = self.backing_staging_bytes.checked_add(bytes).ok_or(
                VkBackendError::ArithmeticOverflow {
                    op: "reserve_backing.staging",
                },
            )?;
            if next > self.config.max_staging_bytes {
                return Err(VkBackendError::BudgetExceeded {
                    category: "staging",
                    requested_bytes: bytes,
                    current_bytes: self.backing_staging_bytes,
                    budget_bytes: self.config.max_staging_bytes,
                });
            }
        }

        let next_total = self.backing_allocation_bytes.checked_add(bytes).ok_or(
            VkBackendError::ArithmeticOverflow {
                op: "reserve_backing.total",
            },
        )?;

        // Commit reservation optimistically (rolled back via `rollback_backing` if driver fails).
        self.backing_vk_allocation_count += 1;
        self.backing_allocation_bytes = next_total;
        self.peak_backing_allocation_bytes = self
            .peak_backing_allocation_bytes
            .max(self.backing_allocation_bytes);
        if counts_dl {
            self.backing_device_local_bytes += bytes;
        }
        if counts_hv {
            self.backing_host_visible_bytes += bytes;
        }
        if counts_staging {
            self.backing_staging_bytes += bytes;
        }
        if let Some(h) = self.heaps.get_mut(heap_index as usize) {
            h.backing_allocation_bytes = h.backing_allocation_bytes.saturating_add(bytes);
        }

        Ok(BackingReservation {
            heap_index,
            location,
            bytes,
            counts_towards_device_local_budget: counts_dl,
            counts_towards_host_visible_budget: counts_hv,
            counts_towards_staging_budget: counts_staging,
        })
    }

    /// Roll back or release a previously reserved backing `VkDeviceMemory` block.
    pub fn release_backing(&mut self, res: BackingReservation) {
        self.backing_vk_allocation_count = self.backing_vk_allocation_count.saturating_sub(1);
        self.backing_allocation_bytes = self.backing_allocation_bytes.saturating_sub(res.bytes);
        if res.counts_towards_device_local_budget {
            self.backing_device_local_bytes =
                self.backing_device_local_bytes.saturating_sub(res.bytes);
        }
        if res.counts_towards_host_visible_budget {
            self.backing_host_visible_bytes =
                self.backing_host_visible_bytes.saturating_sub(res.bytes);
        }
        if res.counts_towards_staging_budget {
            self.backing_staging_bytes = self.backing_staging_bytes.saturating_sub(res.bytes);
        }
        if let Some(h) = self.heaps.get_mut(res.heap_index as usize) {
            h.backing_allocation_bytes = h.backing_allocation_bytes.saturating_sub(res.bytes);
        }
    }

    /// Record a live suballocation (or dedicated allocation) checked out by a buffer.
    pub fn record_live_allocation(
        &mut self,
        heap_index: u32,
        location: VkMemoryLocation,
        logical_bytes: u64,
        aligned_bytes: u64,
    ) -> VkResult<()> {
        self.record_live_allocation_with_role(
            heap_index,
            location,
            VkBufferRole::General,
            logical_bytes,
            aligned_bytes,
        )
    }

    /// Record a live suballocation with semantic role accounting and scratch budget enforcement.
    pub fn record_live_allocation_with_role(
        &mut self,
        heap_index: u32,
        location: VkMemoryLocation,
        role: VkBufferRole,
        logical_bytes: u64,
        aligned_bytes: u64,
    ) -> VkResult<()> {
        if self.live_allocation_count >= self.config.max_allocation_count {
            return Err(VkBackendError::AllocationCountExceeded {
                current: self.live_allocation_count,
                max: self.config.max_allocation_count,
            });
        }
        if role == VkBufferRole::Scratch {
            let next_scratch = self.scratch_bytes.checked_add(aligned_bytes).ok_or(
                VkBackendError::ArithmeticOverflow {
                    op: "record_live_allocation.scratch",
                },
            )?;
            if next_scratch > self.max_scratch_bytes {
                return Err(VkBackendError::BudgetExceeded {
                    category: "scratch",
                    requested_bytes: aligned_bytes,
                    current_bytes: self.scratch_bytes,
                    budget_bytes: self.max_scratch_bytes,
                });
            }
        }
        let next_live = self
            .live_allocation_bytes
            .checked_add(aligned_bytes)
            .ok_or(VkBackendError::ArithmeticOverflow {
                op: "record_live_allocation",
            })?;
        self.live_allocation_count += 1;
        self.peak_allocation_count = self.peak_allocation_count.max(self.live_allocation_count);
        self.logical_buffer_bytes = self.logical_buffer_bytes.saturating_add(logical_bytes);
        self.live_allocation_bytes = next_live;
        self.peak_live_allocation_bytes = self.peak_live_allocation_bytes.max(next_live);

        match role {
            VkBufferRole::ResidentWeight => {
                self.unique_resident_weight_logical_bytes = self
                    .unique_resident_weight_logical_bytes
                    .saturating_add(logical_bytes);
                self.unique_resident_weight_physical_bytes = self
                    .unique_resident_weight_physical_bytes
                    .saturating_add(aligned_bytes);
            }
            VkBufferRole::KvCache => {
                self.kv_cache_logical_bytes =
                    self.kv_cache_logical_bytes.saturating_add(logical_bytes);
                self.kv_cache_physical_bytes =
                    self.kv_cache_physical_bytes.saturating_add(aligned_bytes);
                self.peak_kv_cache_physical_bytes = self
                    .peak_kv_cache_physical_bytes
                    .max(self.kv_cache_physical_bytes);
            }
            VkBufferRole::Activation => {
                self.logical_activation_bytes =
                    self.logical_activation_bytes.saturating_add(logical_bytes);
                self.physical_activation_allocation_bytes = self
                    .physical_activation_allocation_bytes
                    .saturating_add(aligned_bytes);
                self.peak_activation_allocation_bytes = self
                    .peak_activation_allocation_bytes
                    .max(self.physical_activation_allocation_bytes);
            }
            VkBufferRole::Scratch => {
                self.scratch_bytes = self.scratch_bytes.saturating_add(aligned_bytes);
                self.peak_scratch_bytes = self.peak_scratch_bytes.max(self.scratch_bytes);
            }
            VkBufferRole::General | VkBufferRole::Staging => {}
        }

        match location {
            VkMemoryLocation::DeviceLocal => {
                self.live_device_local_bytes =
                    self.live_device_local_bytes.saturating_add(aligned_bytes);
            }
            VkMemoryLocation::UploadStaging | VkMemoryLocation::ReadbackStaging => {
                self.live_host_visible_bytes =
                    self.live_host_visible_bytes.saturating_add(aligned_bytes);
                self.live_staging_bytes = self.live_staging_bytes.saturating_add(aligned_bytes);
            }
            VkMemoryLocation::HostVisibleCompute => {
                self.live_host_visible_bytes =
                    self.live_host_visible_bytes.saturating_add(aligned_bytes);
            }
        }
        if let Some(h) = self.heaps.get_mut(heap_index as usize) {
            h.live_suballocation_bytes = h.live_suballocation_bytes.saturating_add(aligned_bytes);
        }
        Ok(())
    }

    /// Release a previously recorded live suballocation when a buffer is destroyed.
    pub fn release_live_allocation(
        &mut self,
        heap_index: u32,
        location: VkMemoryLocation,
        logical_bytes: u64,
        aligned_bytes: u64,
    ) {
        self.release_live_allocation_with_role(
            heap_index,
            location,
            VkBufferRole::General,
            logical_bytes,
            aligned_bytes,
        );
    }

    pub fn release_live_allocation_with_role(
        &mut self,
        heap_index: u32,
        location: VkMemoryLocation,
        role: VkBufferRole,
        logical_bytes: u64,
        aligned_bytes: u64,
    ) {
        self.live_allocation_count = self.live_allocation_count.saturating_sub(1);
        self.logical_buffer_bytes = self.logical_buffer_bytes.saturating_sub(logical_bytes);
        self.live_allocation_bytes = self.live_allocation_bytes.saturating_sub(aligned_bytes);

        match role {
            VkBufferRole::ResidentWeight => {
                self.unique_resident_weight_logical_bytes = self
                    .unique_resident_weight_logical_bytes
                    .saturating_sub(logical_bytes);
                self.unique_resident_weight_physical_bytes = self
                    .unique_resident_weight_physical_bytes
                    .saturating_sub(aligned_bytes);
            }
            VkBufferRole::KvCache => {
                self.kv_cache_logical_bytes =
                    self.kv_cache_logical_bytes.saturating_sub(logical_bytes);
                self.kv_cache_physical_bytes =
                    self.kv_cache_physical_bytes.saturating_sub(aligned_bytes);
            }
            VkBufferRole::Activation => {
                self.logical_activation_bytes =
                    self.logical_activation_bytes.saturating_sub(logical_bytes);
                self.physical_activation_allocation_bytes = self
                    .physical_activation_allocation_bytes
                    .saturating_sub(aligned_bytes);
            }
            VkBufferRole::Scratch => {
                self.scratch_bytes = self.scratch_bytes.saturating_sub(aligned_bytes);
            }
            VkBufferRole::General | VkBufferRole::Staging => {}
        }

        match location {
            VkMemoryLocation::DeviceLocal => {
                self.live_device_local_bytes =
                    self.live_device_local_bytes.saturating_sub(aligned_bytes);
            }
            VkMemoryLocation::UploadStaging | VkMemoryLocation::ReadbackStaging => {
                self.live_host_visible_bytes =
                    self.live_host_visible_bytes.saturating_sub(aligned_bytes);
                self.live_staging_bytes = self.live_staging_bytes.saturating_sub(aligned_bytes);
            }
            VkMemoryLocation::HostVisibleCompute => {
                self.live_host_visible_bytes =
                    self.live_host_visible_bytes.saturating_sub(aligned_bytes);
            }
        }
        if let Some(h) = self.heaps.get_mut(heap_index as usize) {
            h.live_suballocation_bytes = h.live_suballocation_bytes.saturating_sub(aligned_bytes);
        }
    }

    /// Track deduplicated bytes retained by recorded-but-unsubmitted commands.
    pub fn add_recorded_unsubmitted(&mut self, bytes: u64) {
        self.recorded_unsubmitted_bytes = self.recorded_unsubmitted_bytes.saturating_add(bytes);
        self.peak_recorded_unsubmitted_bytes = self
            .peak_recorded_unsubmitted_bytes
            .max(self.recorded_unsubmitted_bytes);
    }

    /// Release deduplicated recorded-but-unsubmitted retention bytes.
    pub fn remove_recorded_unsubmitted(&mut self, bytes: u64) {
        self.recorded_unsubmitted_bytes = self.recorded_unsubmitted_bytes.saturating_sub(bytes);
    }

    /// Reserve in-flight retention bytes when a buffer enters an uncompleted GPU submission.
    pub fn add_in_flight(&mut self, bytes: u64) -> VkResult<()> {
        self.add_in_flight_with_role(bytes, VkBufferRole::General, false)
    }

    /// Role-aware in-flight budget accounting.
    ///
    /// - Transient/general buffers (`General`, `Activation`, `Scratch`, `Staging`) are ALWAYS
    ///   strictly bounded by `max_in_flight_bytes`.
    /// - Resident immutable weights (`ResidentWeight`, already admitted against
    ///   `max_device_local_bytes`) are deduplicated and bounded by `max_in_flight_bytes`
    ///   alongside transient bytes; when a single resident weight legitimately exceeds
    ///   `max_in_flight_bytes`, callers may set `allow_isolated_oversized_weight = true`
    ///   ONLY after draining all prior submissions so the oversized weight executes in
    ///   isolation while transient memory stays strictly within budget.
    pub fn add_in_flight_with_role(
        &mut self,
        bytes: u64,
        role: VkBufferRole,
        allow_isolated_oversized_weight: bool,
    ) -> VkResult<()> {
        let next_total =
            self.in_flight_bytes
                .checked_add(bytes)
                .ok_or(VkBackendError::ArithmeticOverflow {
                    op: "add_in_flight",
                })?;

        match role {
            VkBufferRole::ResidentWeight => {
                if next_total > self.config.max_in_flight_bytes {
                    if allow_isolated_oversized_weight
                        && self.in_flight_transient_bytes <= self.config.max_in_flight_bytes
                    {
                        if bytes > self.config.max_in_flight_bytes {
                            self.isolated_oversized_weight_admissions += 1;
                        }
                    } else {
                        return Err(VkBackendError::BudgetExceeded {
                            category: "in_flight",
                            requested_bytes: bytes,
                            current_bytes: self.in_flight_bytes,
                            budget_bytes: self.config.max_in_flight_bytes,
                        });
                    }
                }
                self.in_flight_resident_weight_bytes =
                    self.in_flight_resident_weight_bytes.saturating_add(bytes);
            }
            VkBufferRole::KvCache => {
                // Persistent device-local KV cache buffers are already admitted against both
                // `max_kv_cache_bytes` and `max_device_local_bytes`; do not conflate them with
                // transient activation/staging pressure while still tracking exact in-flight bytes.
                if self.in_flight_transient_bytes > self.config.max_in_flight_bytes {
                    return Err(VkBackendError::BudgetExceeded {
                        category: "in_flight",
                        requested_bytes: bytes,
                        current_bytes: self.in_flight_transient_bytes,
                        budget_bytes: self.config.max_in_flight_bytes,
                    });
                }
                self.in_flight_kv_cache_bytes = self.in_flight_kv_cache_bytes.saturating_add(bytes);
            }
            _ => {
                let next_transient = self.in_flight_transient_bytes.checked_add(bytes).ok_or(
                    VkBackendError::ArithmeticOverflow {
                        op: "add_in_flight.transient",
                    },
                )?;
                let has_persistent =
                    self.in_flight_resident_weight_bytes > 0 || self.in_flight_kv_cache_bytes > 0;
                if next_transient > self.config.max_in_flight_bytes
                    || (!allow_isolated_oversized_weight
                        && !has_persistent
                        && next_total > self.config.max_in_flight_bytes)
                {
                    return Err(VkBackendError::BudgetExceeded {
                        category: "in_flight",
                        requested_bytes: bytes,
                        current_bytes: self.in_flight_bytes,
                        budget_bytes: self.config.max_in_flight_bytes,
                    });
                }
                self.in_flight_transient_bytes = next_transient;
            }
        }
        self.in_flight_bytes = next_total;
        self.peak_in_flight_bytes = self.peak_in_flight_bytes.max(next_total);
        Ok(())
    }

    /// Release in-flight retention bytes when a GPU submission finishes.
    pub fn remove_in_flight(&mut self, bytes: u64) {
        self.remove_in_flight_with_role(bytes, VkBufferRole::General);
    }

    pub fn remove_in_flight_with_role(&mut self, bytes: u64, role: VkBufferRole) {
        match role {
            VkBufferRole::ResidentWeight => {
                self.in_flight_resident_weight_bytes =
                    self.in_flight_resident_weight_bytes.saturating_sub(bytes);
            }
            VkBufferRole::KvCache => {
                self.in_flight_kv_cache_bytes = self.in_flight_kv_cache_bytes.saturating_sub(bytes);
            }
            _ => {
                self.in_flight_transient_bytes =
                    self.in_flight_transient_bytes.saturating_sub(bytes);
            }
        }
        self.in_flight_bytes = self
            .in_flight_transient_bytes
            .saturating_add(self.in_flight_resident_weight_bytes)
            .saturating_add(self.in_flight_kv_cache_bytes);
    }

    /// Record bytes whose external handles dropped while retained in flight.
    pub fn add_deferred_release(&mut self, bytes: u64) {
        self.deferred_release_bytes = self.deferred_release_bytes.saturating_add(bytes);
        self.peak_deferred_release_bytes = self
            .peak_deferred_release_bytes
            .max(self.deferred_release_bytes);
    }

    /// Release deferred-release bytes once the retaining submission finishes.
    pub fn remove_deferred_release(&mut self, bytes: u64) {
        self.deferred_release_bytes = self.deferred_release_bytes.saturating_sub(bytes);
    }

    /// Refresh driver-reported advisory budgets (from `VK_EXT_memory_budget`).
    pub fn update_advisory_budgets(&mut self, advisory: &[(u64, u64)]) {
        for (i, &(budget, usage)) in advisory.iter().enumerate() {
            if let Some(h) = self.heaps.get_mut(i) {
                h.advisory_driver_budget_bytes = Some(budget);
                h.advisory_driver_usage_bytes = Some(usage);
            }
        }
    }

    /// Remaining backing budget headroom for `location`.
    pub fn remaining_budget_for(&self, location: VkMemoryLocation) -> u64 {
        match location {
            VkMemoryLocation::DeviceLocal => self
                .config
                .max_device_local_bytes
                .saturating_sub(self.backing_device_local_bytes),
            VkMemoryLocation::UploadStaging | VkMemoryLocation::ReadbackStaging => {
                let hv = self
                    .config
                    .max_host_visible_bytes
                    .saturating_sub(self.backing_host_visible_bytes);
                let st = self
                    .config
                    .max_staging_bytes
                    .saturating_sub(self.backing_staging_bytes);
                hv.min(st)
            }
            VkMemoryLocation::HostVisibleCompute => self
                .config
                .max_host_visible_bytes
                .saturating_sub(self.backing_host_visible_bytes),
        }
    }

    pub fn snapshot(&self) -> VkMemoryStats {
        VkMemoryStats {
            logical_buffer_bytes: self.logical_buffer_bytes,
            live_allocation_bytes: self.live_allocation_bytes,
            backing_allocation_bytes: self.backing_allocation_bytes,
            reusable_pool_bytes: self
                .backing_allocation_bytes
                .saturating_sub(self.live_allocation_bytes),
            alignment_overhead_bytes: self
                .live_allocation_bytes
                .saturating_sub(self.logical_buffer_bytes),
            peak_live_allocation_bytes: self.peak_live_allocation_bytes,
            peak_backing_allocation_bytes: self.peak_backing_allocation_bytes,
            device_local_bytes: self.live_device_local_bytes,
            host_visible_bytes: self.live_host_visible_bytes,
            staging_bytes: self.live_staging_bytes,
            unique_resident_weight_logical_bytes: self.unique_resident_weight_logical_bytes,
            unique_resident_weight_physical_bytes: self.unique_resident_weight_physical_bytes,
            kv_cache_logical_bytes: self.kv_cache_logical_bytes,
            kv_cache_physical_bytes: self.kv_cache_physical_bytes,
            peak_kv_cache_physical_bytes: self.peak_kv_cache_physical_bytes,
            logical_activation_bytes: self.logical_activation_bytes,
            physical_activation_allocation_bytes: self.physical_activation_allocation_bytes,
            peak_activation_allocation_bytes: self.peak_activation_allocation_bytes,
            scratch_bytes: self.scratch_bytes,
            peak_scratch_bytes: self.peak_scratch_bytes,
            budget_scratch_bytes: self.max_scratch_bytes,
            recorded_unsubmitted_bytes: self.recorded_unsubmitted_bytes,
            peak_recorded_unsubmitted_bytes: self.peak_recorded_unsubmitted_bytes,
            in_flight_transient_bytes: self.in_flight_transient_bytes,
            in_flight_resident_weight_bytes: self.in_flight_resident_weight_bytes,
            in_flight_kv_cache_bytes: self.in_flight_kv_cache_bytes,
            isolated_oversized_weight_admissions: self.isolated_oversized_weight_admissions,
            in_flight_bytes: self.in_flight_bytes,
            peak_in_flight_bytes: self.peak_in_flight_bytes,
            deferred_release_bytes: self.deferred_release_bytes,
            peak_deferred_release_bytes: self.peak_deferred_release_bytes,
            allocation_count: self.live_allocation_count,
            peak_allocation_count: self.peak_allocation_count,
            backing_vk_allocation_count: self.backing_vk_allocation_count,
            budget_device_local_bytes: self.config.max_device_local_bytes,
            budget_host_visible_bytes: self.config.max_host_visible_bytes,
            budget_staging_bytes: self.config.max_staging_bytes,
            budget_in_flight_bytes: self.config.max_in_flight_bytes,
            per_heap: self.heaps.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn align_up_and_lcm_handle_boundaries_and_overflow() {
        assert_eq!(align_up(0, 64).unwrap(), 0);
        assert_eq!(align_up(1, 64).unwrap(), 64);
        assert_eq!(align_up(64, 64).unwrap(), 64);
        assert_eq!(align_up(65, 64).unwrap(), 128);
        assert_eq!(align_up(17, 1).unwrap(), 17);
        assert_eq!(align_up(17, 0).unwrap(), 17);
        assert!(matches!(
            align_up(u64::MAX, 64),
            Err(VkBackendError::ArithmeticOverflow { .. })
        ));
        assert_eq!(lcm_alignment(16, 64).unwrap(), 64);
        assert_eq!(lcm_alignment(24, 64).unwrap(), 192);
        assert!(matches!(
            lcm_alignment(u64::MAX, 2),
            Err(VkBackendError::ArithmeticOverflow { .. })
        ));
    }

    #[test]
    fn non_coherent_range_alignment_clamps_to_allocation_end_and_detects_overflow() {
        // Zero-length is a validated no-op.
        assert_eq!(align_non_coherent_range(64, 0, 64, 256).unwrap(), None);
        // Unaligned subrange inside allocation rounds outward to atom multiples.
        let r = align_non_coherent_range(10, 20, 64, 256).unwrap().unwrap();
        assert_eq!(
            r,
            AlignedNonCoherentRange {
                offset: 0,
                size: 64
            }
        );

        let r2 = align_non_coherent_range(60, 10, 64, 256).unwrap().unwrap();
        assert_eq!(
            r2,
            AlignedNonCoherentRange {
                offset: 0,
                size: 128
            }
        );

        // Allocation whose end is not a multiple of atom_size clamps cleanly to allocation_size!
        let r3 = align_non_coherent_range(130, 20, 64, 150).unwrap().unwrap();
        assert_eq!(
            r3,
            AlignedNonCoherentRange {
                offset: 128,
                size: 22
            }
        );
        assert_eq!(r3.offset + r3.size, 150);

        // Out-of-bounds and overflow rejected.
        assert!(matches!(
            align_non_coherent_range(100, 100, 64, 150),
            Err(VkBackendError::InvalidBufferRange { .. })
        ));
        assert!(matches!(
            align_non_coherent_range(u64::MAX - 4, 16, 64, u64::MAX),
            Err(VkBackendError::ArithmeticOverflow { .. })
        ));
    }

    #[test]
    fn memory_type_selection_handles_discrete_and_uma_and_non_coherent() {
        let discrete_types = vec![
            VkMemoryTypeInfo {
                index: 0,
                heap_index: 0,
                device_local: true,
                host_visible: false,
                host_coherent: false,
                host_cached: false,
            },
            VkMemoryTypeInfo {
                index: 1,
                heap_index: 1,
                device_local: false,
                host_visible: true,
                host_coherent: true,
                host_cached: false,
            },
            VkMemoryTypeInfo {
                index: 2,
                heap_index: 1,
                device_local: false,
                host_visible: true,
                host_coherent: true,
                host_cached: true,
            },
            VkMemoryTypeInfo {
                index: 3,
                heap_index: 2,
                device_local: true,
                host_visible: true,
                host_coherent: true,
                host_cached: false,
            },
        ];
        assert_eq!(
            select_memory_type(&discrete_types, 0b1111, VkMemoryLocation::DeviceLocal)
                .unwrap()
                .index,
            0
        );
        assert_eq!(
            select_memory_type(&discrete_types, 0b1111, VkMemoryLocation::UploadStaging)
                .unwrap()
                .index,
            1
        );
        assert_eq!(
            select_memory_type(&discrete_types, 0b1111, VkMemoryLocation::ReadbackStaging)
                .unwrap()
                .index,
            2
        );
        assert_eq!(
            select_memory_type(
                &discrete_types,
                0b1111,
                VkMemoryLocation::HostVisibleCompute
            )
            .unwrap()
            .index,
            3
        );
    }

    #[test]
    fn budget_ledger_enforces_limits_and_rolls_back_cleanly() {
        let heaps = vec![
            VkMemoryHeapInfo {
                index: 0,
                size_bytes: 4 << 30,
                device_local: true,
                advisory_budget_bytes: None,
                advisory_usage_bytes: None,
            },
            VkMemoryHeapInfo {
                index: 1,
                size_bytes: 4 << 30,
                device_local: false,
                advisory_budget_bytes: None,
                advisory_usage_bytes: None,
            },
        ];
        let cfg = VkMemoryBudgetConfig {
            max_device_local_bytes: 1024,
            max_host_visible_bytes: 512,
            max_staging_bytes: 256,
            max_in_flight_bytes: 512,
            max_allocation_count: 4,
            slab_size_bytes: 512,
            staging_chunk_bytes: 128,
        };
        let mut ledger = VkBudgetLedger::new(cfg, &heaps, 4096);

        let r1 = ledger
            .reserve_backing(0, VkMemoryLocation::DeviceLocal, 768)
            .unwrap();
        // Exceeding device-local budget fails before committing.
        assert!(matches!(
            ledger.reserve_backing(0, VkMemoryLocation::DeviceLocal, 512),
            Err(VkBackendError::BudgetExceeded {
                category: "device_local",
                ..
            })
        ));
        // Rollback frees reservation completely.
        ledger.release_backing(r1);
        assert_eq!(ledger.snapshot().backing_allocation_bytes, 0);
        assert_eq!(ledger.snapshot().backing_vk_allocation_count, 0);

        // Staging subset ceiling enforced independently of host-visible ceiling.
        let s1 = ledger
            .reserve_backing(1, VkMemoryLocation::UploadStaging, 200)
            .unwrap();
        assert!(matches!(
            ledger.reserve_backing(1, VkMemoryLocation::ReadbackStaging, 100),
            Err(VkBackendError::BudgetExceeded {
                category: "staging",
                ..
            })
        ));
        ledger.release_backing(s1);

        // In-flight & deferred-release accounting.
        ledger.add_in_flight(256).unwrap();
        ledger.add_deferred_release(256);
        assert!(matches!(
            ledger.add_in_flight(300),
            Err(VkBackendError::BudgetExceeded {
                category: "in_flight",
                ..
            })
        ));
        ledger.remove_in_flight(256);
        ledger.remove_deferred_release(256);
        assert_eq!(ledger.snapshot().in_flight_bytes, 0);
        assert_eq!(ledger.snapshot().deferred_release_bytes, 0);
    }
}
