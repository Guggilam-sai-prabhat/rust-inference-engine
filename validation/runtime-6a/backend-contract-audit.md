# Runtime Milestone 6A — Hardware-Neutral Backend Contract Audit (Phase 6A.0)

**Scope:** Audit of `engine-backend`, `engine-kvcache`, `engine-format`, `engine-models`, and `engine-cli` prior to building the native Vulkan compute foundation (`engine-backend-vk`).  
**Goal:** Preserve a strictly hardware-neutral shared contract (`#![forbid(unsafe_code)]`, zero Vulkan types in shared crates) while identifying how asynchronous Vulkan command recording, submission, memory accounting, and deferred reclamation align with the synchronous observable semantics of `DecoderModel`.

---

## 1. Existing Interfaces Ready for Direct GPU Reuse

The following existing contracts require **zero breaking changes** for Runtime 6A and future Vulkan phases:

| Crate / Symbol | Why Ready for Direct GPU Reuse |
|---|---|
| `engine_backend::Backend` associated types (`Weight: Clone`, `Tensor`, `KvCache: KvCache`) | Completely opaque to `engine-models`. `VkWeight`, `VkTensor`, and `VkKvCache` can wrap `Arc`-shared GPU buffers, device IDs, and device-private layouts without exposing any Vulkan handle. |
| `Backend::weight_encoding`, `weight_shape`, `weight_byte_len`, `tensor_shape` | Pure host-side metadata queries (`O(1)`, no GPU synchronization required). |
| `Backend::Weight: Clone` | Matches RAII `Arc<VkBufferInner>` sharing cleanly: tied `token_embedding.weight` and `output.weight` clone the handle without duplicating VRAM bytes. |
| `Backend::tensor_to_f32_vec(&self, tensor)` | Already the explicit, rare host-readback boundary called by `DecoderModel` ONLY for MoE router scores (`[seq_len, num_experts]`) and final next-token logits (`[1, vocab_size]`). On Vulkan, this cleanly defines the synchronization/flush point that submits any queued device work, copies to a bounded readback staging buffer, waits for completion, and returns host FP32 data. |
| `Backend::linear`, `linear_exact`, `linear_grouped`, `linear_batch`, `rms_norm`, `rope_split_half`, `swiglu`, `add`, `reshape`, `slice_last_row`, `zeros`, `gather_rows`, `scatter_add_weighted_rows` | All take `&Self::Tensor` / `&Self::Weight` and return `Result<Self::Tensor>` (or mutate `&mut Self::Tensor`). A Vulkan backend can record these into a batched command buffer with device-to-device memory barriers and keep intermediate activations strictly device-resident, never forcing intermediate host readback! |
| `ExecutionCapabilities` & `DecoderPreflight` | Declaratively advertises `supported_dense_dtypes`, per-op `supported_*_block_encodings`, `max_weight_bytes`, `max_context_len`, `max_kv_cache_bytes`. In Runtime 6A, `VkBackend` advertises empty supported slices (`&[]`) so `DecoderPreflight` fails closed cleanly for every model until 6B+ operators are implemented and qualified. |
| `BackendError` | Existing `UnsupportedDType`, `UnsupportedEncoding`, `ShapeMismatch`, `InvalidArgument`, `ResourceLimit`, `Execution`, `KvCache` variants map cleanly from `VkBackendError` without leaking Vulkan enums (`VkResult`) into `engine-backend`. |
| `engine_format::WeightSource` (`read_tensor_range_into`, `read_owner_group_into`, `copy_tensor_into`) | `copy_tensor_into(&self, tensor_id, writer)` and `read_tensor_range_into` stream validated canonical RIF 1.1 bytes in bounded chunks directly into a Vulkan staging buffer writer without duplicating the whole model on the host heap. |
| `engine_kvcache::{KvCache, KvCacheSpec, KvCacheConfig, KvCacheMemoryStats, SequenceId}` | Strictly hardware-neutral logical sizing, sequence isolation, and transactional `commit_kv_cache` / `rollback_kv_cache`. GPU KV buffer layout stays 100% private inside `backend-vk`. |

---

## 2. Interfaces Requiring Semantic Clarification for Asynchronous GPU Execution

Even though `Backend` methods are synchronous from `DecoderModel`'s Rust signature (`fn op(&self, ...) -> Result<Self::Tensor>`), an internal Vulkan backend may batch and submit commands asynchronously. The following observable invariants must hold across all future Vulkan implementations:

1. **Observable Synchronous Correctness vs Internal Asynchrony**:
   - `DecoderModel` assumes that once `op(...)` returns `Ok(tensor)`, subsequent operators referencing `&tensor` observe its complete writes, and dropping an intermediate `tensor` immediately after its final consumer call is safe.
   - **Vulkan obligation**: `VkBackend` MUST insert pipeline/memory barriers between dependent recorded dispatches AND retain strong `Arc` ownership of every input, output, weight, descriptor set, and pipeline referenced by an uncompleted submission inside `VkSubmission` / `VkCommandExecutor`. Dropping a `VkTensor` or `VkWeight` in `DecoderModel` while GPU work is still in flight must defer physical memory release until fence/timeline completion.
2. **Error Propagation Timing (`Result<T>`)**:
   - Synchronous validation errors (shape mismatch, invalid argument, budget exceeded, unsupported op, cross-device handle, already-device-lost) MUST be detected and returned immediately before recording GPU commands.
   - Asynchronous execution failures (e.g., `VK_ERROR_DEVICE_LOST` discovered during a later submit or `tensor_to_f32_vec` wait) MUST poison the `VkDeviceContext`, reject all subsequent submissions, and propagate `BackendError::Execution` at the next synchronization boundary (`tensor_to_f32_vec`, `commit_kv_cache`, or next batch flush).
3. **Upload Semantics (`upload_dense_weight`, `upload_quantized_weight`, `upload_shared_weight`)**:
   - On CPU, `upload_shared_weight` borrows host memory zero-copy (`supports_zero_copy_shared_weights() == true`).
   - On discrete Vulkan GPUs (e.g., GTX 1650 Ti with separate 3.87 GiB VRAM and non-ReBAR 246 MiB BAR), `upload_*` stages canonical RIF 1.1 bytes through bounded host-visible staging memory into device-local VRAM, returning `supports_zero_copy_shared_weights() == false`.
   - Importantly, `upload_weight` currently takes an owned `Vec<u8>` (already allocated on host RAM by the caller). For Runtime 6A, `VkTransferEngine` additionally exposes a bounded chunked transfer API (`upload_from_reader` / chunk callback) so future GPU weight residency can stream directly from `WeightSource` into bounded staging chunks without allocating a full-tensor host `Vec<u8>`!
4. **Weight Eviction vs Physical VRAM Reclamation (`WeightResidencyManager`)**:
   - Currently, `WeightResidencyManager` assumes that dropping a `B::Weight` (e.g., `TransientWeightLease::drop` or LRU cache eviction) immediately frees `byte_len` of physical budget headroom.
   - **Critical GPU distinction**: If a `VkWeight` is evicted from the residency cache while an asynchronous GPU command batch still references it, the **logical eviction** happens immediately, but **physical VRAM reclamation** is deferred until GPU completion!
   - If the residency manager immediately grants that freed budget to a new upload without awaiting GPU reclamation, physical VRAM allocations (live + deferred-release) could transiently exceed the VRAM budget.
   - Therefore, in future GPU residency (Runtime 6C/6D): either `Backend` flushes/waits before evicting an in-use weight, OR `VkBackend` accounts for `deferred_release_bytes` inside its VRAM budget and exposes a minimal reclamation/sync hook (see Section 3 below).
5. **KV Cache Transactional Commit & Rollback (`commit_kv_cache`, `rollback_kv_cache`)**:
   - `cached_causal_gqa` appends K/V at `start_pos` for `layer` without advancing the committed logical `seq_len` until `commit_kv_cache` succeeds across all layers.
   - On Vulkan, uncommitted writes live in the tail region `[committed_len .. committed_len + q_seq)` of GPU KV buffers.
   - On `rollback_kv_cache`: any in-flight command batch writing uncommitted K/V slots MUST either be discarded (if still recording) or awaited/invalidated before new writes target `[committed_len ..)` to prevent write-after-write hazards on the rolled-back slice! Logical `seq_len` resets synchronously to `committed_len`.
   - On `commit_kv_cache`: verify every layer recorded writes up to `new_seq_len`, flush/verify no device-lost error has occurred, and advance committed logical `seq_len`.

---

## 3. Potential Minimal Future Extensions (NOT Added in Runtime 6A)

No modifications to `engine-backend`, `engine-kvcache`, `engine-format`, or `engine-models` are required for Runtime 6A. When Runtime 6B–6D introduce full GPU operators and GPU weight residency, the following minimal hardware-neutral trait extensions (with safe default implementations preserving 100% CPU compatibility) may be evaluated:

1. **Streaming weight upload from a bounded reader/chunk source** (`upload_weight_from_reader` on `Backend` with default `read_to_end` -> `upload_weight`): avoids materializing an intermediate host `Vec<u8>` for large tensors during streaming/hybrid GPU residency.
2. **Explicit backend synchronization / deferred reclamation hook** (`reclaim_resources(&self) -> Result<()>` or `synchronize(&self) -> Result<()>` with default no-op on CPU): allows `WeightResidencyManager` to synchronize and reclaim deferred-release VRAM before retrying a budget-constrained eviction/upload.
3. **Explicit memory occupancy snapshot** (`backend_memory_pressure` or `deferred_reclaim_bytes(&self) -> u64` with default `0` on CPU): lets `WeightResidencyManager` include deferred-release GPU allocations in admission headroom calculations.

---

## 4. Concepts That MUST Remain Backend-Private

The following MUST remain strictly inside `engine-backend-vk` and NEVER leak into `engine-backend`, `engine-models`, `engine-format`, `engine-kvcache`, or `engine-tokenizer`:

- Raw Vulkan handles (`VkInstance`, `VkPhysicalDevice`, `VkDevice`, `VkQueue`, `VkDeviceMemory`, `VkBuffer`, `VkCommandPool`, `VkCommandBuffer`, `VkFence`, `VkSemaphore`, `VkPipeline`, `VkShaderModule`, `VkDescriptorSet`, `VkQueryPool`).
- Vulkan memory type indices, heap indices, `nonCoherentAtomSize`, staging pool configuration, suballocator slabs, and `VK_EXT_memory_budget` advisory snapshots.
- Vulkan extensions, feature chains, queue family selection, SPIR-V module caching, push constant layouts, and workgroup dispatch dimensions.
- Validation layer configuration and `VK_EXT_debug_utils` callbacks.
- GPU timestamp query pools and device-private KV cache memory layouts.
- Conversely, CPU-only concepts (`CpuExecutionMode`, `SimdTier`, `CpuThreadPool`, `CpuBufferPool`, `Q8_0ActBlock`/`Q8_KActBlock`, `RopeTrigCache`, `CpuKvCacheLayout`) remain strictly inside `engine-backend-cpu` and `engine-cpu-kernels`.
