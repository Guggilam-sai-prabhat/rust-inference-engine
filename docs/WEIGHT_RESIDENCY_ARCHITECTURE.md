# Native Weight Residency Architecture (Runtime Milestone 5D.2.1)

**Status:** Implemented in Runtime 5D.2.1; extended for MoE selective expert residency in Runtime 5D.3; hardened and cross-architecture qualified across `Llama`, `Dhir`, `Qwen2`, `DhirMoE`, and `OLMoE` in Runtime 5D.4.
**Scope:** `engine-weights` (`snapshot.rs`), `engine-format` (`source.rs`, `reader.rs`, `runtime.rs`), `engine-backend` (`SharedWeightBytes`, `Backend::upload_shared_weight`), `engine-backend-cpu` (zero-copy `CpuWeight`), `engine-models` (`residency/`, `decoder.rs`, `preflight.rs`), and `engine-cli`.
**Invariants preserved unchanged:** RIF 1.1 wire format (`RIF_FORMAT_SPEC_v1.1.md`), golden RIF fixtures, exact dense and 10 packed block encodings, FP32 activations, FP32 head-major KV cache, native scalar & AVX2/FMA/F16C/NEON kernels, deterministic execution, tied weight ownership, and atomic KV cache rollback.

---

## 1. Existing Fully Resident Architecture & Motivation

Prior to Runtime 5D.2.1, model preparation always executed a strictly resident pipeline:

```text
RIF 1.1 artifact
      │
      ▼
Validate complete container into PrivateSnapshot
      │
      ▼
Read EVERY unique canonical weight owner into heap Vec<u8>
      │
      ▼
Upload all weights to Backend::Weight handles
      │
      ▼
Execute prefill / incremental decode
```

While optimal when total unique weights fit comfortably inside available physical RAM, this prevented native execution whenever a model's unique weights exceeded available physical memory — specifically blocking the original BF16 **Dhir-2B** checkpoint (`4,060,334,080` unique weight bytes = `3.78 GiB`, including a `512.00 MiB` tied `[131072, 2048]` BF16 embedding/output table) on an 8 GiB workstation where only `0.6–3.6 GiB` of physical RAM is free at runtime.

Runtime 5D.2.1 decouples **model execution semantics** from **weight residency**, keeping the fully resident path as the zero-regression default while enabling bounded streaming, deterministic hybrid residency, and validated private-snapshot memory mapping without altering model mathematics.

---

## 2. Layered Target Architecture

```text
RIF 1.1 artifact (file / stream / immutable bytes)
      │
      ▼
Validated immutable storage (PrivateSnapshot / MappedPrivateSnapshot / SharedBytes)
      │  [engine-weights + engine-format]
      ▼
Canonical tensor index & WeightSource trait (owner resolution, checked range reads)
      │  [engine-format::source]
      ▼
ExecutionPlan (descriptor-driven logical-role -> canonical owner graph)
      │  [engine-models::residency::plan]
      ▼
WeightResidencyManager<B>
      ├── Policy A: Resident (default; zero-overhead direct handles)
      ├── Policy B: Mapped (read-only virtual mapping of PrivateSnapshot; 0 B heap weights)
      ├── Policy C: Streaming (bounded layer / operator-group + range emb + tiled vocab + depth-1 prefetch)
      └── Policy D: Hybrid (deterministic StablePinned subset + streamed remainder, or LRU)
      │
      ▼
Scoped RAII weight leases (WeightLease / WeightGroupLease / TransientWeightLease)
      │  [engine-models::residency::manager]
      ▼
Hardware-neutral DecoderModel<B> (shared layer execution + atomic KV transactions)
      │  [engine-models::decoder]
      ▼
Typed Backend trait (upload_weight / upload_shared_weight / linear_grouped / cached_causal_gqa)
      │  [engine-backend]
      ▼
Native CPU execution (ScalarReference / ExactFp32Simd, unchanged dense & packed kernels)
      │  [engine-backend-cpu + engine-cpu-kernels]
```

**Strict responsibility separation:**
- **Model storage (`engine-weights`, `engine-format`)**: Owns validated RIF 1.1 identity, private snapshot handles, read-only mapping lifetime, canonical tensor offsets/lengths/shapes/encodings, alias-to-owner resolution, and checked bounded payload reads.
- **Weight Residency Manager (`engine-models::residency`)**: Owns memory budgeting, checked accounting, scoped RAII weight leases, pinned/evictable caching, bounded depth-1 background prefetch, range embedding lookup, tiled vocabulary projection, and residency telemetry.
- **Model runtime (`engine-models::decoder`)**: Owns Llama and Dhir architecture semantics, operator ordering, KV cache transaction commit/rollback, and token generation. Never touches filesystem APIs, memory-mapping primitives, or CPU thread-pool internals.
- **Backend (`engine-backend`, `engine-backend-cpu`)**: Owns backend weight handle storage (`CpuWeight` backed by `SharedWeightBytes`) and hardware kernel execution.

---

## 3. Validated Tensor Source Abstraction (`WeightSource`)

Defined in [`engine-format/src/source.rs`](../engine-format/src/source.rs) under `#![forbid(unsafe_code)]`, reusing the single validated `RifReader` parser and `Index`:

- `model_identity() -> &ModelIdentity`: Exposes RIF format version, artifact byte length, `WeightSourceKind` (`PrivateSnapshotFile`, `PrivateSnapshotMapped`, `OwnedBytes`, `Custom`), and open timings.
- `index() -> &Index`: Authoritative validated RIF 1.1 tensor & metadata directory.
- `tensor_descriptor(tensor_id) -> Result<TensorDescriptor>`: Resolves any logical tensor ID (or alias) to its canonical owner ID, payload offset, payload length, shape, and `WeightEncoding` (`Dense(DType)` or `Block(BlockEncoding)`).
- `resolve_owner(tensor_id) -> Result<u32>`: Maps logical aliases (such as tied `output.weight` -> `token_embedding.weight`) directly to canonical owner IDs.
- `read_tensor_range_into(tensor_id, range, dst)`: Validates `range.start <= range.end <= payload_len` and checked `payload_offset + range.start` arithmetic, retries `EINTR` and short reads, detects truncated backing storage (`Error::UnexpectedEof`), and copies exact bytes into `dst`.
- `read_owner_group_into(requests, max_coalesce_buffer)`: Sorts requested canonical owners by ascending physical `payload_offset`, coalesces contiguous/near-contiguous tensors separated by RIF 64-byte alignment padding into bounded sequential reads (`<= max_coalesce_buffer`), and reads oversized tensors directly without extra intermediate copies.
- `copy_tensor_into(tensor_id, sink, chunk_size)`: Streams arbitrarily large tensors through a bounded transfer buffer.
- `mapped_tensor_view(tensor_id) -> Result<Option<MappedPayloadView>>`: Returns a validated `(Arc<dyn AsRef<[u8]> + Send + Sync>, Range<usize>)` zero-copy subslice only when backed by an immutable mapped snapshot or shared memory buffer.

Two concrete implementations reuse the existing validated `RifReader`:
1. **`RifWeightSource<S>`**: Works with `PrivateSnapshot` (`File`) via mutex-serialized `seek + read_exact` (safe for concurrent foreground + prefetch worker reads) or with `SharedBytes` (`Arc<[u8]>`).
2. **`MappedRifWeightSource`**: Holds an `Arc<MappedPrivateSnapshot>` created by consuming `RifReader<PrivateSnapshot>` via `into_mapped_weight_source()`.

---

## 4. Source Immutability, Snapshot Lifetime & Mapping Safety Policy

### 4.1 Source immutability & private snapshot lifecycle

Every path- or stream-opened RIF 1.1 artifact is copied in a single bounded-memory streaming pass (`<= 64 KiB` stack/buffer chunks, never proportional to artifact size) into an OS-private anonymous temporary file (`engine_weights::PrivateSnapshot`) while simultaneously verifying magic, header, section table, CRC32C checksums, metadata, tensor directory, alignment padding, and payload bounds:

| Lifecycle Property | Behavior |
|---|---|
| **Memory bound during open** | Constant O(1) I/O buffer + metadata/directory structs even for multi-GiB models larger than physical RAM. |
| **Temporary disk requirement** | Equal to the RIF artifact size (e.g., `4,067,196,523 B` = `3.79 GiB` for Dhir-2B BF16) inside `--snapshot-dir` (or OS temp dir). |
| **Pathname isolation** | Original source path is never reopened after snapshot creation; replacing, mutating, or deleting the source path cannot alter in-flight inference. |
| **File-handle ownership** | Owned exclusively by `PrivateSnapshot` inside `RifWeightSource` (for Resident/Streaming/Hybrid) or released immediately upon read-only map creation inside `MappedPrivateSnapshot` (for Mapped). |
| **Cleanup on success or error** | Windows: `share_mode(0) | FILE_FLAG_DELETE_ON_CLOSE`; Linux/Unix: `O_TMPFILE` or immediately-unlinked `0600` inode via `tempfile::tempfile_in`. OS kernel reclaims disk space automatically on drop or abnormal process exit. |
| **Shared storage across policies** | All four policies (`Resident`, `Mapped`, `Streaming`, `Hybrid`) read exclusively from this same validated snapshot storage. |

### 4.2 Narrowly scoped memory-mapping safety boundary

To uphold the workspace's unsafe-code policy while delivering genuinely safe file-backed mapping:
- **Zero new dependencies** (`Cargo.lock` unchanged — reuses existing workspace `tempfile 3.27.0` and `memmap2 0.9.12`).
- **Single audited unsafe boundary**: [`weights/src/snapshot.rs`](../weights/src/snapshot.rs) replaces `#![forbid(unsafe_code)]` with `#![deny(unsafe_code)]` inside `engine-weights` and contains the **sole** `#[allow(unsafe_code)]` `MmapOptions::map` call across the entire workspace (reused by both `MappedRifWeightSource` and `MappedSafetensors`). All 13 other non-SIMD workspace crates retain `#![forbid(unsafe_code)]`, and `engine-cpu-kernels` remains strictly SIMD-only.
- **Immutability proof before mapping**:
  1. `PrivateSnapshot` can **only** be constructed from `tempfile::tempfile()` or `tempfile::tempfile_in()` — never from an arbitrary user-supplied `Path` or external `File`.
  2. `into_readonly_map(expected_len)` verifies `file.metadata()?.len() == expected_len`, maps read-only via `MmapOptions::new().len(len).no_probe_handle().map(&file)` (`PAGE_READONLY` / `FILE_MAP_READ` on Windows, `PROT_READ` / `MAP_PRIVATE` on Unix), and **immediately drops the sole writable `File` handle** before returning `MappedPrivateSnapshot`.
  3. On Windows, `tempfile` opens with `share_mode(0) | FILE_FLAG_DELETE_ON_CLOSE` (no other process can open the handle for write or truncate); `memmap2 0.9.12`'s `no_probe_handle()` maps with `PAGE_READONLY` / `FILE_MAP_READ` while `MmapInner` calls `DuplicateHandle(DUPLICATE_SAME_ACCESS)` internally and retains an unexposed duplicated handle until `Drop` (keeping `FILE_FLAG_DELETE_ON_CLOSE` armed for the mapping lifetime). On Unix, the inode has mode `0600` and zero directory links (`O_TMPFILE` or immediate `unlink`).
  4. Arbitrary external files are **never** mapped directly; if a `WeightSource` does not report `supports_mapped_access() == true` (or a backend does not support zero-copy shared weights), `WeightResidencyPolicy::Mapped` fails closed with an explicit error.
  5. **Safety approval status & CLI isolation (Runtime 5D.4)**: A full Linux + Windows safety review of `weights/src/snapshot.rs` is documented in [`validation/runtime-5d4/mapped-storage-safety-review.md`](../validation/runtime-5d4/mapped-storage-safety-review.md). Approval status remains **`PENDING MAINTAINER APPROVAL`**. Until explicit maintainer sign-off is granted, `engine generate --weight-residency mapped` fails closed unless `--allow-experimental-mapped` is explicitly supplied, and mapped qualification remains marked `BLOCKED`. `Resident`, `Streaming`, and `Hybrid` modes are fully qualified and never depend on memory mapping.
  6. **Explicit trust-model caveat**: Under OS kernel/superuser fault models (privileged external tampering, hardware storage failure delivering `SIGBUS` on Linux or `EXCEPTION_IN_PAGE_ERROR` on Windows, or disk-backed pagefile exhaustion), mapped page faults can still terminate a process. Users requiring strict user-space `io::Error` propagation for every read should choose `Streaming` or `Hybrid`.

---

## 5. Weight Residency Policies

Defined in [`models/src/residency/policy.rs`](../models/src/residency/policy.rs):

1. **`Resident` (Default)**: Loads every unique canonical owner into backend handles during preparation via `ModelWeights::Resident` (direct immutable handles, zero manager/mutex overhead on the hot path). Preserves tied `Arc` handle sharing (`ptr_eq == true`) and rejects models exceeding the configured resident budget. **Never** silently falls back to disk streaming.
2. **`Mapped`**: Creates `MappedRifWeightSource` over `MappedPrivateSnapshot` and hands validated zero-copy `SharedWeightBytes` subslices (`Arc<MappedPrivateSnapshot> + Range<usize>`) to `Backend::upload_shared_weight`. Explicitly owned heap weight bytes stay **`0 B`**; virtual mapped bytes (`mapped_virtual_bytes`) are reported separately from OS working set (`PeakWorkingSetSize`) and `PageFaultCount`.
3. **`Streaming`**: Loads only the canonical weights needed for the active execution stage (one complete transformer layer in `FullLayer` mode, or individual projection/norm groups in `OperatorGroup` fallback when budget `< largest_layer + io_buffer`), immediately evicting weights when their active RAII lease drops. Supports synchronous I/O (`prefetch_depth = 0`) and bounded depth-1 asynchronous prefetch (`prefetch_depth = 1`).
4. **`Hybrid`**: Retains a budget-constrained subset of weights in RAM and streams remaining weights on demand. Supports two cache policies:
   - **`StablePinned` (Default)**: Deterministically selects and pins the highest-reuse subset at preparation time — always prioritizing small norms, then complete transformer layers (`0..K`) and/or tied embedding/output head when budget permits — while reserving streaming headroom (plus depth-1 prefetch headroom if affordable) so pinned layers never thrash across tokens.
   - **`Lru` (Comparison baseline)**: Retains recently released weights in an unpinned LRU cache up to budget. Because dense autoregressive decoding visits layers `0 → L-1` sequentially on every token, a pure LRU cache smaller than the model suffers **Belady cyclic thrashing** (evicting layer `0` before the next token begins) unless it holds nearly the full model. Empirical measurements in `validation/runtime-5d2-1/results/cache_policy.json` quantify this exact advantage of `StablePinned` over `Lru`.

---

## 6. Weight-Memory Budget Contract & Checked Accounting

`BudgetAndStagingCore` tracks non-overlapping, checked-arithmetic (`u64`) byte balances:

| Counter | Meaning |
|---|---|
| `total_model_weight_bytes` | Sum of unique canonical owner payload bytes in RIF 1.1. |
| `total_logical_weight_bytes` | Sum across all logical roles including aliases (e.g. tied `output.weight`). |
| `permanently_resident_bytes` | Pinned owners (`Resident`: all owners; `Hybrid::StablePinned`: pinned subset; `Mapped`/`Streaming`: `0`). |
| `active_leased_bytes` | Currently leased non-pinned weights + active transient range/tile buffers (never double-counted with cached). |
| `evictable_cached_bytes` | Idle unpinned cached owners (`Hybrid::Lru`) eligible for deterministic LRU eviction. |
| `prefetched_bytes` | Raw owner payloads completed by the prefetch worker and awaiting foreground upload. |
| `in_flight_reserved_bytes` | Pre-reserved headroom for active foreground or background reads (RAII `InFlightReservation` auto-releases on allocation failure, I/O error, or panic). |
| `temporary_io_buffer_bytes` | Bounded coalescing I/O staging buffer (`peak_io_buffer_bytes`). |
| `mapped_virtual_bytes` | Read-only virtual mapping length in `Mapped` mode (**reported separately** from explicit heap weight bytes). |

**Invariant enforced on every reservation:**
$$\text{backend\_owned} + \text{transient\_active} + \text{prefetched} + \text{in\_flight\_reserved} + \text{temp\_io\_buffer} \le \text{configured\_budget\_bytes}$$

**Budget vs Process RSS distinction:** The weight budget strictly bounds explicitly managed weight allocations and reservations. Measured OS process RSS / `PeakWorkingSetSize` additionally includes FP32 KV cache, activation buffer pool (`<= 16 MiB`), CPU worker scratch, RoPE tables (`<= 8 MiB`), tokenizer tables, model metadata, thread stacks, allocator overhead, and (in `Mapped` mode) OS-managed clean file-backed page residency.

---

## 7. Scoped Weight Ownership, Layer Streaming & Large Embedding/Vocab Access

### 7.1 Scoped RAII leases

- **`WeightLease<B>` / `WeightGroupLease<B>`**: Hold cloned `B::Weight` handles and increment `active_leases` on each canonical owner in `ResidentCache<B>`. An entry with `active_leases > 0` **cannot** be evicted by foreground or background reservations. Dropping the lease decrements `active_leases`, transitions the owner to evictable (`Hybrid::Lru`) or immediately removes it (`Streaming`), and drops the underlying `B::Weight` allocation **outside** all mutex locks.
- **`TransientWeightLease<B>`**: Manages short-lived range-read embedding rows or vocabulary output tiles, releasing the backing `Vec<u8>` prior to releasing budget accounting on `Drop`.

### 7.2 Descriptor-driven execution plan & prefill amortization

RIF 1.1 converters sort tensor names lexicographically (`layers.0`, `layers.1`, `layers.10..19`, `layers.2`, ...), so `ExecutionPlan` never assumes physical file ordering equals logical layer order. Instead, it resolves every logical role to its canonical owner ID via `Index` and sorts each stage's unique owners by ascending `payload_offset`.
- **Prefill (`seq_len > 1`)**: Acquires each layer **once**, executes all `seq_len` prompt tokens through that layer via the existing blocked SIMD `matmul`, then releases or caches the layer before advancing — completely avoiding per-token layer reloads.
- **Incremental decoding (`seq_len == 1`)**: Preserves strict autoregressive causality, updating the KV cache per layer under the existing atomic transaction boundary.
- **Grouped projections (`Q/K/V`, `Gate/Up`)**: In `FullLayer` mode, the complete layer lease is held across `Backend::linear_grouped`. In tight-budget `OperatorGroup` mode, `DecoderModel` attempts grouped acquisition (`acquire_owners([q, k, v])` or `[gate, up]`) and falls back cleanly to mathematically equivalent sequential single-operator acquisition if the combined group exceeds remaining budget — never silently exceeding budget.

### 7.3 Bounded tensor-range access for large embeddings & vocabulary heads

On Dhir-2B BF16, `token_embedding.weight` (tied with `output.weight`) is `[131072, 2048]` BF16 = **`512.00 MiB`**, exceeding a single transformer layer (`120.01 MiB`) by `4.27×`.
1. **Ranged embedding lookup (`embedding_lookup_ranged`)**: When the embedding owner is non-resident in `Streaming`/`Hybrid` mode, deduplicates and sorts requested token IDs, coalesces contiguous token-row runs, reads only the required rows via `read_tensor_range_into` (`4 KiB` per decode token instead of `512 MiB` — a **131,072×** read reduction!), and runs standard `Backend::embedding_lookup` on the compact mini-table.
2. **64-row-aligned tiled vocabulary projection (`project_vocab_logits`)**: When `output.weight` exceeds available budget (or `VocabStreamingMode::ForceTiled` is selected), streams contiguous output row tiles aligned to `VOCAB_TILE_ROW_ALIGN = 64` (default target `<= 32 MiB`, e.g., `8,192` rows per tile on Dhir-2B BF16), executes standard `Backend::linear` on each tile, and copies exact row slices into the complete `[seq_len, vocab_size]` logits buffer before sampling. Because row-major matrix multiplication is independent across output rows and `64` is a multiple of every AVX2 `NR=4`/`16`-row parallel partition, tiled projection is **bit-for-bit identical** to full-tensor projection across all dense and packed encodings while enabling Dhir-2B BF16 execution down to **`256 MiB`**! Full-tensor vocabulary acquisition remains explicitly selectable (`VocabStreamingMode::FullTensorOnly`).

---

## 8. Bounded Asynchronous Prefetching

When `prefetch_depth >= 1`, `LayerStreamingGranularity == FullLayer`, and budget fits at least `2 × largest_layer + io_buffer`, `WeightResidencyManager` spawns **one** persistent background I/O worker thread (`rif-weight-prefetch`):
- **Backend-independent staging**: The prefetch worker operates strictly on `BudgetAndStagingCore` (`Send + Sync + 'static`), reading raw validated bytes into budgeted `StagedOwnerBytes` without ever touching generic `B: Backend` or locking `CpuThreadPool`. This guarantees zero deadlocks with the compute worker pool and preserves compatibility with `!Sync` test backends.
- **Deduplication**: Tracks `in_flight_prefetch: HashMap<u32, Arc<PrefetchWaiter>>` and `resident_owner_ids`. If foreground requests an owner already being prefetched, it waits on the existing `Condvar` waiter rather than issuing a duplicate read.
- **Budget & error safety**: Reserves exact headroom before reading, drops stale staged buffers first when foreground needs memory, propagates background I/O errors deterministically via `failed_prefetch` even if the error completes before foreground reaches the stage, catches worker panics, cancels pending jobs on KV rollback, and joins the thread cleanly in `Drop`.
- **Automatic synchronous fallback**: When configured budget cannot accommodate two layers simultaneously, `effective_prefetch_depth` degrades cleanly to `0` (synchronous streaming) rather than exceeding the budget.

---

## 9. KV Cache Transaction Integration & Failure Handling

- **Atomic rollback & synchronous prefetch drain (Runtime 5D.4 hardening)**: Every `DecoderModel::prefill` and `DecoderModel::decode_token_at` path wraps layer execution in `rollback_kv_cache(cache, prior_len)` and calls `mgr.cancel_pending_prefetch()` on any error (I/O error, prefetch failure, budget exhaustion, allocation failure, or backend error). `cancel_pending_prefetch()` synchronously waits for any active in-flight prefetch waiters to finish while the worker drops `InFlightReservation` before signaling completion, guaranteeing `active_leased_bytes == 0` and `in_flight_reserved_bytes == 0` immediately upon error return. No partially executed token can ever be committed.
- **Recoverable vs fatal errors**: Transient I/O or resource-budget errors release all RAII reservations/leases and roll back KV lengths cleanly so the caller can safely retry. Fatal storage integrity errors (`Error::UnexpectedEof`, `Error::Invalid`, `Error::Overflow`, or prefetch worker panic) permanently set `session_invalidated = true`, ensuring corrupted artifacts cannot continue producing silent garbage.

---

## 10. Runtime 5D.3 MoE Selective Expert Residency & Future Compatibility

### 10.1 Runtime 5D.3 — Selective MoE Expert Loading & Expert-Aware Caching (**Implemented**)

As of Runtime Milestone 5D.3, `WeightResidencyManager<B>` directly supports sparse Mixture of Experts models (qualified on `Dhir-5B-A1.7B` in `Q4_K_M`, `Q8_0`, and `BF16` — see [MoE Runtime Architecture](MOE_RUNTIME_ARCHITECTURE.md)):

1. **Stage-split MoE layer acquisition**: `LayerRoleOwners::stage_entry_owners()` acquires only `shared_and_router_owners` (attention norms, Q/K/V/O, Q/K norms, `ffn_norm`, and `moe.router`), dropping the shared lease before acquiring selected experts so tight budgets can reuse non-pinned attention headroom.
2. **Selected-expert-only acquisition & sequential fallback**: After routing determines `RoutingPlan::active_batches`, only active experts' canonical `[gate, up, down]` owners are acquired in ascending `expert_id` order. Unselected experts incur zero acquisitions and zero storage reads. Under tight budgets (or multi-token prefill activating many experts), experts execute one batch at a time (falling back to `[gate, up]` + `down` or sequential `gate` / `up` / `down` in `OperatorGroup` mode) without ever exceeding the configured weight budget.
3. **Known-only prefetching**: Overlaps loading of known upcoming work only — the next selected expert (`batch_pos + 1`) while executing the current expert, and the next layer's shared attention + router stage during the final active expert. Unselected experts are never speculatively prefetched.
4. **Expert-aware hybrid caching (`HybridCachePolicy::ExpertAware`, `--hybrid-cache-policy expert-aware`)**: Deterministically pins unconditionally reused shared weights (norms, routers, output head, and shared attention layers) while explicitly reserving dedicated dynamic LRU headroom for routed experts, immediately releasing non-pinned shared layers so sequential attention streaming never thrashes cached experts.
5. **Separated memory & cache telemetry**: `ResidencyStats` tracks `shared_model_weight_bytes`, `router_weight_bytes`, `total_expert_weight_bytes`, `currently_resident_expert_bytes`, `actively_leased_expert_bytes`, `prefetched_expert_bytes`, `evictable_expert_cache_bytes`, `peak_resident_expert_bytes`, expert cache hits/misses (count & byte-weighted), expert evictions, expert storage bytes read, expert acquisition latency, and expert prefetch wait time independently from shared weights.
6. **Mapped-mode safety status**: `PrivateSnapshot::into_readonly_map` in `weights/src/snapshot.rs` was not modified in Runtime 5D.3 (zero new `unsafe` code). While its separate safety sign-off remains pending, `Mapped` mode stays outside mandatory MoE qualification; `Resident`, `Streaming`, and `Hybrid` MoE execution never depend on memory mapping.

### 10.2 Future GPU / Vulkan Offloading

The `engine-backend` boundary separates **host weight byte acquisition** (`WeightSource` -> `SharedWeightBytes` / `Vec<u8>`) from **backend weight preparation** (`Backend::upload_weight` / `Backend::upload_shared_weight`). A future Vulkan backend (`engine-backend-vk`) can:
- Report `supports_zero_copy_shared_weights() == false` (discrete VRAM) or `true` (unified host-coherent memory).
- Track device-resident `Backend::Weight` buffer allocations under the exact same `WeightResidencyManager<VulkanBackend>` lease/eviction lifecycle, staging host bytes asynchronously before command-buffer upload without any GPU concepts leaking into `engine-models`.

---

## 11. Known Limitations

1. **Physical storage bandwidth ceiling**: For dense autoregressive decoding where total weights exceed both the configured budget and OS page cache, every non-pinned weight must be read once per generated token (`tok/s <= bandwidth / streamed_bytes_per_token`). Prefetch overlaps I/O with compute up to `min(T_io, T_compute)` but does not eliminate physical bytes read.
2. **Temporary snapshot disk footprint & open latency**: Validated private snapshots require free disk space equal to the RIF artifact size (`3.79 GiB` for Dhir-2B BF16) inside `--snapshot-dir`. Placing `--snapshot-dir` on an NVMe SSD avoids severe single-spindle read+write contention observed on SATA HDDs.
3. **Mapped mode OS page-residency behavior**: `Mapped` eliminates explicit heap weight allocations (`0 B`), but physical RSS (`PeakWorkingSetSize`) is governed by OS page-reclaim heuristics rather than a hard user-space cap.
4. **FP32 KV cache growth**: Weight streaming reduces weight residency only; FP32 KV cache remains `224 KiB/token` on Dhir-2B (`448 MiB` at 2,048 tokens) and continues to be governed independently by `--max-kv-cache-bytes`.
