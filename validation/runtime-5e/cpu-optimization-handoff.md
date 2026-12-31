# Runtime Milestone 5E — CPU Optimization Handoff for Runtime Milestone 6 (Native Vulkan GPU Backend)

**Purpose:** Bounded architectural handoff marking the completion of CPU optimization (Runtime Milestones 5A–5E) and defining the clean boundary for Runtime Milestone 6 (`backend-vk` native Vulkan GPU execution). No Vulkan GPU kernels are implemented in Milestone 5E.

---

## 1. Hardware-Neutral Interfaces Ready for Direct Reuse by Vulkan (`backend-vk`)

Every model execution, format admission, residency, tokenizer, sampler, and KV-cache layer already isolates hardware details behind typed Rust traits:

| Crate / Trait | Ready-to-Reuse Capabilities for Vulkan |
|---|---|
| **`engine-format` (`RifReader`, `AdmittedModel`, `WeightSource`)** | Validates RIF 1.1 container, canonical dense/packed block metadata, tied weight ownership, and profile admission (`LlamaV1/V2`, `DhirV1`, `Qwen2V1`, `DhirMoeV1`, `OlmoeV1`) with zero CPU-specific assumptions. `WeightSource::read_tensor_range_into` and `read_owner_group_into` can stream directly into Vulkan host-visible staging buffers. |
| **`engine-backend::ExecutionCapabilities`** | Declaratively advertises `supported_dense_dtypes`, per-op `supported_*_block_encodings` (`embedding`, `linear`, `norm`), `max_context_len`, `max_kv_cache_bytes`, and `max_weight_bytes`. A Vulkan backend can initially advertise e.g. `F16`/`F32` + `Q4_K`/`Q8_0` linear compute shaders and fail closed cleanly on unimplemented encodings at `DecoderPreflight`. |
| **`engine-backend::Backend`** | Hardware-neutral tensor/weight handles (`Tensor`, `Weight`, `KvCache`), `upload_weight` / `upload_shared_weight`, `linear`, `linear_exact` (keeps MoE routers exact!), `linear_grouped` (fuses `Q/K/V` and `Gate/Up` dispatch into fewer Vulkan command-buffer submissions / shared input reads), `linear_batch` (batches selected MoE experts into one command submission), `rms_norm`, `rope_split_half`, `swiglu`, `add`, `cached_causal_gqa`, `zeros`, `gather_rows`, `scatter_add_weighted_rows`, `slice_last_row`, and `to_host_f32`. |
| **`engine-kvcache` (`KvCacheSpec`, `KvCacheConfig`, `KvCache`)** | Sizes logical KV storage from `kv_heads`, `head_dim`, `layer_count`, `max_seq_len`, and `DType`, enforcing `SequenceId` isolation and atomic `commit` / `rollback`. Vulkan can choose its own device-private layout (e.g. head-major or tiled/flash-attention-friendly GPU layout) completely hidden behind `VkBackend::KvCache`. |
| **`engine-models` (`DecoderModel`, `WeightResidencyManager`, `moe`)** | Architecture-generic dense & sparse MoE execution, selective expert acquisition, hybrid/streaming residency budgets, and atomic KV rollback on failure. Reuses `Backend::upload_shared_weight` and drops `Weight` handles cleanly when evicted (translating directly to VRAM buffer release/recycling in `backend-vk`). |
| **`engine-tokenizer` & `engine-sampler`** | Pure host-side `#![forbid(unsafe_code)]` tokenization (`HFAS`/`GGTK`, Unicode 15.0 NFC, chat templates) and `O(V)` seeded deterministic sampling (`Xoshiro256++`) operate strictly on token IDs and final `[vocab_size]` host logits. |
| **`engine-backend-cpu` (`CpuReferenceBackend` & `ExactFp32Simd`)** | Permanent golden numerical oracle for validating every Vulkan compute shader (Comparison A: `VkBackend` vs `CpuReferenceBackend` / `ExactFp32Simd` per-operator and full-model logits). |

---

## 2. CPU-Specific Assumptions That Must NOT Leak Into Vulkan (`backend-vk`)

Future Vulkan implementation must explicitly keep the following CPU-private mechanisms out of `engine-backend`, `engine-models`, and `engine-format`:

1. **`CpuExecutionMode` (`ScalarReference` / `ExactFp32Simd` / `FastIntDotSimd`) and `SimdTier`:** Strictly CPU-private (`engine-backend-cpu`). Vulkan precision/dispatch policies (e.g. FP16 accumulator vs FP32 accumulator, subgroup `dot4` / `VK_KHR_shader_integer_dot_product`, cooperative matrix) belong in `VkBackendConfig`, never in shared `engine-backend` enums.
2. **Host `Q8_0ActBlock` / `Q8_KActBlock` (`SharedPackedActivations`) layouts:** Tailored to x86 AVX2 `VPMADDUBSW` (`44 B` / `292 B` host structs with `bsums`). If Vulkan later quantizes activations on-device via subgroup reductions, it should use GPU-coalesced device-memory layouts inside `backend-vk`, not host `cpu-kernels` structs.
3. **`CpuThreadPool` tile work-stealing & `CpuBufferPool`:** CPU worker pools, SMT topology detection, and host `Vec<f32>` scratch slabs are irrelevant to GPU command queues, workgroup dispatch grids, and VRAM sub-allocators.
4. **CPU `HeadMajor` `Arc<Vec<f32>>` KV cache & `RopeTrigCache`:** Host `RopeTrigCache` (`<= 8 MiB`) avoids CPU `sin`/`cos` latency; Vulkan shaders can compute `sin`/`cos` in ALU registers or store a tiny device-local `(cos, sin)` buffer directly in VRAM.
5. **Synchronous host-pointer weight access (`SharedWeightBytes::as_slice()`):** On CPU, `CpuWeight` borrows host slices directly with zero copy. On discrete GPUs (e.g. this host's NVIDIA GTX 1650 Ti 4 GiB VRAM without ReBAR, where `llama.cpp` reported `uma: 0 | rebar: 0`), `VkBackend::upload_weight` / `upload_shared_weight` must stage into device-local VRAM (with explicit PCIe transfer accounting and VRAM budget tracking separate from host RAM!).
6. **Per-operator synchronous `to_host_f32` round-trips:** `DecoderModel` calls `Backend::to_host_f32` only at MoE router top-k selection (`[seq_len, num_experts]`, tiny!) and final next-token logits (`[1, vocab_size]`). Keep all intermediate layer activations strictly resident on device (`VkBackend::Tensor`) and avoid introducing host synchronization points inside attention or FFN layers.

---

## 3. Recommended Bounded Scope for Runtime Milestone 6 (Vulkan Phase 1)

1. **Device discovery & capability admission (`backend-vk`):** Vulkan 1.2+ instance/device selection, explicit capability checks (storage buffers, 16-bit storage, subgroup ops, integer dot product, VRAM budget), fail-closed admission via `ExecutionCapabilities`.
2. **Staged shader coverage verified against `CpuReferenceBackend`:**
   - Dense `F32`/`F16`/`BF16` linear (`matvec`/`matmul`), `rms_norm`, `rope_split_half`, `swiglu`, `add`, `cached_causal_gqa`.
   - Native packed RIF 1.1 quantized shaders (`Q8_0`, `Q4_K`, `Q6_K`, `Q5_0` first, matching the empirical encoding priority table, then remaining 6 encodings) consuming canonical RIF 1.1 bytes directly without host FP32 expansion.
3. **Device memory & residency integration:** Map `WeightResidencyConfig` budgets cleanly to device VRAM vs host staging memory, preserving streaming/hybrid fallback for models exceeding 4 GiB VRAM (e.g. `Dhir-5B MoE`, `OLMoE-1B-7B`).
4. **Cross-backend conformance:** Run the existing `engine-conformance` differential tests comparing `VkBackend` against `CpuReferenceBackend` and `ExactFp32Simd` on the exact same pinned RIF 1.1 artifacts.
