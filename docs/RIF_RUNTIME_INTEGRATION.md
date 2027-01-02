# RIF runtime integration contract

The runtime opens a `RifReader` for RIF 1.1 from a file snapshot, bounded stream capture, or immutable byte slice. A reader is available only after full container validation. Keep that reader alive for setup and subsequent reads. A file-backed load uses a private snapshot of the artifact. Slice-backed access borrows caller-provided immutable storage. [RIF 1.1](RIF_FORMAT_SPEC_v1.1.md)

## Preflight

Use `AdmittedModel::admit(reader, &backend)` in the runtime loader before preparing executable state. The admission code resolves `(architecture, configuration_version)` from normalized model metadata through `Profile` and `ProfileCapabilities`. It recognizes Llama revision 1, Llama revision 2, Dhir revision 1, Qwen2 revision 1 (`org.rif.qwen2`), Dhir MoE revision 1 (`org.rif.dhir_moe`), and OLMoE revision 1 (`org.rif.olmoe`). Unknown pairs and unsupported feature combinations fail closed at profile resolution or preflight. Both raw and packed tensors use the same RIF 1.1 container. Architecture revisions independently describe model semantics, and provenance documents import history. [Rust capability interface](../engine-format/src/runtime.rs) · [Architecture Compatibility Matrix](MODEL_ARCHITECTURE_COMPATIBILITY.md)

Implement `BackendCapabilities` using the execution settings and compatibility rules of the selected backend.

1. `check_model` validates the normalized fields and semantics for the resolved revision. Check dimensions, attention head grouping, context and resource budgets, RoPE type and parameters, norm placement and epsilon, Q/K normalization, gated activation and biases. Resolve the complete canonical role set and expected shapes, reject missing or extra roles, and verify that semantic ties match the validated owner descriptors. Use the normalized configuration as authoritative and apply the revision's rules to any preserved parameters.
2. `check_tensor` receives each logical role with its owner and storage encoding. Check the actual operation for that role and its shape, dtype, layout and block geometry, including embedding lookup and output projection using the same owner. Reject a mix of encodings unless each use has a supported path. Include role-specific requirements such as native consumption or an explicitly selected, budgeted reference decode. Report the reason on failure.
3. Only after all checks pass does admission return the same reader for backend setup. Model-level failures carry the profile and reason. Tensor failures identify the role, encoding, dtype and reason. Admission is scoped to the backend and planning inputs used for the checks. Rerun admission when those inputs change. Backend setup can still fail due to allocation, device or I/O errors.

The capability trait is hardware-neutral. Its implementations own the architecture checks and execution limits. It provides no execution kernels or universal support declaration. The initial gate covers execution from token IDs. A text entry point must separately admit its tokenizer implementation and assets against the model vocabulary, special tokens and tokenization behavior before accepting text.

## Runtime 2 tokenization, chat formatting & generation

End-to-end natural-language generation opens a single `RifReader`, loads and validates the native tokenizer from RIF auxiliary sections (`engine-tokenizer`), and then admits and uploads unique model weights from the same reader (`DecoderModel::load_from_reader`) without re-snapshotting the artifact:

1. **Tokenizer admission (`Tokenizer::from_rif`)**:
   - Reads optional sections `0x10` (`TOKENIZER`), `0x11` (`CHAT_TEMPLATES`), and `0x12` (`GENERATION_DEFAULTS`) through bounded `copy_section` (64 MiB cap per section).
   - Supports `HFAS` v1 bundles containing Hugging Face `tokenizer.json` (`BPE` with `Sequence`/`Digits`/`ByteLevel`/`Split` pre-tokenizers, `null`/`ByteLevel`/`TemplateProcessing` post-processors, and `ByteLevel` decoder) and `GGTK` v1 bundles with `tokenizer.ggml.model = "gpt2"` and qualified `tokenizer.ggml.pre` (`"smollm"`, `"gpt-2"`/`"gpt2"`/`"default"`, `"llama3"`/`"llama-bpe"`, `"dhir"`).
   - Validates dense vocabulary coverage (`0..vocab_size == configuration.vocab_size`), merge references, `added_tokens_decoder`, and special-token ID consistency (`bos_token_id`, single/array `eos_token_id`, `pad_token_id`, `unk_token_id`) against model metadata.
   - Rejects missing section `0x10`, unsupported GGUF families (e.g. SentencePiece `"llama"`), unsupported HF model types/normalizers/decoders, and metadata mismatches before weight preparation.
2. **Chat templates (`ChatTemplate`)**:
   - Compiles and renders templates from section `0x11` (`chat_template.jinja`), `tokenizer_config.json`, or `GGTK` `tokenizer.chat_template` using a fuel-bounded Jinja2 engine.
   - Tokenizes rendered chat prompts with `add_special_tokens = false` so template-emitted special tokens (including `<bos>`) are preserved without duplication.
3. **Autoregressive generation & sampling (`engine_models::generate`, `engine-sampler`)**:
   - Reuses immutable loaded weights and tied weight handles across all decode steps without whole-model FP32 expansion.
   - Uses `Backend::slice_last_row` via `DecoderModel::forward_last_logits` to project only the final sequence position through `output_norm` and `output.weight` on each uncached decode step, avoiding retention of `[seq_len, vocab_size]` logits.
   - Applies deterministic seeded sampling (`engine-sampler`) in documented order: validation → repetition penalty → greedy short-circuit (`temperature == 0` or `top_k == 1`) → temperature scaling → top-k → stable `f64` softmax → top-p → `Xoshiro256++` categorical draw.
   - Enforces `max_new_tokens`, EOS / multi-EOS, effective context length (`min(max_position_embeddings, backend.max_context_len, user_max_context)`), and streaming `StopSequenceFilter` + `Utf8StreamBuffer` so neither broken UTF-8 sequences nor matched stop sequences are emitted.

## Runtime 3 native KV cache, prompt prefill & incremental decoding

Mutable per-sequence KV cache state is separated from immutable loaded model weights (`&DecoderModel<B>` vs `&mut B::KvCache`) through hardware-neutral interfaces in `engine-kvcache` and `engine-backend`:

1. **Hardware-neutral KV cache specification & budgeting (`engine-kvcache`)**:
   - `KvCacheSpec` sizes cache storage strictly from the model's actual `kv_heads`, `head_dim`, `layer_count`, `max_seq_len`, and storage dtype (`DType::F32` in the Milestone 3 reference). All byte sizes, element counts, and buffer offsets use checked arithmetic.
   - `KvCacheConfig` binds an independent `SequenceId`, hard byte budget (`max_memory_bytes`, capped by `ExecutionCapabilities::max_kv_cache_bytes`), initial token capacity, and bounded growth chunk size (`growth_chunk_tokens`).
   - `KvCache` exposes occupancy, allocated vs utilized memory (`KvCacheMemoryStats`), and `reset` / `reset_for_sequence` without leaking backend-specific buffer layouts (allowing a future Vulkan backend or paged KV allocator to implement the same contract).
2. **Backend-owned cache execution (`engine-backend`, `engine-backend-cpu`)**:
   - `Backend::KvCache` owns per-layer key and value buffers. `Backend` provides `create_kv_cache`, `reserve_kv_cache`, `cached_causal_gqa`, `commit_kv_cache`, and `rollback_kv_cache`.
   - `DecoderModel::prefill` executes the initial prompt starting at position `0`, applies Dhir per-head Q/K RMSNorm before RoPE when required by the profile, applies split-half RoPE to keys at exact absolute positions before storing them in the cache, populates every layer's KV cache, and returns the final prompt-position logits.
   - `DecoderModel::decode_token` / `decode_token_at` compute only the new token's hidden states and Q/K/V projections, append rotated K and V to each layer without whole-cache copying, attend over the valid cached prefix `0..=pos`, and return next-token logits.
   - Any failure mid-step rolls back all layer lengths atomically via `rollback_kv_cache` so layer lengths cannot diverge. Invalid positions, incompatible cache geometries, context-limit overflows, and memory-budget overflows fail explicitly.
3. **Generation integration & regression reference (`engine-models`, `engine-cli`)**:
   - `generate` and `generate_streaming` default to `GenerationExecutionMode::Cached` (one prefill followed by incremental decode steps), while preserving `GenerationExecutionMode::UncachedReference` (exposed via `engine generate --uncached`) and `DecoderModel::forward` / `forward_last_logits` as independent regression references.
   - `generate_streaming_with_cache` allows callers to reuse reset per-sequence caches across requests and prepares the interface for future concurrent multi-request execution without implementing request scheduling in this milestone.

## Runtime 4 native quantized CPU execution

Native block-quantized execution integrates directly into the hardware-neutral `engine-tensor`, `engine-backend`, `engine-backend-cpu`, `engine-models`, and `engine-cli` boundary without changing the RIF 1.1 container format or expanding weights into FP32 memory:

1. **Canonical block registry & scalar reconstruction (`engine-tensor`, `engine-format`)**:
   - `engine-tensor` owns the device- and format-independent `BlockEncoding` registry (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`), `WeightEncoding` (`Dense(DType)` or `Block(BlockEncoding)`), checked row/payload byte geometry, finite binary16 scale validation, and `decode_block` following RIF 1.1 section 3.2 binary32 order without contraction.
   - `engine-format` re-exports the same types and delegates `reference::decode_block` to `engine-tensor`, keeping a single source of truth across wire validation, conversion conformance, and runtime execution.
2. **Role-aware backend capability & upload interface (`engine-backend`, `engine-models`)**:
   - `WeightOp` classifies logical weight usage architecture-independently (`EmbeddingLookup`, `LinearProjection`, `RmsNorm`, `LinearBias`).
   - `ExecutionCapabilities` declares per-operation block encoding slices (`supported_embedding_block_encodings`, `supported_linear_block_encodings`, `supported_norm_block_encodings`) alongside `supported_dense_dtypes` and memory/context limits.
   - `DecoderPreflight::check_tensor` maps each canonical role via `DecoderConfig::role_op` and validates every logical role — including aliases such as tied `output.weight` — before allocating any weights. Unsupported encoding/operation combinations (such as quantized RMSNorm weights or a backend that admits an encoding for embeddings but not linear projections) fail explicitly at preflight with `AdmissionError::Tensor`.
   - `Backend` provides `upload_quantized_weight`, unified `upload_weight`, `weight_encoding`, `weight_shape`, and `weight_byte_len`, plus `BackendError::UnsupportedEncoding` for runtime defense-in-depth.
3. **Packed CPU storage & bounded-buffer scalar kernels (`engine-backend-cpu`)**:
   - `CpuWeight` retains canonical dense (`F32`/`F16`/`BF16`) or packed block (`Q4_0`..`Q6_K`) bytes verbatim inside an `Arc`-shared handle; tied `token_embedding.weight` and `output.weight` share the single packed allocation (`ptr_eq == true`) with zero whole-model FP32 expansion.
   - Quantized `embedding_lookup` decodes only the requested token rows block-by-block directly into the output activation slice.
   - Quantized `matvec` and `matmul` decode one block (`32` or `256` FP32 values, `<= 1 KiB`) at a time on the stack and accumulate strictly in column order `0..k` using binary32 arithmetic, achieving bit-for-bit equivalence with independently decoded FP32 reference tensors. Multi-row `matmul` decodes each weight block once and reuses it across all `m` prompt rows.
   - Mixed dense and quantized tensors execute seamlessly across Llama (`LlamaV1`, `LlamaV2`) and Dhir (`DhirV1`), through prefill, KV caching, rollback, incremental decoding, tokenization, sampling, and streaming CLI generation.

## Runtime 5B–5D native CPU execution optimizations (RIF 1.1 unchanged)

Runtime Milestones 5B, 5C, and 5D accelerate CPU execution strictly inside the backend and leaf kernel layers while keeping the RIF 1.1 format specification (`RIF_FORMAT_SPEC_v1.1.md`), admission preflight, canonical dense/packed weight residency, tied weight ownership, tokenizer semantics, and sampling semantics unchanged:

1. **Zero-copy canonical weight consumption & safety boundary (`engine-cpu-kernels`, `engine-backend-cpu`)**:
   - Runtime-dispatched SIMD kernels (`AVX2 + FMA + F16C`, `AVX2 + FMA`, `AArch64 NEON`) consume canonical dense (`F32`/`F16`/`BF16`) and packed block (`Q4_0`..`Q6_K`) RIF 1.1 buffers directly in-place (`transformed_weight_bytes == 0`), preserving `Arc`-shared tied embedding/output ownership.
   - All `unsafe` SIMD intrinsics remain strictly isolated inside the zero-dependency leaf crate `engine-cpu-kernels` behind capability proof tokens, while all other workspace crates retain `#![forbid(unsafe_code)]` and `CpuReferenceBackend` remains permanently available for bit-exact scalar verification.
2. **Hardware-neutral grouped linear projections (`engine-backend`, `engine-models`)**:
   - `Backend::linear_grouped(&self, input, &[LinearProjection<'_, Self::Weight>])` executes multiple independent same-input projections (`Q/K/V` and `Gate/Up` in `DecoderModel`) without concatenating, duplicating, or transforming canonical RIF weights, and without exposing CPU thread-pool types to `engine-models`.
   - `Backend::linear_grouped` provides a default sequential `Backend::linear` fallback so future backends (including Vulkan) and mock test backends require no mandatory custom implementation.
   - On `CpuBackend`, grouped projections execute within a single coordinated thread-pool dispatch (reducing eligible projection dispatches per transformer layer from `7` to `4`) while preserving individual output shapes, mixed dense/quantized encodings, atomic error propagation, and bit-for-bit parity with independent execution.
3. **Private CPU KV cache layout, SIMD/tiled GQA & bounded auxiliary caches (`engine-backend-cpu`)**:
   - `CpuKvCache` defaults to a private head-major FP32 layout (`[kv_heads][capacity_tokens, head_dim]`) with zero physical padding and identical logical memory accounting (`layers × 2 × capacity_tokens × kv_heads × head_dim × 4`), while retaining `TokenMajor` for `ScalarReference` and layout parity tests. Neither layout leaks through `engine-kvcache` or `engine-models`.
   - Attention executes via runtime-dispatched SIMD kernels (`SimdStandard`) and bounded-tile 2D online softmax (`SimdTiled`, `BC = 32`, `0 B` dynamic heap score scratch), with deterministic thread-count-invariant algorithm selection (`Auto`).
   - Split-half RoPE uses a bounded lazy per-backend `(cos, sin)` cache (`<= 8 MiB` hard cap, checked arithmetic, out-of-cache scalar fallback); `CpuBufferPool` retains bounded reusable activation buffers (`<= 16 MiB`, FIFO eviction) eliminating steady-state decode heap allocations.

## Runtime 5D.2 dense Dhir GGUF

The dense `dhir` GGUF adapter emits the existing `org.rif.dhir` revision 1 profile. The decoder uses per-head Q/K RMSNorm before split-half RoPE in full and cached execution. The CPU backend consumes the original packed projection and embedding rows, uses raw floating-point norm weights, and shares weight handles for the synthesized output alias. Source-provided output weights receive their own handles.

A resident model needs its unique encoded weight bytes plus tokenizer, activations, worker scratch and cache. At official Dhir-2B geometry the logical FP32 KV footprint is 224 KiB per populated token, with additional capacity and workspace overhead. See the real-model evidence and tested resource limits. [Runtime 5D.2 qualification](../validation/runtime-5d2/report.md)

## Runtime 5D.2.1 native weight residency, memory mapping & streaming inference

Runtime Milestone 5D.2.1 decouples weight residency from total model size without altering RIF 1.1, tensor encodings, or numerical execution semantics ([Weight Residency Architecture](WEIGHT_RESIDENCY_ARCHITECTURE.md)):

1. **Validated `WeightSource` abstraction (`engine-format::source`)**:
   - Wraps a validated `RifReader` (`PrivateSnapshot` file, `MappedPrivateSnapshot`, or immutable `SharedBytes`) behind a hardware-neutral trait exposing `model_identity`, `index`, `tensor_descriptor`, `resolve_owner`, `read_tensor`, `read_tensor_range_into`, `read_owner_group_into` (physical-offset-sorted coalesced sequential reads), `copy_tensor_into`, and validated `mapped_tensor_view`.
   - Preserves source immutability: pathname replacement, mutation, or deletion after model open cannot redirect inference reads.
2. **Narrowly scoped private-snapshot mapping boundary (`engine-weights::snapshot`)**:
   - `PrivateSnapshot` wraps OS-private anonymous temporary storage (`tempfile::tempfile_in`, exclusive `share_mode(0) | FILE_FLAG_DELETE_ON_CLOSE` on Windows; unlinked `0600` / `O_TMPFILE` on Linux). `into_readonly_map` verifies exact file length, maps read-only (`no_probe_handle()`), and immediately drops the sole writable file handle before exposing `MappedPrivateSnapshot`. Arbitrary external paths are never mapped directly.
3. **Hardware-neutral zero-copy shared weights (`engine-backend`, `engine-backend-cpu`)**:
   - `SharedWeightBytes` represents owned `Vec<u8>` or validated `Arc` subranges (`MappedPrivateSnapshot` / `SharedBytes`) cleanly through `Backend::upload_shared_weight`, allowing `CpuWeight` to execute existing scalar and AVX2/NEON kernels directly over mapped slices with `0 B` heap weight copies.
4. **Residency policies & scoped RAII leases (`engine-models::residency`, `engine-cli`)**:
   - Supports `Resident` (default, zero-overhead direct handles), `Mapped` (read-only mapped private snapshot), `Streaming` (bounded `FullLayer` or tight-budget `OperatorGroup` streaming with grouped->sequential fallback, coalesced range embedding lookup, 64-row-aligned tiled vocab projection, and depth-1 single-worker asynchronous prefetch), and `Hybrid` (`StablePinned` deterministic subset + streamed remainder, or `Lru`).
   - Enforces checked weight-budget reservations before allocations/reads, prevents eviction of active leases or pinned weights, cancels queued prefetch and atomically rolls back KV cache transactions on I/O or budget failure, and invalidates sessions on fatal storage corruption.
   - Exposed via `engine generate --weight-residency <resident|mapped|streaming|hybrid> --weight-memory-budget <BYTES> --weight-prefetch-depth <0|1> --hybrid-cache-policy <pinned|lru|expert-aware>`.

## Runtime 5D.3 native Mixture of Experts (MoE) & sparse inference

Runtime Milestone 5D.3 adds general-purpose sparse Mixture of Experts execution on top of the unchanged RIF 1.1 container format ([MoE Runtime Architecture](MOE_RUNTIME_ARCHITECTURE.md)):

1. **Architecture profile & canonical expert representation (`engine-format`, `engine-models`)**:
   - Admits `Profile::DhirMoeV1` (`org.rif.dhir_moe`, configuration revision 1) using reusable `MoeConfig` / `RoutingConfig` descriptors while preserving all dense profiles untouched.
   - Represents router weights (`layers.L.moe.router.weight`) and per-expert weights (`layers.L.moe.experts.E.{gate,up,down}.weight`) as independently addressable canonical RIF 1.1 owners (supporting both individual Safetensors experts and losslessly sliced rank-3 GGUF stacked expert tensors).
2. **Hardware-neutral MoE routing & backend primitives (`engine-backend`, `engine-models::moe`)**:
   - Adds `Backend::zeros`, `Backend::gather_rows`, and `Backend::scatter_add_weighted_rows` with default fallbacks; keeps all routing semantics (stable FP32 softmax, deterministic `(prob DESC, expert_id ASC)` top-k selection, optional renormalization, finite-score enforcement, ascending-`expert_id` active batch grouping) inside `engine-models::moe`.
   - Executes expert-grouped prefill (`seq_len > 1`), cross-expert grouped or sequential single-token decode (`seq_len == 1`), and deterministic ascending-`expert_id` output aggregation across dense (`F32`/`F16`/`BF16`) and packed block (`Q4_0`..`Q6_K`) expert weights using existing scalar and SIMD kernels.
3. **Selective expert residency & atomic KV rollback (`engine-models::residency`, `engine-cli`)**:
   - `ExecutionPlan` splits MoE layer entry into shared attention + norms + router ONLY, acquiring only active routed experts after routing completes and never loading unselected experts.
   - Adds `HybridCachePolicy::ExpertAware` (pinning shared norms/routers/attention/output while reserving dynamic LRU cache exclusively for routed experts), known next-expert & next-layer shared prefetch, separated shared/router/expert memory & cache telemetry, and atomic KV cache rollback on any MoE acquisition or execution failure after attention.

## Runtime 5D.4 cross-architecture generalization & CPU runtime hardening

Runtime Milestone 5D.4 generalizes the architecture profile, tokenizer, residency, and CPU execution layers across two additional trained model families without changing RIF 1.1 binary framing or introducing external runtime dependencies ([Architecture Compatibility Matrix](MODEL_ARCHITECTURE_COMPATIBILITY.md), [Runtime 5D.4 Report](../validation/runtime-5d4/report.md)):

1. **Reusable capability matrix & new profiles (`engine-format`, `engine-models`)**:
   - Adds `Profile::Qwen2V1` (`org.rif.qwen2` rev 1) and `Profile::OlmoeV1` (`org.rif.olmoe` rev 1) with declarative `ProfileCapabilities` separating attention biases (`AttentionBiasMode::{None, QkvOnly}`), Q/K norm scope (`QkNormKind::{None, PerHeadRmsBeforeRope, FullProjectionRmsBeforeRope}`), routing semantics (`normalize_topk_weights = true | false`), and padded-vocabulary admission (`allows_padded_vocab`).
   - Preserves zero-overhead bias-free paths (`None` biases) and rejects unsupported combinations (shared experts, mixed dense/MoE layer schedules, active sliding-window attention, `clip_qkv`, router biases) fail-closed.
2. **Cross-architecture native tokenizer (`engine-tokenizer`)**:
   - Adds a zero-dependency `#![forbid(unsafe_code)]` Unicode 15.0 NFC normalizer (`tokenizer/src/nfc.rs`, verified 0 mismatches across all 1,112,064 Unicode scalars), Qwen2 regex pre-tokenizer, profile-gated padded embedding vocabularies, and GGTK `pre = "qwen2"` / `"olmo"` profiles.
3. **Runtime hardening & mapped-mode safety isolation (`engine-models`, `engine-backend-cpu`, `engine-cli`, `engine-weights`)**:
   - `WeightResidencyManager::cancel_pending_prefetch()` now synchronously drains active prefetch waiters while workers drop `InFlightReservation` before signaling completion, guaranteeing `in_flight_reserved_bytes == 0` immediately after any error or KV rollback.
   - `CpuKernelDispatcher::quant_matmul_prepacked` keeps `ms == 1` remainder strips of multi-token `matmul` on the blocked GEMM kernel (preserving `matvec_parallel` for true `m == 1` decode), ensuring `100%` bit-exact `1T`/`2T`/`4T`/`8T` determinism across wide vocabulary matrices (`V = 151,936`).
   - `engine generate --weight-residency mapped` now fails closed unless `--allow-experimental-mapped` is explicitly supplied, pending maintainer approval of the unsafe mapping boundary audited in [mapped-storage-safety-review.md](../validation/runtime-5d4/mapped-storage-safety-review.md).

## Runtime 5E advanced quantized CPU execution & final CPU optimization

Runtime Milestone 5E completes CPU optimization while keeping RIF 1.1, admission preflight, residency contracts, and the hardware-neutral `Backend` boundary intact ([CPU Execution Modes](CPU_EXECUTION_MODES.md), [CPU Kernel Compatibility](CPU_KERNEL_COMPATIBILITY.md), [Activation Quantization](ACTIVATION_QUANTIZATION.md), [Runtime 5E Report](../validation/runtime-5e/report.md)):

1. **Hardware-neutral batched & exact linear extensions (`engine-backend`, `engine-models`)**:
   - Adds `BatchLinearOp<'a, T, W>` + `Backend::linear_batch` (with default sequential `Backend::linear` fallback) so `DecoderModel` batches independent sparse MoE expert projections (decode expert `down` projections and budget-headroom-bounded prefill expert waves) without exposing CPU scheduling internals.
   - Adds `Backend::linear_exact` (defaulting to `Backend::linear`) so MoE router projections remain permanently on the exact numerical path even when opt-in approximate integer dot execution is enabled.
2. **Dynamic workload-aware CPU scheduling (`engine-backend-cpu`)**:
   - Extends `CpuThreadPool` and `CpuKernelDispatcher` with cost-weighted, projection-boundary-preserving dynamic tile work-stealing across mixed dense/quantized projections (`DirectSerial`, `IndependentParallel`, `GroupedDynamic`), atomic worker error cancellation, SMT oversubscription detection, and low-overhead worker imbalance telemetry — eliminating the Runtime 5D.4 grouped decode regression on `Dhir-2B`.
3. **Complete 10/10 exact SIMD coverage & opt-in native integer SIMD dot products (`engine-cpu-kernels`, `engine-backend-cpu`, `engine-cli`)**:
   - Completes native AVX2+FMA (+F16C) `ExactFp32Simd` fused `matvec` and `A_pack` `matmul` kernels across all ten RIF 1.1 block encodings (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`) with zero persistent weight repacking (`transformed_weight_bytes == 0`).
   - Adds explicitly opt-in `CpuExecutionMode::FastIntDotSimd` (`engine generate --cpu-mode int-dot`) with bit-exact temporary `Q8_0` / `Q8_K` activation packing (`[-127, +127]` saturation-free `VPMADDUBSW` proof), execution-scoped packing reuse across grouped projections, bounded scratch accounting (`<= 16 MiB` hard cap), and observable kernel-usage diagnostics. `Auto` remains `ExactFp32Simd`.
4. **Vulkan Milestone 6 readiness**:
   - Preserves the hardware-neutral `Backend`, `ExecutionCapabilities`, `WeightSource`, `SharedWeightBytes`, and `KvCache` traits cleanly without leaking CPU worker pools, head-major CPU layouts, or temporary `Q8_0`/`Q8_K` host buffers into `engine-models` or `engine-format` ([CPU Optimization Handoff](../validation/runtime-5e/cpu-optimization-handoff.md)).

## Runtime 6A native Vulkan backend foundation (RIF 1.1 unchanged)

Runtime Milestone 6A establishes the native headless Vulkan 1.2 compute execution infrastructure inside `backend-vk/` (`engine-backend-vk`) without modifying RIF 1.1, adding external inference runtimes, or breaking CPU-only builds ([Vulkan Backend Architecture](VULKAN_BACKEND_ARCHITECTURE.md), [Vulkan Safety Boundary](VULKAN_SAFETY_BOUNDARY.md)):

1. **Dynamic Vulkan loader & headless device discovery (`engine-backend-vk`, `engine-cli`)**:
   - Dynamically loads the platform Vulkan loader (`ash::Entry::load()`) only when Vulkan commands or explicit `--backend vulkan` execution are requested; ordinary CPU builds (`cargo build -p engine-cli --no-default-features`) and CPU generation commands require zero Vulkan SDK or loader presence.
   - Enumerates physical devices (`engine devices`, `engine gpu inspect`), distinguishes discrete, integrated (UMA), virtual, and software (`PHYSICAL_DEVICE_TYPE_CPU`) Vulkan implementations, refuses silent software substitution without `--allow-software-vulkan`, and enforces deterministic selection by index, `deviceUUID`, or `Auto`.
   - Separates **hardware-supported**, **runtime-enabled**, **engine-implemented**, and **hardware-qualified** capabilities cleanly.
2. **Bounded GPU memory, staging transfers, synchronization & validated SPIR-V shaders**:
   - Enforces explicit GPU memory budgets (`VkMemoryBudgetConfig`) with a bounded coalescing slab suballocator + dedicated fallback, non-coherent `nonCoherentAtomSize` isolation/range helpers, RAII `Arc`-shared `VkBuffer` handles, and zero-length sentinel semantics.
   - Provides chunked host<->device and device<->device transfers (`VkTransferEngine`), including streaming `upload_from_reader` demonstrating the future bounded-chunk `WeightSource` -> staging -> device-local weight path without duplicating models on the host heap.
   - Implements single-queue command recording (`VkCommandExecutor` / `VkCommandBatch`), explicit `vkCmdPipelineBarrier` memory dependencies, fence (+ optional Vulkan 1.2 timeline semaphore) synchronization, in-flight resource retention, deferred-release accounting, GPU timestamp profiling, and embedded offline-validated (`spirv-val --target-env vulkan1.2`) foundation compute shaders (`vector_add`, `vector_scale`, `copy_bytes`), verified end-to-end via `engine gpu self-test`.
3. **Fail-closed hardware-neutral `Backend` integration (`VkBackend`)**:
   - `VkBackend` implements `engine_backend::Backend` advertising empty `supported_dense_dtypes` and `supported_*_block_encodings` slices (`&[]`) so `DecoderPreflight` fails closed cleanly when full LLM GPU inference is requested prematurely (`engine generate --backend vulkan`).
   - Explicit Vulkan requests never silently fall back to CPU; full transformer GPU operators (`dense linear`, `quantized linear`, `rms_norm`, `rope`, `swiglu`, `attention`, `GPU KV cache`, `MoE`) belong to Runtime Milestone 6B+.

## Runtime 6B native dense Vulkan tensor operators (RIF 1.1 unchanged)

Runtime Milestone 6B implements the native dense GPU tensor operator suite inside `backend-vk/` (`engine-backend-vk`) directly behind the existing hardware-neutral `engine_backend::Backend` contract without modifying RIF 1.1, adding persistent FP32 weight copies, or prematurely enabling full GPU LLM generation ([Vulkan Dense Operators](VULKAN_DENSE_OPERATORS.md), [Vulkan Dense Storage](VULKAN_DENSE_STORAGE.md), [Vulkan Execution Scopes](VULKAN_EXECUTION_SCOPES.md)):

1. **Device-resident dense weights & activations (`VkWeight`, `VkTensor`)**:
   - `VkWeight` stores original canonical RIF 1.1 `F32`, `F16`, and `BF16` byte payloads verbatim in device-local GPU memory (with bounded 0- or 2-byte tail padding for portable 32-bit word access on odd 16-bit counts), sharing allocations via `Arc` on `clone()` so tied `token_embedding.weight` / `output.weight` never duplicate VRAM.
   - `VkTensor` keeps FP32 activations device-resident with metadata-only `reshape` (zero GPU allocations/copies/dispatches), aligned-offset zero-copy `slice_last_row` (device-local copy fallback if needed; zero CPU readback), `vkCmdFillBuffer` `zeros`, and explicit synchronized host readback (`tensor_to_f32_vec`).
2. **Portable Vulkan 1.2 dense compute kernels & execution scopes**:
   - Embeds 22 new offline-validated (`spirv-val --target-env vulkan1.2`) SPIR-V 1.5 compute shaders implementing `embedding_lookup`, `matvec`, tiled `matmul` (`16x64` & `64x64`), `linear` / `linear_exact` with fused optional `F32`/`F16`/`BF16` bias, `linear_grouped`, `linear_batch`, `rms_norm` (`1D`/`2D`/`3D` per-head & full-proj), quadrant-reduced polynomial `rope_split_half`, overflow-safe `swiglu`, and `add`, plus opt-in capability-gated subgroup-assisted `matvec`.
   - `VkExecutionScopeManager` batches dependent operators and sibling grouped projections into bounded command buffers with minimal dependency barriers, recorded-vs-submitted resource retention, cross-submission timeline chaining, bounded post-completion `VkActivationPool` recycling, and atomic invalidation on aborted scopes.
3. **Explicit full-model admission gate (`engine-backend`, `engine-models`)**:
   - `ExecutionCapabilities::supports_full_model_execution()` (`max_context_len > 0`) is enforced at `DecoderPreflight::check_model`; `VkBackend::capabilities()` remains fail-closed (`max_context_len = 0`) until Runtime Milestone 6C implements and qualifies native GPU `causal_gqa` and GPU `KvCache`.
   - Extended CLI diagnostics expose `engine gpu self-test --suite dense-ops` and `engine gpu benchmark --operator <OP> --dtype <DTYPE>` while `engine generate --backend vulkan` continues to fail closed without CPU fallback.

## Runtime 6C native Vulkan attention, GPU KV cache & end-to-end dense LLM inference (RIF 1.1 unchanged)

Runtime Milestone 6C completes end-to-end native dense transformer inference on Vulkan 1.2 directly through the existing hardware-neutral `DecoderModel<VkBackend>`, `Tokenizer`, `Sampler`, and `generate_streaming` APIs without changing RIF 1.1 or introducing a Vulkan-specific model fork ([Vulkan Attention](VULKAN_ATTENTION.md), [Vulkan KV Cache](VULKAN_KV_CACHE.md), [Vulkan KV Cache Transactions](VULKAN_KV_CACHE_TRANSACTIONS.md), [Vulkan Dense Model Execution](VULKAN_DENSE_MODEL_EXECUTION.md)):

1. **Portable bounded-memory online-softmax causal GQA (`VkBackend::causal_gqa`, `cached_causal_gqa`)**:
   - Embeds 4 additional offline-validated (`spirv-val --target-env vulkan1.2`) SPIR-V 1.5 shaders (`attn_kv_append`, `attn_decode_gqa`, `attn_prefill_token_major`, `attn_prefill_head_major`, bringing the embedded set to 29 validated modules), requiring `< 16 KiB` shared memory and `0 B` global score matrix scratch.
   - Supports MHA, GQA, and MQA geometries up to `head_dim <= 256` without duplicating KV heads, enforces strict causal masking, and performs GPU-side numerical status detection (`ATTN_STATUS_FLAG_*`) verified at the existing completion boundary without extra activation readbacks.
2. **Device-resident FP32 GPU KV cache & transactional commit/rollback (`VkKvCache`)**:
   - Stores FP32 K and V in private head-major device-local buffers `[kv_heads, capacity_tokens, head_dim]` per layer (`VkBufferRole::KvCache`) with checked memory accounting, bounded device-local `vkCmdCopyBuffer` head-major growth migration (zero host readback), completion-verified atomic commit, safe recorded/submitted rollback, and fail-closed timeout/device-lost quarantine.
3. **Scoped dense model admission & explicit Vulkan CLI (`engine-backend`, `engine-models`, `engine-cli`)**:
   - Extends `ExecutionCapabilities` with hardware-neutral `supports_moe`, `supports_streaming_residency`, `max_head_dim`, and `max_storage_buffer_bytes` enforced by `DecoderPreflight`.
   - `VkBackend` admits qualified dense resident models (`LlamaV1`, `LlamaV2`, `DhirV1`, `Qwen2V1`) with `F32`/`F16`/`BF16` weights while keeping all 10 packed block encodings (Runtime 6D), GPU weight streaming/hybrid residency (Runtime 6F), and sparse GPU MoE (Runtime 6G) explicitly fail-closed.
   - `engine generate --model <RIF> --backend vulkan [--device <auto|INDEX|UUID>] [--gpu-memory-budget <N>] [--vulkan-validation]` runs conservative peak-memory preflight (`VkModelMemoryEstimate`), executes completely device-resident with 1 final logits readback per step, streams text identically to CPU, and never silently falls back to CPU.

## Dense and encoded access

| Storage | Access contract |
|---|---|
| Raw | `TensorEncoding::Raw` describes little-endian, contiguous row-major values in the tensor's logical dtype. Consumers explicitly handle byte order, alignment and execution dtype. |
| Block | `TensorEncoding::Block` and its `BlockSpec` identify the canonical stored layout, block byte count and values per block. Logical dtype is F32. The final dimension is the row width and consists of whole blocks. A backend can consume packed rows or create its own derived buffers while retaining canonical storage. |
| Reference decode | `reference::decode_block` consumes one complete encoded block and an exactly sized caller-owned F32 slice. It supports bounded, explicitly budgeted decoding. It leaves the source bytes intact. |
| Alias | `shared_with` names the direct owner ID in the same index. The validated reader resolves byte access through the shared range. Allocate or cache canonical storage by owner ID and preserve each alias's independent logical operation. Borrowed bytes follow the slice lifetime. |

Use `tensor_bytes` with a slice-backed reader, `read_tensor` for an owned copy subject to the configured byte limit (64 MiB by default), or `copy_tensor` for bounded-memory transfer to a sink. Streaming write boundaries are byte boundaries. A block consumer should buffer a partial block until it has a complete one. `copy_section` transfers validated section bytes, including opaque tokenizer assets. Runtime assets require their own bounded parser and compatibility checks.
