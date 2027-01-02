# Runtime Milestone 6D Handoff — Native Packed Quantized GPU Execution

**From:** Runtime Milestone 6C (Native Vulkan Attention, GPU KV Cache & End-to-End Dense LLM Inference — Qualified on NVIDIA GTX 1650 Ti & Intel UHD Graphics)  
**To:** Runtime Milestone 6D (Native Packed Quantized Vulkan Weight Storage & Compute)

---

## 1. Ready-to-Reuse Infrastructure (Unchanged in Runtime 6D)

Runtime Milestone 6C establishes the complete end-to-end native Vulkan dense transformer runtime behind the hardware-neutral `DecoderModel<VkBackend>` abstraction. The following subsystems require **zero architectural redesign** for Runtime 6D:

- **Attention & online softmax**: `attn_kv_append`, `attn_decode_gqa`, `attn_prefill_token_major`, `attn_prefill_head_major` operate purely on FP32 activations and FP32 KV caches and are 100% weight-dtype agnostic.
- **GPU KV cache & transactions**: `VkKvCache` (head-major FP32 storage, device-local growth migration, completion-verified commit, safe rollback/quarantine, 4-byte GPU status word) is completely independent of weight encoding.
- **Execution scopes & batching**: `VkExecutionScopeManager`, `VkExecutionScopeGuard`, automatic compute barriers, transient backpressure draining, activation buffer pooling (`VkActivationPool`), and timeline semaphore tracking work identically for quantized dispatches.
- **Elementwise / positional / normalization operators**: `rms_norm` (for dense FP32/F16/BF16 norm scales), `rope_split_half`, `swiglu`, `add`, `reshape`, `slice_last_row`, `zeros`, and `tensor_to_f32_vec` reuse unchanged.
- **Model orchestration & CLI**: `DecoderModel<VkBackend>`, `WeightResidencyManager` (`Resident`), tokenizer, CPU sampler, UTF-8 streaming, and `engine generate --backend vulkan` require only capability/preflight updates once quantized ops pass conformance.

---

## 2. Extending the Weight Upload & Storage Boundary (`VkWeight`)

Currently `VkBackend::upload_quantized_weight` (`backend-vk/src/backend.rs`) fails closed, and `VkWeight` (`backend-vk/src/tensor.rs`) represents dense `F32`/`F16`/`BF16` weights.

To preserve RIF 1.1's zero-repacking invariant (no whole-model GPU F32/F16 dequantization):

1. **Extend `VkWeightStorage` enum** (private to `backend-vk`):
   - `Dense { dtype: DType }` (existing `F32`/`F16`/`BF16` canonical bytes)
   - `Quantized { encoding: BlockEncoding, block_len: usize, block_bytes: usize, blocks_per_row: usize }` for all 10 RIF 1.1 block encodings:
     - Legacy 32-element blocks: `Q4_0` (`18 B`), `Q4_1` (`20 B`), `Q5_0` (`22 B`), `Q5_1` (`24 B`), `Q8_0` (`34 B`)
     - K-quant 256-element super-blocks: `Q2_K` (`84 B`), `Q3_K` (`110 B`), `Q4_K` (`144 B`), `Q5_K` (`176 B`), `Q6_K` (`210 B`)
2. **Alignment & byte-addressed storage**:
   - Note that `Q4_0` (`18 B`), `Q5_0` (`22 B`), `Q8_0` (`34 B`), `Q3_K` (`110 B`), and `Q6_K` (`210 B`) are **not** 4-byte multiples!
   - Upload raw canonical RIF block bytes verbatim into `VkBuffer` (with 0–3 bytes trailing zero padding to a 4-byte `uint` boundary, just like dense odd-element F16/BF16 buffers) and read packed bytes portably via `uint32` word extraction (`load_u8`, `load_u16`, `load_f16` helpers in GLSL) so the baseline Vulkan 1.2 path does **not** require `VK_KHR_8bit_storage` or `VK_KHR_16bit_storage`.
   - Preserve tied `token_embedding.weight` / `output.weight` `Arc<VkWeight>` sharing (`upload_shared_weight` / `upload_quantized_weight`).
3. **Memory accounting**: `unique_resident_weight_logical_bytes` tracks the exact canonical packed RIF byte size (e.g., `SmolLM2-135M-Q4_K_M` ~`105 MB`, `SmolLM2-1.7B-Q4_K_M` ~`1.06 GB`, `Dhir-2B-Q8_0` ~`2.16 GB`), unlocking 1.7B–3B models inside the GTX 1650 Ti's `3.87 GiB` VRAM!

---

## 3. Portable GLSL Quantized Block Decoding Helpers

Author an original, clean-room shared GLSL include `backend-vk/shaders/quant_decode.glsl` (analogous to `dense_decode.glsl`) implementing exact bit-for-bit RIF 1.1 block decoders matching `engine-format::quant` and `engine-backend-cpu`:

- `load_u8(byte_off)`, `load_i8(byte_off)`, `load_u16(byte_off)`, `load_f16(byte_off)` from `readonly buffer W { uint w_words[]; }` using pure 32-bit shifts/masks (100% portable Vulkan 1.2; zero `uint8_t`/`float16_t` extension dependency).
- Per-encoding inline dequantize helpers for `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, accumulating all dot products strictly in FP32.
- **Verification shader (`quant_decode_verify.comp`)**: Exhaustively verify GPU dequantization of all 10 encodings on synthetic edge-case blocks (subnormals, negative scales, min/max quants, boundary bit-packs) bit-for-bit (or `<= 1e-6`) against `engine-format`'s canonical CPU decoders before qualifying linear shaders.

---

## 4. Required Native Quantized Compute Shaders

Keep activations strictly FP32 in Runtime 6D (no temporary GPU activation quantization in baseline 6D; optional `VK_KHR_shader_integer_dot_product` / DP4a experiments remain strictly capability-gated and opt-in if explored later):

1. **Native quantized embedding lookup (`quant_embedding_<enc>.comp`)**:
   - Required for tied quantized `token_embedding.weight` (e.g., `Q4_K`, `Q6_K`, `Q8_0`, `Q4_0`, etc., as used in `SmolLM2-135M-Q4_K_M`, `SmolLM2-1.7B-Q4_K_M`, `Qwen2.5-0.5B-Q4_K_M`, `Dhir-2B-Q8_0`).
   - Maps `(tok_idx, col)` to `(block_idx, lane_in_block)` and decodes directly into FP32 output activation rows.
2. **Native quantized matvec (`quant_matvec_<enc>.comp`, `M == 1` decode path)**:
   - One warp/sub-workgroup per output row walking along blocks in `K`, dequantizing on the fly in registers into FP32 FMA accumulation (no intermediate dequantized buffer in VRAM!).
   - Must support optional mixed-dtype `F32`/`F16`/`BF16` bias (for Qwen2 quantized models with QKV bias) and `linear_grouped` (Q/K/V, Gate/Up).
3. **Native quantized matmul (`quant_matmul_<enc>.comp`, `M > 1` prefill path)**:
   - Tiled `[BM, BN]` workgroup over FP32 activation rows `X[M, K]` and packed weight rows `W[N, K]`, caching `X` tiles in shared memory (`< 16 KiB`) and streaming dequantized weight blocks directly into FP32 register accumulators.
   - Supports arbitrary non-divisible `M` and `N`, optional bias, and `linear_grouped`.
4. **Offline compilation & manifest**: Add all new `.comp` shaders to `backend-vk/shaders/build_shaders.ps1` and `manifest.json`, compiled for `--target-env=vulkan1.2 --target-spv=spv1.5` and verified with `spirv-val --target-env vulkan1.2`.

---

## 5. Capability Admission Updates

Only after all 10 encodings pass unit decode verification, operator parity (`embedding_lookup`, `matvec`, `matmul`, `linear`, `linear_grouped`), and real quantized model conformance on both physical GPUs:

- Update `VkBackend::execution_capabilities()` (`backend-vk/src/backend.rs`) to populate `supported_embedding_block_encodings` and `supported_linear_block_encodings` with the qualified `BlockEncoding` slice (all 10 RIF encodings once qualified, or strictly the subset qualified).
- Flip `VkImplementedCapabilities::quantized_linear = true`.
- Keep `supports_moe = false` (deferred to Runtime 6G) and `supports_streaming_residency = false` (deferred to Runtime 6F).
- Update `estimate_dense_model_memory` (rename/generalize to `estimate_resident_model_memory`) so `unique_resident_weight_logical_bytes` uses canonical packed byte sizes (already reported by `RifReader::tensor_info().byte_len`), while remembering to adjust default `max_device_local_bytes` / CLI `--gpu-memory-budget` cleanly for `~2.16 GiB` models like `Dhir-2B-Q8_0.rif` on the `3.87 GiB` GTX 1650 Ti.

---

## 6. Independent CPU Quantized Reference Validation Strategy

Validate Runtime 6D against the existing independent CPU quantized implementations (`CpuReferenceBackend` scalar and `CpuBackend` `ExactFp32Simd` FP32-dequantized path; **not** int-dot approximate path as primary oracle):

1. **Block-decoder parity**: All 10 encodings (`Q4_0`..`Q6_K`) dequantized on GPU vs `engine-format::quant` CPU reference (`max_abs <= 1e-6`, `0` NaN).
2. **Operator parity**: `embedding_lookup`, `matvec`, `matmul`, `linear` (with F32/F16/BF16 bias), `linear_grouped` across all 10 encodings (`max_abs <= 1e-4` vs `CpuReferenceBackend`).
3. **Real pinned quantized RIF 1.1 artifacts already on disk**:
   - `SmolLM2-135M-Instruct-Q4_K_M.rif` (`LlamaV2`, `105.5 MB`, `Q4_K`/`Q5_0`/`Q6_K`/`Q8_0`)
   - `SmolLM2-135M-Instruct-Q8_0.rif` (`LlamaV2`, `Q8_0`)
   - `Qwen2.5-0.5B-Instruct-Q4_K_M.rif` (`Qwen2V1`, QKV bias + mixed K-quants)
   - `SmolLM2-1.7B-Instruct-Q4_K_M.rif` (`LlamaV2`, `1.06 GB` — unlocks the first 1.7B real model on the GTX 1650 Ti!)
   - `Dhir-2B-Q8_0.rif` (`DhirV1`, per-head QK-norm + `Q8_0`, `2.16 GB` — fits inside the GTX 1650 Ti `3.37 GiB` advisory budget with `--gpu-memory-budget` >= `2.6 GiB`!)
4. **Full-model gates**: Maintain the Runtime 6C numerical gates (`max_abs <= 1e-3`, `cosine >= 0.99999`, exact top-1 and greedy token match vs FP32-dequantized CPU SIMD), Khronos Core + Sync + GPU-AV (`0` errors), and controlled quantized CPU (`ExactFp32Simd` & `IntDotSimd`) vs Vulkan GPU prefill/decode comparisons.
