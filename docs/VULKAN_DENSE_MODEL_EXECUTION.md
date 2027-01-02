# End-to-End Native Dense Model Execution on Vulkan (Runtime Milestone 6C)

**Shared Orchestration:** `models/src/decoder.rs` (`DecoderModel<B: Backend>`, `#![forbid(unsafe_code)]`)  
**CLI Entry:** `engine generate --model <RIF> --backend vulkan [--device <auto|INDEX|UUID>]`  
**Invariant:** Zero Vulkan-specific transformer model fork; zero silent CPU fallback.

---

## 1. End-to-End Dataflow

```mermaid
flowchart LR
    RIF["RIF 1.1 Artifact<br/>(F32 / F16 / BF16)"] --> ADM["DecoderPreflight +<br/>VkModelMemoryEstimate"]
    ADM --> LOAD["Bounded 4 MiB Chunked H2D<br/>Unique Owners -> VkWeight<br/>(Tied Arc Sharing)"]
    LOAD --> MOD["DecoderModel&lt;VkBackend&gt;"]
    MOD --> EMB["embedding_lookup<br/>(Device FP32)"]
    EMB --> LYR["Layers 0..L-1<br/>RMSNorm -> QKV -> [QK-Norm] -> RoPE<br/>-> KvAppend + Online-Softmax GQA<br/>-> OutProj + Resid -> FFN + SwiGLU + Resid"]
    LYR --> LAST["slice_last_row -> output_norm -> lm_head"]
    LAST --> RB["Single Explicit Logits Readback<br/>(tensor_to_f32_vec, 1/step)"]
    RB --> COM["commit_kv_cache<br/>(4 B status check, 0 extra wait)"]
    COM --> SAMP["Existing CPU Sampler &<br/>UTF-8 Streaming Tokenizer"]
```

- **Uncached forward**: `forward_logits` / `forward_last_logits` / `forward_observed` execute the full transformer stack on Vulkan with `causal_gqa` (`PrefillTokenMajor` / `DecodeGqa`).
- **Cached prompt prefill**: `prefill(prompt_tokens, &mut cache)` reserves KV capacity, executes all layers using `cached_causal_gqa` (`KvAppend` + `PrefillHeadMajor` / `DecodeGqa`), slices the last row, computes vocabulary logits, reads back only `[vocab_size]` FP32 logits, and commits the KV transaction.
- **Incremental decode**: `decode_token(token_id, &mut cache)` processes only the single new token (`q_seq = 1`), preserving exact absolute RoPE positions (`start_pos = cache.seq_len()`) and attending over `[0 .. start_pos + 1)` via `DecodeGqa`.
- **Zero intermediate activation readbacks**: Across all 24–30+ layers, every intermediate tensor stays device-resident in `VkTensor` (recycled through `VkActivationPool`). Exactly one logits vector per step is transferred D2H (plus 4-byte status verification).
- **Execution scope batching**: Commands automatically batch inside `VkExecutionScopeManager` (default watermark `128` dispatches/batch, `2048` bounded descriptor sets with proactive in-flight reclamation), avoiding per-operator or per-layer host waits while bounding transient in-flight memory.

---

## 2. Capability Admission & Fail-Closed Boundaries

`VkBackend::capabilities()` and `DecoderPreflight` enforce explicit admission:

| Feature / Property | Runtime 6C Vulkan Status | Enforcement Point |
|---|---|---|
| Dense profiles `LlamaV1`, `LlamaV2`, `DhirV1` (per-head Q/K RMSNorm), `Qwen2V1` (QKV bias) | **ADMITTED** (for qualified dense weights & head geometry) | `DecoderPreflight::check_model` |
| Dense weight dtypes `F32`, `F16`, `BF16` and mixed dense dtypes | **ADMITTED** (canonical bytes preserved; zero FP32 expansion) | `DecoderPreflight::check_tensor` |
| Tied embedding/output weights (`shared_with`) | **ADMITTED** (`VkWeight::clone` shares single GPU `VkBuffer`) | `DecoderModel::load_resident_from_reader` |
| All 10 packed block encodings (`Q4_0`..`Q6_K`) | **UNSUPPORTED / FAIL-CLOSED** (scheduled Runtime 6D) | `DecoderPreflight::check_tensor` + `VkBackend::upload_quantized_weight` |
| Sparse MoE (`DhirMoeV1`, `OlmoeV1`, even with dense BF16 weights) | **UNSUPPORTED / FAIL-CLOSED** (scheduled Runtime 6G) | `DecoderPreflight::check_model` (`supports_moe = false`) |
| Non-resident weight policies (`Streaming`, `Hybrid`, `Mapped`) | **UNSUPPORTED / FAIL-CLOSED** (scheduled Runtime 6F) | `DecoderPreflight::check_model` (`supports_streaming_residency = false`) |
| Attention `head_dim > 256` | **UNSUPPORTED / FAIL-CLOSED** | `DecoderPreflight::check_model` (`max_head_dim = 256`) |
| Oversized dense models exceeding configured budget or VRAM heap | **BLOCKED / FAIL-CLOSED** | `VkBackend::estimate_dense_model_memory` + `VkMemoryManager` |

---

## 3. Conservative GPU Memory Preflight & Mid-Load Failure Cleanup

Before uploading weights via CLI, `VkBackend::estimate_dense_model_memory` calculates:

```text
estimated_peak_device_bytes =
    unique_resident_weight_logical_bytes
  + weight_padding_bytes          (<= 2 B per 16-bit owner)
  + allocator_backing_overhead    (~2% + slab granule)
  + kv_cache_bytes                (layer_count * kv_heads * head_dim * tokens * 8)
  + peak_activation_bytes         (concurrent layer + logits tensors)
  + attention_scratch_bytes       (RoPE inv_freq + token IDs + status word; 0 B score matrix)
  + (host_staging_bytes if UMA)   (shared-heap UMA accounting)
```

If an upload fails mid-model (e.g., tight GPU budget exhaustion after uploading several owners), `DecoderModel` drops all partially uploaded `VkWeight` handles immediately, releasing their device allocations while preserving independent allocations on the same `VkDeviceContext` so subsequent valid loads succeed without recreating the Vulkan device.

---

## 4. Explicit CLI Usage & Diagnostics

```powershell
engine generate \
  --model target/runtime4-models/SmolLM2-135M-Instruct-f16.rif \
  --backend vulkan \
  --device 0 \
  --prompt "Explain how neural networks work." \
  --max-tokens 32
```

Supported Vulkan-specific CLI flags:
- `--backend vulkan` (CPU remains default; never silently falls back to CPU)
- `--device <auto|INDEX|UUID>`
- `--gpu-memory-budget <BYTES>`
- `--max-kv-cache-bytes <BYTES>`
- `--max-context <N>`
- `--vulkan-validation` (enables Khronos Core + Synchronization Validation)
- `--vulkan-subgroup` (opt-in subgroup-assisted matvec where supported)
- `--uncached` (uncached reference GPU execution mode)

All generation text streams cleanly to `stdout`; structured GPU device, policy, memory, KV cache, execution/transfer, and timing diagnostics emit on `stderr`.
