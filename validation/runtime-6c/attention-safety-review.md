# Runtime Milestone 6C — Attention Shader & Vulkan Safety Review

**Status:** **PASS**  
**Scope:** All 4 new Vulkan 1.2 / SPIR-V 1.5 attention and KV-append compute shaders, the Runtime 6C Vulkan Rust modules (`backend-vk/src/kvcache.rs` and updates to `backend.rs`, `scope.rs`, `command.rs`, `memory.rs`, `sync.rs`, `pipeline.rs`, `shader.rs`), Khronos Core + Synchronization Validation, and GPU-Assisted Validation (GPU-AV).

---

## 1. Safety Boundary & Zero New `unsafe` Code

Runtime Milestone 6C preserves the workspace safety boundary unchanged:

- **13 non-FFI crates** (`engine-backend`, `engine-backend-cpu`, `engine-cli`, `engine-conformance`, `engine-format`, `engine-kvcache`, `engine-models`, `engine-sampler`, `engine-scheduler`, `engine-server`, `engine-tensor`, `engine-tokenizer`) retain `#![forbid(unsafe_code)]`.
- **`engine-backend-vk`** retains `#![deny(unsafe_code)]` at crate root.
- **Zero (`0`) new `unsafe` blocks, `unsafe fn`, or `unsafe impl` items** were added in Runtime 6C (`git diff backend-vk/src/` adds zero `unsafe` code; `backend-vk/src/kvcache.rs` has `0` unsafe blocks). All new Vulkan GPU work reuses the audited Runtime 6A/6B safe command-recording, descriptor-binding, memory-allocation, and timeline-semaphore wrappers (`VkDeviceContext`, `VkCommandExecutor`, `VkExecutionScopeManager`, `VkMemoryManager`, `VkTransferEngine`).

---

## 2. Offline Shader Inventory & Reproducibility (`backend-vk/shaders/manifest.json`)

All 4 new shaders are original GLSL 450 sources compiled offline with `glslc --target-env=vulkan1.2 --target-spv=spv1.5 -O -fentry-point=main` (`shaderc v2026.4`) and verified with `spirv-val --target-env vulkan1.2` (`SPIRV-Tools v2026.4`). All 25 Runtime 6A/6B SPIR-V artifacts retain identical SHA-256 digests (`29` verified embedded SPIR-V modules total; zero runtime shader compilation).

| Shader | Category | Required Capability | Workgroup | Shared Memory | SPIR-V Bytes | SPIR-V SHA-256 |
|---|---|---|---:|---:|---:|---|
| `attn_kv_append` | `attention_baseline` | `vulkan_1_2_baseline` | `256×1×1` | `0 B` | `2,584` | `7bda5c0fe5432412b2cc88e85ce7a8b8395ce0578598dc7796834c879ee45144` |
| `attn_decode_gqa` | `attention_baseline` | `vulkan_1_2_baseline` | `64×1×1` | `9,516 B` (`<= 9,552 B` padded) | `12,924` | `5d29ca2679ce53a30a3ca3a10a6f32e5887756ebd8892dcda465196505d426a3` |
| `attn_prefill_token_major` | `attention_baseline` | `vulkan_1_2_baseline` | `64×1×1` | `12,720 B` | `15,164` | `e55d6e94a91af6b55679eab6e373b0842bf9c5ad378b7d10cb91e800ef882204` |
| `attn_prefill_head_major` | `attention_baseline` | `vulkan_1_2_baseline` | `64×1×1` | `12,720 B` | `15,036` | `3830345236294e5554303db8771fc4ccf24227523c5d167cc6724d586488bce1` |

Shared include: `backend-vk/shaders/attn_prefill_common.glsl` (SHA-256 `cee358ac3e8021bb5f0223b3cd554689cd89dffc6aba6b7a9b5be634aa3aeffc`).

---

## 3. Shader-by-Shader Static Audit

### 3.1 `attn_kv_append.comp`

- **Storage buffer bounds**: Host validates `q_seq`, `kv_heads`, `head_dim`, `start_pos + q_seq <= capacity_tokens`, exact source tensor shape `[q_seq, kv_heads, head_dim]`, checked `u32` element counts, and `maxStorageBufferRange`. Inside the shader, `idx >= total` exits early and `pos >= pc.capacity_tokens` provides a defense-in-depth guard before writing `k_cache[dst_idx]` and `v_cache[dst_idx]`.
- **Committed prefix protection**: `pos = pc.start_pos + t` with `t in [0, q_seq)` and `start_pos == committed_seq_len`. Committed positions `[0, committed_seq_len)` are never written.
- **Shared memory & barriers**: `0 B` shared memory, `0` barriers.
- **Integer arithmetic**: All push-constant dimensions and `q_seq * kv_heads * head_dim`, `kv_heads * capacity_tokens * head_dim`, and `k_in_offset` / `v_in_offset` are checked in Rust (`u32::try_from`, `checked_mul`, `checked_add`) before dispatch. 2D `(grid_x, grid_y, 1)` grid folding ensures `maxComputeWorkGroupCount[0]` (`65,535`) is never exceeded.

### 3.2 `attn_decode_gqa.comp`

- **Storage buffer bounds**: One workgroup per query head (`qh = gl_WorkGroupID.y * grid_x + gl_WorkGroupID.x`). Uniform early return for `qh >= pc.q_heads` and invalid push constants (`head_dim == 0 || head_dim > 256 || kv_heads == 0 || attend_len == 0`, setting status bit `2`).
  - `q_data[q_base + d]`: `d < head_dim`, `qh < q_heads`.
  - `k_data[k_tile_base + e]`, `v_data[v_tile_base + e]`: `kvh = qh / (q_heads / kv_heads) < kv_heads`, `k0 + tile_len <= attend_len <= kv_stride_tokens`, `e < tile_len * head_dim`.
  - `out_data[out_base + d]`: `d in {tid, tid+64, tid+128, tid+192}` each guarded by `< pc.head_dim`.
- **Shared memory bounds**:
  - `s_q[256]` (`1,024 B`), `s_kv[8 * 256]` (`8,192 B`), `s_part[8][8]` (`256 B`), `s_weights[8]` (`32 B`), `s_alpha`, `s_inv_sum`, `s_tile_valid` (`12 B`) -> `9,516 B` (`< 16,384 B` Vulkan 1.2 mandatory minimum, `< 32,768 B` Intel UHD SLM, `< 49,152 B` NVIDIA GTX 1650 Ti SLM).
  - `tile_elems <= 8 * 256 = 2,048` fits strictly within `s_kv`.
- **Uniform barrier participation**: All `barrier()` calls occur in uniform control flow across all 64 lanes of the workgroup. Every early return precedes the first `barrier()` and checks only uniform push constants / `gl_WorkGroupID`.
- **Numerical safety & NaN immunity**:
  - `safe_exp_nonpos(diff)` clamps `diff < -88.722839` to `0.0` (avoiding subnormal/underflow hazards).
  - Explicit `has_valid` state avoids `(-Inf) - (-Inf) = NaN` initialization.
  - Non-finite scores or outputs set `atomicOr(status_flags[0], 1u)`; zero/non-finite softmax denominators set `atomicOr(status_flags[0], 2u)`.
  - Zero global score-matrix allocation (`0 B` scratch beyond the `4 B` aligned status buffer).

### 3.3 `attn_prefill_token_major.comp` & `attn_prefill_head_major.comp` (`attn_prefill_common.glsl`)

- **Tile & shared memory bounds**: `BQ = 4`, `BC = 8`, `MAX_HEAD_DIM = 256`, `WG = 64×1×1`.
  - `s_q[4 * 256]` (`4,096 B`) + `s_kv[8 * 256]` (`8,192 B`) + `s_part[32][2]` (`256 B`) + `s_weights[4][8]` (`128 B`) + `s_alpha[4]` + `s_inv_sum[4]` + `s_row_valid[4]` (`48 B`) = **`12,720 B`** (`12.42 KiB < 16 KiB` Vulkan 1.2 mandatory minimum).
- **Partial tile handling**: `bq = min(TILE_BQ, pc.q_seq - q0)` handles any non-multiple-of-4 prompt length; `tile_len = min(TILE_BC, max_attend - k0)` handles any non-multiple-of-8 key length.
- **Causal masking & NaN immunity**:
  - `max_attend = pc.start_pos + q0 + bq`: the workgroup never even iterates over KV tiles strictly beyond the last query row in the block.
  - Within boundary tiles, `k_pos <= abs_q` guards dot-product computation, and `row_valid = (k0 <= abs_q) ? min(tile_len, abs_q - k0 + 1u) : 0u` guards both softmax updates and PV accumulation. Masked future positions are never read into scores or value accumulations—verified directly by injecting `f32::NAN` and `1e20` into future K/V tokens (`vulkan_attention.rs`), leaving earlier query outputs bit-identical.
- **Uniform barrier participation**: Uniform validation and `wg_linear >= total_wgs` early exits precede the first `barrier()`. The KV tile loop `for (uint k0 = 0u; k0 < max_attend; k0 += TILE_BC)` uses strictly uniform bounds across the workgroup; all 5 in-loop `barrier()` calls and 1 post-loop `barrier()` execute uniformly across all 64 invocations.

---

## 4. Synchronization & Status-Buffer Hazard Audit

- **Intra-batch `status_buf` synchronization**: In multi-layer inference, up to 30 attention dispatches in the same command batch atomically update the same 4-byte `status_buf` (`atomicOr(status_flags[0], bits)`). `VkExecutionScopeManager::register_host_status_write` records `status_buf` in `active.pending_writes` AND callers pass `&status_buf` in `read_buffers`, ensuring `VkBarrierKind::ComputeToCompute` is emitted between consecutive attention dispatches touching the same status buffer (preventing SyncVal write-after-write hazards), and emits `VkBarrierKind::ComputeToHost` on batch flush before the host reads the status word after fence/timeline completion.
- **KV append -> cached attention dependency**: `cached_causal_gqa` records `attn_kv_append` with `[k_cache, v_cache]` in `write_buffers`, followed immediately by `attn_decode_gqa` or `attn_prefill_head_major` with `[k_cache, v_cache]` in `read_buffers`. `VkExecutionScopeManager` automatically emits a `VkBarrierKind::ComputeToCompute` pipeline barrier between append and read within the same command buffer.
- **Device-local KV growth migration**: `vkCmdCopyBuffer` commands synchronize before and after via explicit transfer/compute barriers and timeline completion before publishing the new layer buffers; old layer buffers are retained until completion via `VkBufferRetention`.

---

## 5. Physical GPU Validation Layer Results (`results/validation_messages.json`)

Executed full real-model inference (`SmolLM2-135M-Instruct-f16.rif` prefill + incremental decode + cache growth) plus all 39 physical GPU conformance tests across both host GPUs using Vulkan SDK `1.4.363.0` (`VK_LAYER_KHRONOS_validation`):

| Physical GPU | Validation Mode | Errors | Warnings | Post-Teardown Live Bytes | Verdict |
|---|---|---:|---:|---:|---|
| **NVIDIA GeForce GTX 1650 Ti** | Core + Synchronization Validation | **0** | **0** | `0 B` | **PASS** |
| **NVIDIA GeForce GTX 1650 Ti** | GPU-Assisted Validation (GPU-AV) + Sync | **0** | `3` (init settings only)* | `0 B` | **PASS** |
| **Intel(R) UHD Graphics** | Core + Synchronization Validation | **0** | **0** | `0 B` | **PASS** |
| **Intel(R) UHD Graphics** | GPU-Assisted Validation (GPU-AV) + Sync | **0** | `3` (init settings only)* | `0 B` | **PASS** |

\*All 3 GPU-AV warnings on each device are standard Vulkan SDK `WARNING-Setting-Limit-Adjusted` device-creation messages emitted by `VK_LAYER_KHRONOS_validation` itself (adjusting `maxUpdateAfterBindDescriptorsInAllPools`, enabling GPU-AV instrumentation features, and noting ray-tracing/mesh-shader GPU-AV checks are disabled because the device does not enable those features). **Zero runtime shader, out-of-bounds descriptor, or synchronization warnings or errors occurred during execution.**
