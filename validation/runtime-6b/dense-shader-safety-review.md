# Runtime Milestone 6B — Dense Shader & Vulkan Safety Review

**Scope:** All 22 new Runtime 6B GLSL compute shaders (`backend-vk/shaders/*.comp`, `*.glsl`) + Rust FFI boundary (`backend-vk/src/*`)  
**Static & Runtime Validators:** `spirv-val --target-env vulkan1.2` · `VK_LAYER_KHRONOS_validation` (`1.4.363`) · Khronos Synchronization Validation · Khronos GPU-Assisted Validation (GPU-AV)

---

## 1. Per-Shader Safety Audit Matrix

Every shader was audited for input/output bounds, shared-memory bounds, partial workgroups/tiles, packed halfword addressing, push constant layout, descriptor bindings, 32-bit index overflow, and uniform workgroup barrier participation:

| Shader Family | WG Size | Shared Mem | Uniform Barriers | Bounds & Partial-Tile Safety | 32-bit Index Overflow Guard |
|---|---|---|---|---|---|
| `dense_decode_verify` | `256×1×1` | `0 B` | None | `if (idx >= pc.count) return;`; `start_elem + idx` validated on host `<= weight.numel()` | Host checked `start_elem + count <= u32::MAX` |
| `dense_embedding_{f32,f16,bf16}` | `256×1×1` | `0 B` | None | `if (idx >= seq * hidden) return;`; token IDs host-validated `< vocab_size` AND shader defensive clamp `if (tok >= pc.vocab_size) return;` | Host checked `vocab * hidden <= u32::MAX` and `seq * hidden <= u32::MAX` |
| `dense_matvec_{f32,f16,bf16}` | `64×4×1` | `1,024 B` (`float[4][64]`) | 6 unconditional tree-reduction `barrier()` calls (ZERO early `return` before `barrier()`!) | Inactive rows (`row >= pc.n`) skip loads and write `0.0` into `s_acc[lid_y][tid]`, participating uniformly in all barriers; only `tid == 0 && row < pc.n` writes output; odd row starts handled safely via halfword path | Host checked `n * k <= u32::MAX` and `x_offset + k <= u32::MAX` |
| `opt_matvec_subgroup_{f32,f16,bf16}` | `64×4×1` | `128 B` (`float[4][8]`) | 1 unconditional `barrier()` after `subgroupAdd` | `s_partial[lid_y][sg_id]` guarded by `sg_id < 8` (max `64 / 8 = 8` subgroups even on Intel SIMD8!); every invocation enters `subgroupAdd` and `barrier()` uniformly | Same host `u32` checked bounds |
| `dense_matmul_16x64_{f32,f16,bf16}` | `16×16×1` | `4,624 B` (`s_a[16][17] + s_b[64][17]`) | 2 unconditional `barrier()` calls per `bk` tile | Zero early returns inside the `bk` loop; all tile loads guard `gm < M && gk < K` / `gn < N && gk < K` (zero-filling padded lanes); all stores guard `gm < M && gn < N` | Host checked `m * k`, `n * k`, `m * n`, `x_offset + m * k <= u32::MAX` |
| `dense_matmul_64x64_{f32,f16,bf16}` | `16×16×1` | `8,704 B` (`s_a[64][17] + s_b[64][17]`) | 2 unconditional `barrier()` calls per `bk` tile | Identical uniform barrier & bounds guards; `8.5 KiB` fits inside both Intel `32 KiB` and NVIDIA `48 KiB` `maxComputeSharedMemorySize` | Same host `u32` checked bounds |
| `dense_rmsnorm_{f32,f16,bf16}` | `256×1×1` | `1,028 B` (`s_sum[256] + s_inv_rms`) | 8 reduction + 1 broadcast `barrier()` (all unconditional) | Outer check `if (row >= pc.num_rows) return;` is workgroup-uniform (entire WG exits together); inner strided loops `i < last_dim` handle arbitrary odd/small/large `last_dim >= 1` | Host checked `num_rows * last_dim`, `x_offset + total <= u32::MAX` |
| `dense_rope_split_half` | `256×1×1` | `0 B` | None | `if (idx >= total_pairs) return;`; `i < head_dim / 2`, `base + i + half_dim < total_elems`; `inv_freq` exact length `head_dim / 2` | Host checked `start_pos + seq_len <= u32::MAX`, `seq * heads * head_dim <= u32::MAX` |
| `dense_swiglu` | `256×1×1` | `0 B` | None | `if (idx >= pc.count) return;`; `g <= -88.73 -> 0.0` and `g >= 88.73 -> g * u` avoids `exp(-g)` overflow/NaN | Host checked `g_offset + count`, `u_offset + count <= u32::MAX` |
| `dense_add` | `256×1×1` | `0 B` | None | `if (idx >= pc.count) return;`; GLSL `precise` (`NoContraction`) | Host checked `a_offset + count`, `b_offset + count <= u32::MAX` |

### Push Constant & Descriptor Alignment Verification
- Maximum push constant payload across all 25 shaders: **`24` bytes** (far below Vulkan 1.2 mandatory minimum `maxPushConstantsSize = 128` bytes), strictly 4-byte aligned, validated on host via `validate_push_constants`.
- All 16-bit weight buffers (`F16`, `BF16`) are physically padded to 4-byte word multiples (`0` or `2` tail zero bytes), so `words[elem_idx >> 1]` never reads past `VkDescriptorBufferInfo::range`.
- All FP32 tensor view offsets (`slice_last_row`) align descriptor offsets downward to `minStorageBufferOffsetAlignment` (`16 B` NVIDIA / `64 B` Intel) and pass residual `elem_offset` in push constants; host validates `bound_range <= maxStorageBufferRange`.

---

## 2. Vulkan Rust FFI Boundary Review

- **13 crates remain `#![forbid(unsafe_code)]`**: `engine-tensor`, `engine-format`, `engine-backend`, `engine-backend-cpu`, `engine-models`, `engine-kvcache`, `engine-tokenizer`, `engine-sampler`, `engine-cli`, `engine-conformance`, `engine-scheduler`, `engine-server` (zero raw Vulkan types anywhere outside `backend-vk`).
- **Zero new `unsafe` in all 4 new Runtime 6B modules**: `tensor.rs`, `scope.rs`, `benchmark.rs`, and `backend.rs` contain **`0` `unsafe` blocks**.
- **Exact FFI deltas in `engine-backend-vk`** (`#![deny(unsafe_code)]`, `unsafe_op_in_unsafe_fn = "deny"`, `clippy::undocumented_unsafe_blocks = "deny"`):
  1. `command.rs`: Added `VkCommandBatch::fill_buffer` wrapping `vkCmdFillBuffer` (validates device match, 4-byte alignment of `offset`/`len`, bounds, and `TRANSFER_DST` usage before calling FFI).
  2. `descriptor.rs` + `pipeline.rs`: Moved `vkCreateDescriptorSetLayout` / `vkDestroyDescriptorSetLayout` ownership into `VkDescriptorManager` (destroyed strictly AFTER all `VkDescriptorPool`s), fixing a real Vulkan spec hazard (`VUID-VkWriteDescriptorSet-dstSet-00320`) caught by Khronos Validation during aggressive `pipeline_registry().clear_cache()` testing while actually **reducing** `unsafe` blocks in `pipeline.rs`.

---

## 3. Validation Layer Coverage (`results/validation_messages.json`)

| Validator | NVIDIA GTX 1650 Ti | Intel UHD Graphics | Notes |
|---|---|---|---|
| **Offline SPIR-V Validation (`spirv-val --target-env vulkan1.2`)** | PASS (25/25 modules) | PASS (25/25 modules) | Zero errors across all foundation, dense baseline, and optional subgroup SPIR-V modules |
| **Khronos Core Validation (`VK_LAYER_KHRONOS_validation 1.4.363`)** | **0 errors / 0 warnings** | **0 errors / 0 warnings** | Tested across all 26 physical conformance tests + dense self-test (portable & subgroup) |
| **Khronos Synchronization Validation** | **0 errors / 0 warnings** | **0 errors / 0 warnings** | Verified across chained pipelines, grouped sibling projections, split batches, early drops, and `zeros` fill-to-compute barriers |
| **Khronos GPU-Assisted Validation (GPU-AV)** | **PASS (`0` errors)** | **PASS (`0` errors)** | Runtime shader OOB / buffer instrumentation verified clean on both GPUs (`3` SDK informational warnings solely noting Core Check + GPU-AV enabled simultaneously) |
