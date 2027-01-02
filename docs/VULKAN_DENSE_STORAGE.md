# Vulkan Dense Weight Storage & Portable Packed 16-Bit Decoding (`VkWeight`)

**Applies to:** `backend-vk/src/tensor.rs`, `backend-vk/src/backend.rs`, `backend-vk/shaders/dense_decode.glsl`, `backend-vk/shaders/dense_decode_verify.comp`

---

## 1. `VkWeight` Representation & Shared Immutable Ownership

`VkWeight` stores canonical dense RIF 1.1 weights (`F32`, `F16`, `BF16`) verbatim in device-local Vulkan storage buffers without persistent FP32 expansion:

```text
VkWeight (Clone via Arc<VkWeightInner>)
  |-- buffer: VkBuffer (device-local Vulkan storage buffer, VkBufferRole::ResidentWeight)
  |-- shape: Vec<usize>
  |-- encoding: WeightEncoding::Dense(DType::{F32 | F16 | BF16})
  |-- logical_byte_len: u64         (exact canonical RIF 1.1 payload size)
  |-- physical_storage_byte_len: u64 (4-byte aligned buffer length for portable u32 word access)
  |-- padding_bytes: u64            (0 for F32 and even 16-bit counts; 2 for odd 16-bit counts)
  `-- device_id: VkDeviceId
```

### Key Ownership Guarantees
- **Canonical Byte Preservation**:
  - `F32`: 4 bytes/element, `0` padding bytes.
  - `F16`: 2 bytes/element, `0` padding bytes on even element counts, `+2` trailing zero bytes on odd element counts.
  - `BF16`: 2 bytes/element, `0` padding bytes on even element counts, `+2` trailing zero bytes on odd element counts.
- **No Persistent FP32 Expansion**: A `49,152 x 1,024` `F16` vocabulary matrix occupies `96.0 MiB` logical and `96.0 MiB` physical device-local storage (never `192.0 MiB`), and a `151,936 x 1,536` `F16` Qwen2 output head occupies `445.1 MiB` logical and `445.1 MiB` physical storage.
- **Zero-Duplication Cloning (`ptr_eq`)**: Cloning a `VkWeight` (such as sharing tied `token_embedding.weight` and `output.weight`) increments `Arc<VkWeightInner>` only: **0** additional VRAM bytes allocated, **0** additional H2D transfer bytes, and `w_emb.ptr_eq(&w_out) == true`.
- **Upload Validation & Rollback**: `upload_dense_weight` and `upload_shared_weight` validate supported dense dtypes, checked shape overflow, exact payload byte length, `maxStorageBufferRange`, and `VkMemoryBudgetConfig` **before** publishing a `VkWeight`. Any allocation or staging failure rolls back budget reservations cleanly.

---

## 2. Canonical Upload Path

```text
Validated Host Weight Bytes (&[u8] / SharedWeightBytes)
        |
        v  (zero-copy slice chunking <= staging_chunk_bytes; tail 2-byte zero pad on odd 16-bit final chunk only)
Bounded Host-Visible Upload Staging Buffer (VkStagingPool)
        |
        v  (vkCmdCopyBuffer + UploadToCompute barrier)
Device-Local VkBuffer (VkBufferRole::ResidentWeight)
        |
        v  (only published after upload completion)
Immutable VkWeight Handle
```

Large weights exceeding `staging_chunk_bytes` (default `4 MiB`) stream across multiple bounded staging chunks without allocating a full duplicate host copy.

---

## 3. Portable Packed 16-Bit Storage & Decoding (`dense_decode.glsl`)

To operate strictly on the portable Vulkan 1.2 baseline without requiring `VK_KHR_16bit_storage` (`storageBuffer16BitAccess`) or `shaderFloat16`, all baseline dense shaders bind `F16` and `BF16` weights as `readonly buffer { uint words[]; }` (32-bit storage words):

```text
uint32 word = words[elem_idx >> 1u]
  |-- bits [15:0]  -> element at even halfword index (elem_idx & 1u) == 0u
  `-- bits [31:16] -> element at odd  halfword index (elem_idx & 1u) == 1u
```

### Shared Decoding Primitives
1. **Binary16 (`F16`) -> `FP32`**:
   - Pair decode: `unpackHalf2x16(packed_word)` (`vec2`, standard GLSL 4.50 built-in, Vulkan 1.0+ baseline).
   - Single halfword decode: `decode_f16_elem(word, is_upper)` extracts `(word >> (is_upper * 16)) & 0xFFFF` and decodes via `unpackHalf2x16(half_bits).x`.
2. **BFloat16 (`BF16`) -> `FP32`**:
   - Pair decode: `vec2(uintBitsToFloat(word << 16u), uintBitsToFloat(word & 0xFFFF0000u))`.
   - Single halfword decode: `uintBitsToFloat(((word >> (is_upper * 16u)) & 0xFFFFu) << 16u)`.

### Exhaustive Hardware Qualification Results (All 65,536 Bit Patterns)
Verified via the dedicated `dense_decode_verify.comp` shader at both even (`start_elem = 0`) and odd (`start_elem = 1`) halfword offsets against `engine_tensor::{f16_bits_to_f32, bf16_bits_to_f32}`:

| Physical GPU | F16 Patterns (65,536) | BF16 Patterns (65,536) | Odd-Start Verified | BF16 Subnormal FTZ |
|---|---|---|---|---|
| **NVIDIA GeForce GTX 1650 Ti** (`1.2.133`) | `63,488` bit-exact non-NaN + `2,048` NaN preserved (`0` mismatches) | `65,282` bit-exact non-NaN + `254` NaN preserved (`0` mismatches) | YES | `0 / 254` (exact via `uintBitsToFloat`) |
| **Intel(R) UHD Graphics** (`1.3.215`) | `63,488` bit-exact non-NaN + `2,048` NaN preserved (`0` mismatches) | `65,282` bit-exact non-NaN + `254` NaN preserved (`0` mismatches) | YES | `0 / 254` (exact via `uintBitsToFloat`) |

*Note:* Although `uintBitsToFloat` preserves all 254 BF16 subnormal bit patterns on store in `dense_decode_verify`, downstream FP32 arithmetic shaders on GPUs with `shaderDenormPreserveFloat32 == false` (such as GTX 1650 Ti driver `451.67`) may still flush FP32 subnormals to zero during floating-point multiply-add instructions per the Vulkan 1.2 specification.

### Odd Row Boundaries & Physical Padding Safety
- Shaders NEVER assume matrix rows start on a 32-bit word boundary.
- In `matvec` (`dense_matvec_common.glsl`), even row starts (`(row * k) & 1 == 0`) use the fast 2-element-per-word paired path, while odd row starts (`k` odd and `row` odd) use halfword-indexed `load_dense_weight_elem`.
- In `matmul`, `embedding`, and `rms_norm`, arbitrary `(row, col)` halfword indices map cleanly to `word_idx = elem_idx >> 1`, and physical 4-byte padding guarantees `words[word_idx]` is strictly within the bound `VkDescriptorBufferInfo::range` even for the final element of an odd-length weight tensor.
