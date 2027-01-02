# Vulkan Tensor Layout & Device-Resident Views (`VkTensor`)

**Applies to:** `backend-vk/src/tensor.rs`, `backend-vk/src/backend.rs`

---

## 1. `VkTensor` Representation & Ownership

`VkTensor` replaces the Runtime 6A placeholder with a real, immutable, device-resident FP32 activation tensor abstraction:

```text
VkTensor (Clone via Arc<VkTensorInner>)
  |-- buffer: VkBuffer (device-local Vulkan storage buffer, Arc<VkBufferInner>)
  |-- shape: Vec<usize> (validated checked element count)
  |-- dtype: DType::F32 (validated against logical_byte_len == numel * 4)
  |-- byte_offset: u64 (4-byte aligned logical start offset inside buffer)
  |-- logical_byte_len: u64 (checked byte length)
  |-- device_id: VkDeviceId (explicit logical-device ownership tag)
  |-- layout: VkTensorLayout::ContiguousRowMajor
  |-- sync_state: Arc<VkTensorSyncState> (Ready | Recorded(batch_id) | Submitted(VkSubmission) | Invalidated)
  `-- activation_pool: Option<Weak<VkActivationPool>> (bounded post-completion recycling)
```

### Invariants Enforced by `VkTensor`
1. **No Mandatory Host Mirror**: Activation values live exclusively in device-local GPU memory (`VkMemoryLocation::DeviceLocal`) until an explicit `Backend::tensor_to_f32_vec` readback is requested.
2. **Checked Geometry**: Every construction validates `dtype == DType::F32`, checked `numel`, `logical_byte_len == numel * 4`, 4-byte `byte_offset` alignment, and `[byte_offset, byte_offset + logical_byte_len) <= buffer.len_bytes()`.
3. **No Raw Vulkan Handles Exposed**: External callers (`engine-models`, `engine-cli`, `conformance`) interact strictly through safe metadata queries (`shape`, `dtype`, `numel`, `byte_offset`, `logical_byte_len`, `physical_allocation_bytes`, `device_id`, `layout`, `readiness`, `shares_buffer`) and hardware-neutral `Backend` calls.
4. **Cross-Device Rejection**: Every operator validates `tensor.device_id() == self.device_id()`, rejecting tensors from any other logical Vulkan device with `VkBackendError::CrossDeviceResource` before recording commands.
5. **Invalidation Protection**: Tensors produced by a cancelled or failed unsubmitted execution scope transition atomically to `VkTensorReadiness::Invalidated`; any subsequent operator consumption or readback fails immediately with `VkBackendError::InvalidTensorState`.

---

## 2. Metadata-Only Reshape (`Backend::reshape`)

`VkBackend::reshape` validates that:
- The tensor belongs to the backend's device and is not `Invalidated`.
- Its layout is `VkTensorLayout::ContiguousRowMajor` (non-contiguous layouts fail cleanly with `BackendError::InvalidArgument`).
- The requested shape has checked element count equal to `self.numel()`.

When valid, `reshape` returns a new `VkTensor` handle sharing the **exact same** `VkBuffer`, `byte_offset`, `logical_byte_len`, `device_id`, and `sync_state` (`shares_buffer == true`):
- **0** GPU allocations
- **0** host<->device or device<->device bytes transferred
- **0** compute shader dispatches or submissions

---

## 3. Last-Row Slicing (`Backend::slice_last_row`) & Aligned Descriptor Views

Vulkan requires every `VkDescriptorBufferInfo::offset` bound to a storage buffer to be a multiple of `VkPhysicalDeviceLimits::minStorageBufferOffsetAlignment`:
- NVIDIA GeForce GTX 1650 Ti: `16` bytes (`4` FP32 elements)
- Intel UHD Graphics: `64` bytes (`16` FP32 elements)

When slicing the last row of a `[rows, cols]` tensor with an odd width (for example `[5, 127]`), the last row starts at logical byte offset `4 * 127 * 4 = 2032` bytes, which is NOT divisible by `64` on Intel UHD Graphics.

### Aligned Binding + Residual Shader Element Offset Strategy
`compute_aligned_f32_view_binding` preserves **zero-copy GPU views** safely without ever creating an invalid Vulkan descriptor offset:
1. Rounds `logical_byte_offset` **downward** to `aligned_offset = (logical_byte_offset / min_align) * min_align`.
2. Computes `delta_bytes = logical_byte_offset - aligned_offset` (guaranteed divisible by `4` since both offsets are 4-byte aligned) and `elem_offset = (delta_bytes / 4) as u32`.
3. Computes `bound_range = delta_bytes + logical_byte_len`, verifying `aligned_offset + bound_range <= buffer.len_bytes()` and `bound_range <= maxStorageBufferRange`.
4. Passes `elem_offset` via shader push constants (`pc.x_offset`, `pc.a_offset`, `pc.b_offset`), and every dense shader (`matvec`, `matmul`, `rms_norm`, `rope_split_half`, `swiglu`, `add`) reads from `data[offset + idx]` strictly within `[elem_offset, elem_offset + numel)`.

If a sliced view's aligned binding range would ever exceed `maxStorageBufferRange`, `slice_last_row` falls back automatically to a device-local `vkCmdCopyBuffer` inside the active execution scope (with explicit `ComputeToReadback` -> `CopyToCompute` barriers) — **never** performing a hidden CPU readback.

---

## 4. Zero-Initialized Tensors (`Backend::zeros`)

`VkBackend::zeros(shape)` validates checked FP32 byte geometry, allocates a device-local `VkTensor` (or empty zero-length sentinel when `numel == 0`), and records `vkCmdFillBuffer(buffer, 0, byte_len, 0u32)` inside the active execution scope. The filled buffer is registered as a pending transfer write so any subsequent compute consumer automatically receives a `CopyToCompute` (`TRANSFER_WRITE -> SHADER_READ`) barrier before reading. Newly allocated GPU memory is never assumed to be zeroed.
