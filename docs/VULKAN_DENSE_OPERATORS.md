# Vulkan Dense Tensor Operators (Runtime Milestone 6B)

**Applies to:** `backend-vk/src/backend.rs`, `backend-vk/shaders/dense_*.comp`, `backend-vk/shaders/opt_matvec_subgroup_*.comp`  
**Numerical Policy:** Dense `F32`/`F16`/`BF16` weights · `FP32` activations · `FP32` arithmetic · `FP32` accumulation · `FP32` outputs

---

## 1. Implemented Dense Operators & Semantic Parity

Every operator implemented on `VkBackend` reproduces the exact shape validation, axis conventions, bias semantics, error behavior, and numerical contracts of `CpuReferenceBackend` (`engine-backend-cpu`). No GPU-specific model behavior or hidden CPU fallback is permitted.

| `Backend` Method | Weight DTypes | Activation DType | Shader(s) | Dispatch Geometry |
|---|---|---|---|---|
| `upload_dense_weight` / `upload_shared_weight` | `F32`, `F16`, `BF16` | N/A | Transfer engine (`vkCmdCopyBuffer`) | Bounded staging chunks (`staging_chunk_bytes`), 4-byte padded physical storage for 16-bit odd counts |
| `embedding_lookup` | `F32`, `F16`, `BF16` | `FP32` output | `dense_embedding_{f32,f16,bf16}` | `256x1x1`, 2D grid over `seq_len * hidden_size`; token IDs bounds-checked on host before recording |
| `matvec` | `F32`, `F16`, `BF16` | `FP32` in/out | `dense_matvec_{f32,f16,bf16}` (optional `opt_matvec_subgroup_*`) | `64x4x1` (4 output rows/WG), 2D grid over `ceil(N / 4)`, shared-memory reduction over `K` |
| `matmul` | `F32`, `F16`, `BF16` | `FP32` in/out | `m==1`: `matvec`; `2<=m<=24`: `dense_matmul_16x64_*`; `m>24`: `dense_matmul_64x64_*` | `16x16x1` (256 threads/WG), tiled `BM x BN x BK` (`BK=16`) shared-memory GEMM |
| `linear` / `linear_exact` | `F32`, `F16`, `BF16` (+ optional `F32`/`F16`/`BF16` bias) | `FP32` in/out | Fused output-stage bias in `matvec` / `matmul` | Matches `Y = X * W^T + bias` once per output row across all 9 mixed weight/bias dtype pairs |
| `linear_grouped` | Mixed `F32`/`F16`/`BF16` + optional mixed biases | `FP32` in/out | Sibling dispatches in active scope | Upfront atomic validation; shared input read with 1 single dependency barrier (zero redundant sibling barriers) |
| `linear_batch` | Heterogeneous `(m_i, n_i, k_i, dtype_i, bias_i)` | `FP32` in/out | Sequential recording in active bounded batch | Upfront atomic validation; preserves result order and memory budgets |
| `rms_norm` | `F32`, `F16`, `BF16` | `FP32` in/out (`1D`/`2D`/`3D`) | `dense_rmsnorm_{f32,f16,bf16}` | `256x1x1` (1 WG per outer row), 2D grid over `num_rows`, FP32 shared-memory sum-of-squares |
| `rope_split_half` | N/A (`inv_freq` FP32 cache) | `FP32` `[seq, heads, head_dim]` | `dense_rope_split_half` | `256x1x1`, 2D grid over `seq * heads * (head_dim / 2)`, portable Cody-Waite quadrant-reduced FP32 polynomial sin/cos |
| `swiglu` | N/A | `FP32` in/out | `dense_swiglu` | `256x1x1`, 2D grid, overflow-safe `silu(g) * u` (`g <= -88.73 -> 0`, `g >= 88.73 -> g * u`) |
| `add` | N/A | `FP32` in/out | `dense_add` | `256x1x1`, 2D grid, GLSL `precise` (`NoContraction`), view-offset-aware, out-of-place |
| `reshape` | N/A | `FP32` | Metadata-only (no shader) | Zero GPU allocations, zero transfers, zero shader dispatches |
| `slice_last_row` | N/A | `FP32` `[rows, cols]` | Aligned zero-copy view (device `vkCmdCopyBuffer` fallback) | Zero CPU readback; aligns descriptor offset down to `minStorageBufferOffsetAlignment` with residual `elem_offset` in push constants |
| `zeros` | N/A | `FP32` | `vkCmdFillBuffer(0u32)` | Recorded in active scope with `FillToComputeAndTransfer` / `CopyToCompute` dependency |
| `tensor_to_f32_vec` | N/A | `FP32` -> `Vec<f32>` | Explicit flush + wait + bounded D2H staging | The sole explicit synchronization & host readback boundary |

---

## 2. Kernel Architectures

### 2.1 Dense Matvec (`dense_matvec_common.glsl`)
- **Workgroup geometry**: `local_size_x = 64, local_size_y = 4, local_size_z = 1` (`256` invocations/WG). Each `gl_LocalInvocationID.y` row (`0..4`) computes one output row `row = wg_id * 4 + lid_y`.
- **Reduction & memory access**:
  - For `F32`: 64 threads stride across `k` (`col = tid; col < k; col += 64`), accumulating `w[row * k + col] * x[x_offset + col]` in FP32 registers.
  - For `F16` / `BF16`: checks whether `row_start = row * k` is even (`(row_start & 1u) == 0u`). On even row starts, threads load packed `uint32` words (2 weights/word) via `unpackHalf2x16` / BF16 bit-shift and perform 2 FMAs per word (`col_pair = tid * 2`, stride `128`), handling an odd tail element cleanly. On odd row starts (odd `k` and odd `row`), falls back cleanly to halfword-indexed `load_dense_weight_elem` without ever assuming 32-bit row alignment or out-of-bounds reading.
  - Tree reduction over `shared float s_acc[4][64]` (`32 -> 16 -> 8 -> 4 -> 2 -> 1` with unconditional uniform `barrier()`), then lane `0` adds optional decoded `F32`/`F16`/`BF16` bias once and writes `out_data[row]`.
- **Optional Subgroup Matvec (`opt_matvec_subgroup_common.glsl`)**:
  - Explicitly gated on `VkBackendConfig::enable_subgroup_ops_if_supported == true` AND runtime-verified `subgroup_compute_supported && subgroup_arithmetic && subgroup_size == 32`.
  - Uses `subgroupAdd(acc)` across whatever SIMD width the driver compiles (`SIMD8`, `SIMD16`, or `SIMD32`), writing up to 8 partial subgroup sums per row into `shared float s_partial[4][8]` with a single `barrier()`, eliminating 5 of 6 reduction barriers while remaining 100% safe across both NVIDIA warp32 and Intel dynamic SIMD8/16/32 execution.

### 2.2 Dense Tiled Matmul (`dense_matmul_common.glsl`)
- **Shape dispatcher**:
  - `m == 1` -> `matvec`
  - `2 <= m <= 24` -> `dense_matmul_16x64_{f32,f16,bf16}` (`BM = 16, BN = 64, BK = 16`, `1x4` register tile per thread in `16x16` WG) — minimizes wasted row lanes on short prompts.
  - `m > 24` -> `dense_matmul_64x64_{f32,f16,bf16}` (`BM = 64, BN = 64, BK = 16`, `4x4` register tile per thread in `16x16` WG) — maximizes register reuse (`16` FP32 accumulators/thread) and shared memory reuse (`s_a[64][17]`, `s_b[64][17]` with `+1` bank-conflict padding = `8.5 KiB` shared memory, fitting comfortably inside Intel UHD's `32 KiB` and NVIDIA GTX 1650 Ti's `48 KiB` limits).
- **No weight expansion**: `s_b` decodes only the active `BN x BK` (`<= 64 x 16 = 1024` elements) tile into workgroup shared memory on the fly; weights remain in canonical dense `F32`/`F16`/`BF16` device-local storage.
- **Boundary safety**: All loads into `s_a` and `s_b` guard `gm < M`, `gn < N`, `gk < K` and zero-fill out-of-bounds tile lanes; stores guard `gm < M && gn < N`.

### 2.3 RMSNorm (`dense_rmsnorm_common.glsl`)
- `local_size_x = 256`: One workgroup per outer row (`num_rows = total_elems / last_dim`), supporting 1D `[D]`, 2D `[seq, hidden]`, 3D per-head QK-norm `[seq, heads, head_dim]`, and full-projection QK-norm `[seq, q_width]`, for arbitrary `last_dim >= 1`.
- Pass 1 accumulates `x[i] * x[i]` in FP32 with strided loop `i = tid; i < last_dim; i += 256`, reduces across `shared float s_sum[256]`, and broadcasts `inv_rms = inversesqrt(s_sum[0] / float(last_dim) + eps)` via `shared float s_inv_rms`.
- Pass 2 computes `(x[i] * inv_rms) * decode_weight(i)` in FP32 and writes `out_data[row * last_dim + i]`.

### 2.4 Split-Half RoPE (`dense_rope_split_half.comp`)
- Caches a bounded device-local `inv_freq[head_dim / 2]` FP32 buffer per `(theta, head_dim)` (capped at `64` entries / `1 MiB`), computed identically to CPU (`1.0 / theta^(2i / head_dim)`).
- Evaluates `cos` and `sin` natively on the GPU using a **portable quadrant-reduced FP32 polynomial**:
  - Exact 5-bit Cody-Waite reduction of `angle = float(pos) * inv_freq[i]` modulo `pi/2` (`HALF_PI_C0..C4`) into `r in [-pi/4, +pi/4]` using GLSL `precise` (`NoContraction`), maintaining exact products up to `pos > 800,000`.
  - Degree-9 `sin(r)` and degree-10 `cos(r)` FP32 polynomials (truncation error `< 2e-9`), reconstructed by quadrant `q = uint(jf) & 3u`.
  - **Why not GLSL hardware `sin()`/`cos()`?** Empirical qualification revealed that Intel UHD Graphics Gen9.5 hardware `MATH.SIN`/`MATH.COS` exhibits `~2.09e-5` error even at `pos = 0` (`angle = 0.0`), and NVIDIA hardware range reduction drifts to `1.39e-4` at `pos = 1024`. The portable quadrant-reduced polynomial achieves `<= 1.34e-7` (`~1 ULP` of FP32) from `pos = 0` through `pos = 131,072` on **both** NVIDIA and Intel GPUs!

### 2.5 Exact Linear (`Backend::linear_exact`)
- In the Runtime 6B baseline, all dense linear operations execute in FP32 arithmetic and FP32 accumulation (`F32`/`F16`/`BF16` weights decoded to FP32). `linear_exact` dispatches the exact same qualified FP32 baseline path and guarantees that future approximate GPU kernels (e.g., FP16 accumulation or INT8 dot-product shaders) cannot silently replace exact projections such as MoE routers.

---

## 3. Explicitly Unimplemented Operators (Fail-Closed Until Runtime 6C+)

The following operators remain intentionally unimplemented in Runtime 6B and fail closed with structured `BackendError` diagnostics:
- `causal_gqa`, `cached_causal_gqa`, `create_kv_cache`, `reserve_kv_cache`, `commit_kv_cache` (Runtime 6C)
- `upload_quantized_weight` / block-quantized `Q4_0`..`Q6_K` shaders (Runtime 6D+)
- Native GPU `gather_rows` / `scatter_add_weighted_rows` & MoE GPU routing/experts (Runtime 6E+)
- Full end-to-end model generation (`engine generate --backend vulkan`, gated by `DecoderPreflight` via `ExecutionCapabilities::supports_full_model_execution() == false`).
