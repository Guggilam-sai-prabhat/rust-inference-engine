# Temporary Activation Quantization (`Q8_0` & `Q8_K`)

**Implementation:** `cpu-kernels/src/act_quant.rs` (safe reference & data types) · `cpu-kernels/src/x86_avx2_intdot.rs` (bit-exact AVX2 packers & integer SIMD dot kernels) · `backend-cpu/src/dispatch.rs` (execution-scoped reuse & budget accounting).  
**Scope:** Runtime-only scratch representation used exclusively by opt-in `CpuExecutionMode::FastIntDotSimd` (`--cpu-mode int-dot`). Never persisted to RIF 1.1 files, never replaces FP32 hidden states or FP32 KV cache, and never modifies or duplicates model weights.

---

## 1. Block Formats & Memory Footprint

Two temporary packed activation representations match the two canonical RIF 1.1 weight-block geometries:

### 1.1 `Q8_0ActBlock` (Legacy 32-Element Weight Encodings)
Used with `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, and `Q8_0`.

| Field | Type | Bytes | Semantics |
|---|---|---:|---|
| `d` | `f32` | 4 | Block scale: `amax / 127.0` (`0.0` for zero/tiny blocks) |
| `sum_q` | `i32` | 4 | Exact integer sum $\sum_{j=0}^{31} q_j$ (for symmetric zero-point correction on `Q4_0` `-8*sum_q`, `Q5_0` `-16*sum_q`) |
| `sum_x` | `f32` | 4 | Exact FP32 sum $\sum_{j=0}^{31} x_j$ (for affine minimum offset `m_w * sum_x` on `Q4_1`, `Q5_1`) |
| `qs` | `[i8; 32]` | 32 | Quantized activations **strictly clamped to `[-127, +127]`** (never `-128`) |
| **Total** | | **44 B / 32 elems** | `1.375 B/elem` (~`34%` of FP32 input size) |

### 1.2 `Q8_KActBlock` (K-Quant 256-Element Weight Encodings)
Used with `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, and `Q6_K`.

| Field | Type | Bytes | Semantics |
|---|---|---:|---|
| `d` | `f32` | 4 | Super-block scale: `amax / 127.0` (`0.0` for zero/tiny blocks) |
| `bsums` | `[i16; 16]` | 32 | Exact 16-element sub-block sums $\text{bsums}[g] = \sum_{j=0}^{15} q_{16g+j} \in [-2032, +2032]$ |
| `qs` | `[i8; 256]` | 256 | Quantized activations **strictly clamped to `[-127, +127]`** (never `-128`) |
| **Total** | | **292 B / 256 elems** | `1.141 B/elem` (~`28.5%` of FP32 input size) |

---

## 2. Quantization Rules, Rounding & Edge Cases

Both the `#![forbid(unsafe_code)]` scalar reference (`pack_q8_0_block_scalar`, `pack_q8_k_block_scalar`) and AVX2 packers (`pack_q8_0_avx2`, `pack_q8_k_avx2`) produce **bit-for-bit identical** blocks:

1. **Non-finite rejection (never clamped):** Every lane is checked for `NaN` and `±Inf`. Any non-finite activation returns `ActivationQuantError::NonFiniteActivation { row, block, element }` without modifying or clamping the value.
2. **Zero & tiny-subnormal handling:** When `amax == 0.0` or `amax < ACT_QUANT_TINY_AMAX_THRESHOLD` (`1e-30_f32`, where `127.0 / amax` could overflow `f32`), the packer emits a clean zero block (`d = 0.0`, `qs = [0; B]`, `sum_q = 0`/`bsums = [0; 16]`, preserving exact finite `sum_x` for `Q8_0`).
3. **Finite `sum_x` verification (`Q8_0`):** For extreme finite inputs (e.g., 32 lanes of `0.5 * f32::MAX`) whose sum overflows `f32::MAX`, `Q8_0` packing returns `ActivationQuantError::ScaleOverflow` instead of storing `±Inf` in `sum_x`.
4. **Scale & explicit rounding:** Computes `d = (f64::from(amax) / 127.0) as f32` and `inv_d = (127.0 / f64::from(amax)) as f32` in `f64` to avoid intermediate overflow, then rounds with IEEE-754 **round-to-nearest-even** (`round_ties_even` in scalar, matching x86 `_mm256_cvtps_epi32` under default MXCSR) and clamps strictly to `[-127, +127]`.
5. **Checked geometry & budget:** `validate_pack_geometry` checks `k % block_elems == 0`, `x.len() == rows * k`, overflow-safe byte size, and `requested_bytes <= max_bytes` (`<= MAX_TEMP_ACT_QUANT_BYTES = 16 MiB`) using `try_reserve_exact` before allocating.

---

## 3. Zero-Saturation & Zero-Overflow Mathematical Proof (`VPMADDUBSW`)

AVX2's `VPMADDUBSW` (`_mm256_maddubs_epi16(u, s)`) multiplies unsigned bytes `u[k] ∈ [0, 255]` by signed bytes `s[k] ∈ [-128, +127]` and sums adjacent pairs into signed `i16` **with saturation** at `[-32768, +32767]`.

Because `PackedQ8_0Activations` and `PackedQ8KActivations` enforce the type-level construction invariant **`qs[j] ∈ [-127, +127]` (never `-128`)** — verified both in packers and in `from_validated_blocks`:

| Encoding | Weight Byte `u` Range | Activation `s` Range | Max `|u[2k]·s[2k] + u[2k+1]·s[2k+1]|` | `i16` Limit (`32,767`) | Max `i32` Block Accumulator |
|---|---|---|---|---|---|
| **Q8_0** | `abs_epi8(w) ∈ [0, 128]` | `sign_epi8(qs, w) ∈ [-127, +127]` (exact: `-(-128)` impossible!) | `2 × 128 × 127 = 32,512` | Safe (`< 32,767`) | `32 × 128 × 127 = 520,192` |
| **Q6_K** | `u6 ∈ [0, 63]` | `qs ∈ [-127, +127]` | `2 × 63 × 127 = 16,002` | Safe (`< 32,767`) | `256 × 63 × 127 × 128 ≈ 2.62×10⁸` (`<< 2.15×10⁹`) |
| **Q5_0 / Q5_1 / Q5_K** | `u5 ∈ [0, 31]` | `qs ∈ [-127, +127]` | `2 × 31 × 127 = 7,874` | Safe (`< 32,767`) | `<= 6.45×10⁷` (`<< 2.15×10⁹`) |
| **Q4_0 / Q4_1 / Q4_K** | `u4 ∈ [0, 15]` | `qs ∈ [-127, +127]` | `2 × 15 × 127 = 3,810` | Safe (`< 32,767`) | `<= 3.12×10⁷` (`<< 2.15×10⁹`) |
| **Q3_K** | `u3 ∈ [0, 7]` | `qs ∈ [-127, +127]` | `2 × 7 × 127 = 1,778` | Safe (`< 32,767`) | `<= 7.28×10⁶` (`<< 2.15×10⁹`) |
| **Q2_K** | `u2 ∈ [0, 3]` | `qs ∈ [-127, +127]` | `2 × 3 × 127 = 762` | Safe (`< 32,767`) | `<= 1.46×10⁶` (`<< 2.15×10⁹`) |

Verified empirically in `conformance/tests/runtime_integer_dot.rs`: **0 integer accumulator error** across all 10 encodings on adversarial `0x80` (`-128`), `0x7F`, `0xFF`, and alternating `±127` boundary vectors.

---

## 4. Encoding-Specific Offset & Minimum Correction Formulas

| Encoding | Dequantization Model | Integer Dot Formula per Block |
|---|---|---|
| `Q8_0` | `w = d_w · q_w` (`i8`) | `(d_w · d_x) · Σ q_w · q_x` |
| `Q4_0` | `w = d_w · (u4 - 8)` | `(d_w · d_x) · (Σ u4 · q_x - 8 · sum_q)` |
| `Q4_1` | `w = d_w · u4 + m_w` | `(d_w · d_x) · Σ u4 · q_x + m_w · sum_x` |
| `Q5_0` | `w = d_w · (u5 - 16)` | `(d_w · d_x) · (Σ u5 · q_x - 16 · sum_q)` |
| `Q5_1` | `w = d_w · u5 + m_w` | `(d_w · d_x) · Σ u5 · q_x + m_w · sum_x` |
| `Q4_K` / `Q5_K` | `w = (d_w · s_g) · u - (dmin_w · m_g)` | `(d_w · d_x) · Σ_g s_g (Σ u · q_x) - (dmin_w · d_x) · Σ_g m_g · (bsums[2g]+bsums[2g+1])` |
| `Q6_K` | `w = (d_w · sc_g) · (u6 - 32)` | `(d_w · d_x) · (Σ_g sc_g (Σ u6 · q_x) - 32 · Σ_g sc_g · bsums[g])` |
| `Q2_K` | `w = (d_w · s_g) · u2 - (dmin_w · m_g)` | `(d_w · d_x) · Σ_g s_g (Σ u2 · q_x) - (dmin_w · d_x) · Σ_g m_g · bsums[g]` |
| `Q3_K` | `w = (d_w · sc_g) · (u3 - 4)` | `(d_w · d_x) · (Σ_g sc_g (Σ u3 · q_x) - 4 · Σ_g sc_g · bsums[g])` |

---

## 5. Execution-Scoped Activation Reuse & Memory Accounting

Temporary packed activations are encapsulated in `SharedPackedActivations` (`backend-cpu/src/dispatch.rs`) and live **strictly for the duration of a single backend call** (dropped immediately upon return):

- **No global cache, no raw pointer identity across calls:** Reuse occurs strictly within one `linear_grouped` call (`Q/K/V` packed once and reused 3×; `Gate/Up` packed once and reused 2×; MoE selected experts' `Gate/Up` packed once per token group) or within one `linear_batch` call where two live `CpuTensor`s share the exact same immutable `Arc<PooledBuffer>` backing and shape (`same_backing_and_shape`).
- **Format separation:** Mixed legacy (`Q8_0`) + K-quant (`Q8_K`) grouped calls (e.g. `SmolLM2-135M Q4_K_M` where `Q`/`K` are `Q5_0` and `V` is `Q8_0`, or `Gate`/`Up` `Q5_0` vs `Q4_K`) pack each needed format at most once and dispatch each projection to its matching format.
- **Measured overhead & memory:** Packing consumes **`0.15%–0.90%`** of total forward wall time on real models, and peak temporary activation memory stays constant (`O(min(m, GEMM_MC) · k)`): `54.8–109.5 KiB` (`135M`), `173.4–346.8 KiB` (`0.5B`), `292–584 KiB` (`1.7B`/`2B`), `73–110 KiB` (`Dhir-5B`/`OLMoE`), completely independent of context length up to `16,384` tokens.
