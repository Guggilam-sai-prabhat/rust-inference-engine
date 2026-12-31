# Runtime Milestone 5E — Integer & Quantized SIMD Kernel Safety Review

**Scope:** New unsafe SIMD modules added in Runtime 5E:
- `cpu-kernels/src/x86_avx2_quant_ext.rs` (Exact FP32 SIMD kernels for `Q4_0`, `Q4_1`, `Q5_1`, `Q5_K`, `Q2_K`, `Q3_K`)
- `cpu-kernels/src/x86_avx2_intdot.rs` (AVX2 temporary activation packers `Q8_0` / `Q8_K` and native integer SIMD dot kernels for all 10 RIF 1.1 block encodings)
- Safe public wrappers in `cpu-kernels/src/lib.rs` and `#![forbid(unsafe_code)]` reference types in `cpu-kernels/src/act_quant.rs`

**Out of scope / unchanged:** The experimental mapped-storage boundary audited in [mapped-storage-safety-review.md](../runtime-5d4/mapped-storage-safety-review.md) remains **`PENDING MAINTAINER APPROVAL`**, fail-closed behind `--allow-experimental-mapped`. Runtime 5E does not modify or approve it and does not depend on mapped storage for any correctness or performance claim.

---

## 1. Workspace Safety Boundary Audit

- **Zero expansion of unsafe crates:** All 13 non-kernel, non-snapshot workspace crates (`engine-tensor`, `engine-format`, `engine-backend`, `engine-backend-cpu`, `engine-models`, `engine-kvcache`, `engine-tokenizer`, `engine-sampler`, `engine-cli`, `engine-conformance`, `engine-backend-vk`, `engine-scheduler`, `engine-server`) retain `#![forbid(unsafe_code)]`.
- **Leaf-crate lint enforcement:** `cpu-kernels/src/lib.rs` enforces `#![deny(unsafe_code)]`, `unsafe_op_in_unsafe_fn = "deny"`, and `clippy::undocumented_unsafe_blocks = "deny"`. Every `unsafe` block carries an explicit `// SAFETY:` justification.
- **No unsafe code in scheduling, residency, model orchestration, or tokenizer:** Dynamic cost-weighted tile work-stealing (`backend-cpu/src/dispatch.rs`), worker imbalance telemetry (`backend-cpu/src/thread_pool.rs`), MoE wave batching (`models/src/decoder.rs`), and Unicode NFC (`tokenizer/src/nfc.rs`) are 100% safe Rust.

---

## 2. Mandatory Pre-Conditions Enforced Before Any `unsafe` Intrinsic

Every safe wrapper in `cpu-kernels/src/lib.rs` enforces all six invariants before calling an internal `unsafe` function:

1. **Runtime ISA Proof Token:**
   - Every `AVX2 + FMA` entry point requires `Avx2FmaToken`; every `F16C` variant requires `Avx2FmaF16cToken`.
   - Tokens have private zero-sized fields and can ONLY be constructed via `Avx2FmaToken::detect()` / `Avx2FmaF16cToken::detect()` backed by `std::arch::is_x86_feature_detected!`. Executing an unavailable ISA is impossible through the safe API.
2. **Checked Geometry & Exact Slice Lengths:**
   - `checked_mul` and `k % block_elements == 0` are verified before entering `unsafe`.
   - Exact weight byte length (`w_bytes.len() == n * row_bytes`), activation length (`x.len() == m * k` or `act.rows() == m && act.blocks_per_row() == k / block_elements`), and output length (`out.len() == m * n`) are asserted (`assert_eq!`) prior to pointer arithmetic.
   - Malformed payloads (truncated weights, non-multiple `k`, out-of-range block sizes) are rejected in safe Rust before any SIMD load executes (verified in `engine-cpu-kernels` unit test `avx2_all_ten_encodings_misaligned_and_malformed_bounds_checks` and `conformance/tests/runtime_simd_encodings.rs::malformed_quantized_payloads_rejected_before_unsafe_kernels`).
3. **Unaligned Loads/Stores Only:**
   - All SIMD memory operations use unaligned intrinsics (`_mm256_loadu_ps`, `_mm256_loadu_si256`, `_mm_loadu_si128`, `_mm256_storeu_si256`, `_mm_storeu_ps`). Packed RIF 1.1 block strides (e.g. `18 B` `Q4_0`, `22 B` `Q5_0`, `84 B` `Q2_K`, `110 B` `Q3_K`, `144 B` `Q4_K`, `176 B` `Q5_K`, `210 B` `Q6_K`) are inherently unaligned; unaligned slices at arbitrary byte offsets (`+1`, `+3`, `+7`) are explicitly tested without UB.
4. **No Aliasing / Disjoint Output Ownership:**
   - Workers operate on disjoint output row ranges via safe slice splitting and per-worker `scratch.out_buf`; `w_bytes` and `SharedPackedActivations` are shared read-only behind `Arc` / `&[u8]` with zero interior mutability.
5. **Bounded Allocation with Checked Arithmetic:**
   - `validate_pack_geometry` uses `checked_mul` and `try_reserve_exact`, bounded strictly by `max_temp_act_quant_bytes <= MAX_TEMP_ACT_QUANT_BYTES (16 MiB)`. Non-finite activations (`NaN` / `±Inf`) and `Q8_0` `sum_x` overflow return `Err(ActivationQuantError)` rather than clamping or producing UB.
6. **No `transmute`, No Raw Lifetime Fabrication:**
   - Block field reads use `.as_ptr().add(offset)` within proven slice bounds or `u16::from_le_bytes` / `u32::from_le_bytes`.

---

## 3. Integer Arithmetic Saturation & Overflow Audit (`x86_avx2_intdot.rs`)

### 3.1 `VPMADDUBSW` Non-Saturation Invariant

`_mm256_maddubs_epi16(u, s)` computes `saturate_i16(u[2k] * s[2k] + u[2k+1] * s[2k+1])` with unsigned `u ∈ [0, 255]` and signed `s ∈ [-128, +127]`.

**Type-level enforcement:** Both `PackedQ8_0Activations` and `PackedQ8KActivations` have private fields and enforce `qs[j] ∈ [-127, +127]` (strictly excluding `-128`) in all constructors (`pack_q8_0_*`, `pack_q8_k_*`, and `from_validated_blocks`).

- **`Q8_0` signed×signed trick (`abs_epi8` + `sign_epi8`):**
  - `_mm256_abs_epi8(w)` maps `w ∈ [-128, +127]` to unsigned `u ∈ [0, 128]` (specifically `abs(-128) = 0x80 = 128` as `u8`).
  - `_mm256_sign_epi8(xq, w)` negates `xq` when `w < 0`, zeroes when `w == 0`, preserves when `w > 0`. Because `xq ∈ [-127, +127]` (never `-128`), `-xq ∈ [-127, +127]` is **always exact** (the classical `-(-128) = -128` two's-complement wraparound is structurally impossible!).
  - Maximum pairwise product sum: `2 × 128 × 127 = 32,512 < 32,767` (`i16::MAX`), minimum `-32,512 > -32,768` (`i16::MIN`). **Zero saturation possible.**
- **Unsigned-nibble/plane formats (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`):**
  - Maximum `u` is `63` (`Q6_K`), giving max pairwise sum `2 × 63 × 127 = 16,002 << 32,767`. **Zero saturation possible.**

### 3.2 `i32` Block Accumulator Overflow Audit

- `Q8_0` (32 elems): `max |acc| = 32 × 128 × 127 = 520,192`.
- `Q4_0` / `Q5_0`: `max |acc| = 32 × 16 × 127 = 65,024`; `sum_q << 4` `max |val| = 65,024`.
- `Q4_K` / `Q5_K` (256 elems, 6-bit scale `<= 63`, `u <= 31`): `max |pos| = 256 × 31 × 127 × 63 = 63,493,632 << 2,147,483,647`; `min` (`m <= 63`, `|bsums| <= 2032`): `16 × 63 × 2032 = 2,048,256`.
- `Q6_K` (256 elems, signed `sc ∈ [-128, +127]`, `u6 ∈ [0, 63]`):
  - `max |raw| = 256 × 63 × 127 × 128 = 262,172,672`.
  - `max |bs << 5| = 32 × (16 × 128 × 2032) = 133,169,152`.
  - `max |raw - (bs << 5)| = 395,341,824 << 2,147,483,647` (`i32::MAX`). **Zero overflow possible even for `sc = -128` across all 16 sub-blocks!**
- `Q2_K` (`s <= 15`, `u2 <= 3`) & `Q3_K` (`|sc| <= 32`, `u3 <= 7`): `max |acc| <= 14,574,592 << 2,147,483,647`.

### 3.3 Adversarial Verification & Tooling Scope

- **Adversarial unit & conformance coverage:** `conformance/tests/runtime_integer_dot.rs::adversarial_saturation_and_overflow_boundaries_have_zero_integer_error` feeds `0x80` (`-128`), `0x7F`, `0xFF`, `0x00`, and alternating `±127` vectors into all 10 AVX2 block accumulators and asserts **strict equality (`0` diff)** against the independent pure-safe `i64` scalar implementation (`act_quant.rs`).
- **Miri / sanitizer scope & limitations:**
  - Safe packing & pure-`i64` integer-dot reference (`cpu-kernels/src/act_quant.rs`) and all `#![forbid(unsafe_code)]` crates have zero unsafe blocks and are fully amenable to Miri / ASan on nightly toolchains.
  - Architecture-specific x86 AVX2/FMA/F16C intrinsics (`std::arch::x86_64::_mm256_*`) cannot be executed by Miri (which lacks emulation for target-feature SIMD intrinsics) and the offline qualification toolchain (`stable-x86_64-pc-windows-msvc 1.100.1` + Debian GNU stable) does not ship nightly Miri or LLVM sanitizers. Therefore SIMD intrinsic safety relies on: (a) strict `cpu-kernels/` isolation, (b) pre-validated bounds & unaligned loads, (c) mathematical saturation/overflow proofs above, (d) misaligned/malformed boundary tests, and (e) differential verification against the safe scalar oracle on both Windows MSVC and Linux GNU x86_64.
