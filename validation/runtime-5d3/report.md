# Runtime Milestone 5D.3 Qualification Report — Native Mixture of Experts Architecture and Sparse Inference

## 1. Executive Summary

Runtime Milestone 5D.3 delivers general-purpose, hardware-neutral, native sparse Mixture of Experts (MoE) Transformer execution inside the RIF 1.1 container without modifying RIF 1.1 binary framing, adding external dependencies, or introducing any new `unsafe` code.

All three official trained checkpoints of **`zenteiq-ai/Dhir-5B-A1.7B`** (5.09B total parameters, ~1.7B active parameters, 28 MoE layers × 12 routed experts × top-2 routing) — **GGUF `Q4_K_M` (`3.36 GB`)**, **GGUF `Q8_0` (`5.42 GB`)**, and **sharded Safetensors `BF16` (`10.20 GB`)** — were converted natively to RIF 1.1, verified byte-for-byte against their sources (`< 4 MiB` verifier RSS), and executed natively in both independent scalar reference mode and AVX2+FMA+F16C multithreaded SIMD mode on an 8 GiB laptop (`7.84 GiB` usable RAM) via explicit-budget selective expert streaming and hybrid expert-aware residency.

Key headline results:

- **Exact conversion & independent payload verification**: `1,263/1,263` tensors verified across `Q4_K_M`, `Q8_0`, and `BF16` with `exact_byte_identity = true`, disjoint and complete lossless slicing of all `84` rank-3 GGUF stacked expert tensors into `1,008` independently addressable RIF 1.1 expert owners, `0.0` max error across `168,384` independently decoded quantization blocks, deterministic bit-exact repeat conversion, and `13.4 MiB` peak conversion working set.
- **100.0% router decision agreement (`0` divergences)**: across all 28 MoE layers in both Scalar and SIMD 4T execution against independent NumPy FP32 source-weight references (`Q4_K_M`: `896/896`, SIMD `max_router_logit_err = 6.20e-6`, `max_weight_err = 7.15e-7`; `Q8_0`: `448/448`, `5.72e-6` / `6.26e-7`; `BF16`: `448/448`, `5.96e-6` / `6.56e-7`).
- **Full-vocabulary numerical & greedy parity**: against independent NumPy FP32 references using identical decoded source weights:
  - `Q4_K_M` (32 tok): Scalar `max_abs = 9.54e-5`, SIMD 4T `max_abs = 2.67e-5`, `cos = 1.000000`, `32/32` top-1 & top-5, `4/4` greedy tokens exact.
  - `Q8_0` (16 tok): Scalar `max_abs = 9.73e-5`, SIMD 4T `max_abs = 2.78e-5`, `cos = 1.000000`, `16/16` top-1 & top-5, `4/4` greedy tokens exact.
  - `BF16` (16 tok, `10.19 GB` streamed inside a `1 GiB` budget): Scalar `max_abs = 1.02e-4`, SIMD 4T `max_abs = 4.15e-5`, `cos = 1.000000`, `16/16` top-1 & top-5, `4/4` greedy tokens exact.
- **Proven sparse execution & selective expert acquisition**: during single-token streaming across all three real checkpoints, exactly **`56`** routed expert FFNs execute (`28 × 2`), **`280`** unselected experts are skipped (`28 × 10`), and expert storage bytes read equal exactly **`1/6` (`16.67%`)** of total expert payload bytes.
- **Expert-aware hybrid caching & budget scaling**: on `Q4_K_M` (`3.36 GB` model), `Hybrid/ExpertAware` strictly enforces every tested budget from `256 MiB` (`299.4 MiB` peak OS working set) to `2 GiB` (`2,047.5 MiB` peak WS, **`39.40 tok/s` prefill / `7.47 tok/s` decode / `863.3 ms` TTFT** with **`100.0%` expert cache hit rate** and **`0 B/tok`** expert storage reads). At `1.5 GiB`, `ExpertAware` achieves **`4.82–5.01 tok/s`** (`6.40×` over synchronous streaming, `+14.2%` decode and `+59.4%` prefill over generic LRU) by protecting shared/router weights from expert-churn eviction.
- **Bit-exact multithreaded determinism**: `1T`, `2T`, `4T`, and `8T` produce **`0.0` max absolute difference (100% bit-exact)** full-vocabulary `[8, 131072]` logits and identical 16-token greedy generations across all 6 thread configurations (`1T`, `2T`, `4T`, `8T`, `auto`, `split P=4/D=8`).
- **Zero dense regressions & cross-platform verification**: all 8 prior dense models (`SmolLM2-135M` F16/Q8_0/Q4_K_M/Q6_K, `SmolLM2-1.7B` Q4_K_M, `Dhir-2B` Q4_K_M/Q8_0/BF16) preserve exact greedy outputs and stay within the 3% performance threshold; `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, and `cargo test --all-targets` pass 100% on both Windows x64 MSVC (`177/177`) and Debian WSL Linux x64 GNU (`178/178`) with **zero new `unsafe` code**.

---

## 2. Host Hardware & Provenance

### 2.1 Qualification Host (`results/hardware.json`)

| Component | Observed Value |
|---|---|
| CPU | x86_64 (`Intel Core i5-10300H`), 4 physical cores, 8 logical threads |
| Active SIMD Tier | `x86_64-avx2-fma-f16c` (`sse2..sse4.2`, `avx`, `avx2`, `fma`, `f16c`, `bmi1`, `bmi2`) |
| Usable Installed RAM | `7.84 GiB` (`8,412,778,496` bytes) |
| Storage | `C:` NVMe SSD (`~8.3 GiB` free — used for `Q4_K_M` snapshots); `D:` 7200 RPM SATA HDD (`~675 GiB` free — used for `Q8_0` & `BF16` snapshots and RIF storage) |
| Measured Memory Bandwidth | L1d `163.84 GB/s`, L2 `62.42 GB/s`, L3 `49.93 GB/s`, DRAM (1T/4T) recorded in [hardware.json](results/hardware.json) |
| Operating Systems Verified | Windows x64 MSVC (native benchmarks + tests); Debian WSL Linux x64 GNU (`fmt`/`clippy`/`test` workspace verification only; native Linux performance not claimed from WSL) |

### 2.2 Pinned Reference Model Provenance (`model-manifest.json`)

| Variant | Source Repository & Pinned Revision | License | Source Bytes | Source SHA-256 / Shards | Producer |
|---|---|---|---|---|---|
| **BF16 (Safetensors)** | `zenteiq-ai/Dhir-5B-A1.7B` @ `b2e70cd2c335dd9758983992fcc734574dba866e` | Apache-2.0 | `10,196,018,331` (4 shards + metadata) | 4 shard digests + 8 metadata digests pinned in [model-manifest.json](model-manifest.json) | Official Hugging Face Safetensors checkpoint |
| **Q8_0 (GGUF)** | `zenteiq-ai/Dhir-5B-A1.7B-GGUF` @ `e3c24a9354c07751693f57cadbc99037190804f6` | Apache-2.0 | `5,422,206,560` | `864d24e8572c5d781272d740ca9f6b4e56343f496dc59442a44508ebcb8d1945` | `llama.cpp` ZenteiQ Dhir fork (`4e70a3aa`, GGUF v3, quant v2, file_type 7) |
| **Q4_K_M (GGUF)** | `zenteiq-ai/Dhir-5B-A1.7B-GGUF` @ `e3c24a9354c07751693f57cadbc99037190804f6` | Apache-2.0 | `3,361,673,024` | `6e137eb3d1713419c73c9a4cad1ea6e851f6f9aa9c361c4715492c62cda5e1c9` | `llama.cpp` ZenteiQ Dhir fork (`4e70a3aa`, GGUF v3, quant v2, file_type 15) |

---

## 3. Architecture Audit, Profile & Canonical Tensor Representation

Full details are documented in [moe-architecture-audit.md](moe-architecture-audit.md), [tensor-mapping.md](tensor-mapping.md), and [docs/MOE_RUNTIME_ARCHITECTURE.md](../../docs/MOE_RUNTIME_ARCHITECTURE.md).

- **Verified semantics (`org.rif.dhir_moe`, configuration version `1`)**: 28 Transformer layers (all MoE; `layer_placement = "all_layers"`), `hidden_size = 2,560`, `query_heads = 20`, `kv_heads = 5`, `head_dim = 128`, Q/K per-head RMSNorm before split-half RoPE (`rope_theta = 10,000,000`), `rms_norm_eps = 1e-6`, `vocab_size = 131,072`, untied `output.weight`, `expert_count = 12`, `experts_per_token = 2`, `expert_intermediate_size = 1,536`, `router_bias = false`, `shared_experts = null`, `scoring = "softmax"`, `selection = "top_k_after_scoring"`, `normalize_selected_weights = true`, `routing_weight_scale = 1.0`, `activation = "swiglu"`.
- **Training-only parameters not required for inference**: `router_aux_loss_coef = 0.01`, `attention_dropout = 0.0`, `output_router_logits = false`.
- **Canonical RIF 1.1 ownership**: every expert projection is stored as its own canonical owner (`layers.L.moe.experts.E.{gate,up,down}.weight`) alongside `layers.L.moe.router.weight`, expanding `339` GGUF tensors (`84` rank-3 stacked `[in, out, 12]` tensors) losslessly into `1,263` independently addressable RIF 1.1 tensors without duplicating payload bytes or changing RIF 1.1 binary framing.
- **Fail-closed admission (`results/admission.json`)**: invalid expert counts, `top_k > E`, missing/duplicate experts, wrong router/expert dimensions, wrong GGUF expert-axis ordering, invalid packed block geometry, router bias, shared experts, non-softmax routing, and non-SwiGLU activations are all explicitly rejected.

---

## 4. Conversion, Exact Payload Verification & Native Tokenizer Parity

### 4.1 Real-Model Conversion & Independent Verification (`results/conversion.json`, `results/tensor_verification.json`)

| Model Profile | Source Encoding | Source Bytes | RIF 1.1 Bytes | RIF SHA-256 (prefix) | Conversion Time | Validate Time | Conv Peak WS | Exact Byte Identity | Verifier Peak WS |
|---|---|---:|---:|---|---:|---:|---:|---|---:|
| `org.rif.dhir_moe` v1 | GGUF `Q4_K_M` | `3,361,673,024` | `3,361,872,389` | `9d8403f672343858` | `341.43 s` | `57.44 s` | `13.36 MiB` | **PASS** (`1,263` tensors; `84` stacked → `1,008` slices disjoint & complete; `141,312` block decodes `max_abs = 0.0`; deterministic repeat exact) | `3.47 MiB` |
| `org.rif.dhir_moe` v1 | GGUF `Q8_0` | `5,422,206,560` | `5,422,404,997` | `b18453212a9d0ff3` | `567.74 s` | `97.92 s` | `13.36 MiB` | **PASS** (`1,263` tensors; `84` stacked → `1,008` slices disjoint & complete; `27,072` block decodes `max_abs = 0.0`) | `3.46 MiB` |
| `org.rif.dhir_moe` v1 | Safetensors `BF16` | `10,196,018,331` | `10,195,977,832` | `369a7478e12e2daf` | `1,173.49 s` | `191.93 s` | `13.39 MiB` | **PASS** (`1,263` BF16 tensors; `10,188,942,336 B` payload `exact_byte_identity = true`) | `3.48 MiB` |

*(Conversion times reflect HDD-backed staged write + full streaming readback verification on `D:` while bounding process working set to `13.4 MiB` even on the `10.20 GB` checkpoint.)*

### 4.2 Native Tokenizer Qualification (`results/tokenizer.json`)

All three converted RIF 1.1 artifacts (`Q4_K_M`, `Q8_0`, `BF16`) achieved **`0` mismatches** against `tokenizers==0.21.4` and `jinja2==3.1.4` across the full qualification corpus:

- `1,130 / 1,130` encoding prompts (with/without special tokens, Unicode, Indic scripts, CR/CRLF, byte-level BPE, streaming UTF-8).
- `131,077 / 131,077` decode sequences (`vocab_size = 131,072`, `129,608` merges, `1,394` added tokens).
- `10 / 10` chat template cases.

---

## 5. Independent Numerical Correctness, Routing & Quantization Quality

Every real checkpoint was compared against an independent NumPy FP32 reference (`validation/runtime-5d3/reference/moe_reference.py`) decoding the exact same source weights without reusing any native Rust routing or conversion code.

### 5.1 Router Correctness Across All 28 MoE Layers (`results/router_correctness.json`)

| Encoding & Mode | Decisions Compared | Selected Expert Agreement | Divergences | Max Router Logit Error | Max Routing Prob Error | Max Selected Weight Error | Min Top-k Margin |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Q4_K_M` Scalar | `896` (`32 × 28`) | **100.0% (`896/896`)** | `0` | `2.29e-5` | `1.79e-6` | `2.92e-6` | `9.28e-6` |
| `Q4_K_M` SIMD 4T | `896` (`32 × 28`) | **100.0% (`896/896`)** | `0` | `6.20e-6` | `4.17e-7` | `7.15e-7` | `9.28e-6` |
| `Q8_0` Scalar | `448` (`16 × 28`) | **100.0% (`448/448`)** | `0` | `1.76e-5` | `1.70e-6` | `1.70e-6` | `4.07e-5` |
| `Q8_0` SIMD 4T | `448` (`16 × 28`) | **100.0% (`448/448`)** | `0` | `5.72e-6` | `4.17e-7` | `6.26e-7` | `4.07e-5` |
| `BF16` Scalar | `448` (`16 × 28`) | **100.0% (`448/448`)** | `0` | `2.38e-5` | `2.35e-6` | `2.62e-6` | `2.10e-5` |
| `BF16` SIMD 4T | `448` (`16 × 28`) | **100.0% (`448/448`)** | `0` | `5.96e-6` | `5.36e-7` | `6.56e-7` | `2.10e-5` |

### 5.2 Full-Vocabulary, Layerwise & Individual Expert Parity (`results/scalar_correctness.json`, `results/simd_correctness.json`, `results/layerwise_parity.json`, `results/expert_correctness.json`)

| Encoding | Mode | Tokens | Max Logit Abs Error | Cosine Sim | Top-1 / Top-5 Match | 4-Token Greedy Parity | Layerwise Max Abs (`47` tensors) | Individual Expert Max Abs (`gate`/`up`/`swiglu`/`down`) | Cached vs Uncached Max Abs |
|---|---|---:|---:|---:|---|---|---:|---:|---:|
| `Q4_K_M` | Scalar | `32` | `9.54e-5` | `0.999999999998` | `32/32` / `32/32` | **EXACT** `[1632,1884,2568,20595]` | `3.13e-4` | `4.43e-4` (`100` tensors) | — |
| `Q4_K_M` | SIMD 4T | `32` | `2.67e-5` | `1.000000000000` | `32/32` / `32/32` | **EXACT** `[1632,1884,2568,20595]` | `6.10e-5` | `4.58e-5` (`100` tensors) | `2.10e-5` (`32/32` top-1) |
| `Q8_0` | Scalar | `16` | `9.73e-5` | `0.999999999998` | `16/16` / `16/16` | **EXACT** `[8517,7941,8370,6763]` | `3.40e-4` | `5.34e-4` (`88` tensors) | — |
| `Q8_0` | SIMD 4T | `16` | `2.78e-5` | `1.000000000000` | `16/16` / `16/16` | **EXACT** `[8517,7941,8370,6763]` | `6.87e-5` | `8.39e-5` (`88` tensors) | `2.00e-5` (`16/16` top-1) |
| `BF16` | Scalar | `16` | `1.02e-4` | `0.999999999998` | `16/16` / `16/16` | **EXACT** `[8517,7941,8370,6763]` | `1.47e-4` | `2.59e-4` (`96` tensors) | — |
| `BF16` | SIMD 4T | `16` | `4.15e-5` | `1.000000000000` | `16/16` / `16/16` | **EXACT** `[8517,7941,8370,6763]` | `1.53e-4` | `1.07e-4` (`96` tensors) | `2.00e-5` (`16/16` top-1) |

Additionally, `Q4_K_M` passed a `128`-token SIMD 4T end-to-end forward + 4-step greedy check (`100.99 s`, `1,068.1 MiB` peak WS) and full KV cache invariant verification (`logical_bytes_per_token = 143,360 B = 140 KiB/tok`, `reset_reuse_bit_exact = true`, `sequence_isolation_bit_exact = true`, `rollback_bit_exact = true`, context and KV memory limits cleanly rejected).

### 5.3 Quantization Quality vs Original BF16 (`results/quantization_quality.json`)

Separately from runtime correctness (which is `100.0%` route-exact and `<= 4.15e-5` max abs for each encoding against its own weights), comparing the quantized checkpoints against the original BF16 reference on the same 16 tokens shows expected quantization-induced routing drift at tight router margins (e.g., Layer 0 token 7 has a `7.93e-5` top-k margin in BF16):

| Quantized Variant vs BF16 | Route Agreement (`448` decisions) | Divergences | Logit Cosine Sim | Top-1 Match (16 pos) | 4-Token Greedy Match vs BF16 |
|---|---:|---:|---:|---:|---|
| `Q8_0` vs `BF16` | `93.97%` (`421/448` order; `431/448` set) | `27` | `0.99454` | `8/16` | **Exact** (`[8517,7941,8370,6763]`) |
| `Q4_K_M` vs `BF16` | `94.42%` (`423/448` order; `434/448` set) | `25` | `0.99453` | `12/16` | Prefix-16 identical (`8517` matches at pos 16) |

---

## 6. Sparse Execution & Selective Expert Acquisition Proof (`results/sparse_execution.json`)

| Encoding & Workload | Total Experts (`28 × 12`) | Active Experts / Layer | Expert FFNs Executed | Unused Experts Skipped | Expert Param Bytes Processed | Expert Storage Bytes Read | Total Expert Weight Bytes | Expert Read Fraction |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Q4_K_M` 1-tok streaming | `336` | `2` | **`56`** | **`280`** | `399,974,400` | **`399,974,400`** | `2,399,846,400` | **Exact `16.67%` (`1/6`)** |
| `Q8_0` 1-tok streaming | `336` | `2` | **`56`** | **`280`** | `701,890,560` | **`701,890,560`** | `4,211,343,360` | **Exact `16.67%` (`1/6`)** |
| `BF16` 1-tok streaming | `336` | `2` | **`56`** | **`280`** | `1,321,205,760` | **`1,321,205,760`** | `7,927,234,560` | **Exact `16.67%` (`1/6`)** |
| `Q4_K_M` 32-tok prefill (Workload C) | `336` | `2–12` (data-dep.) | **`175`** | **`161`** | `1,254,481,920` | — | `2,399,846,400` | `52.1%` active experts |
| `Q4_K_M` 128-tok prefill (Workload B) | `336` | `2–12` (data-dep.) | **`180`** | **`156`** | `1,290,700,800` | — | `2,399,846,400` | `53.6%` active experts |
| `Q4_K_M` 2,048-tok prefill (Workload C) | `336` | `2–12` (data-dep.) | **`185`** | **`151`** | `1,326,919,680` | — | `2,399,846,400` | `55.1%` active experts |

In `Dhir-5B-A1.7B`, shared non-expert weights (`955.5 MB` in `Q4_K_M`, `1,204.5 MB` in `Q8_0`, `2,261.7 MB` in `BF16`) always participate in every token alongside the `2/12` active experts, so whole-model active decode traffic is `1.36 GB/tok` (`Q4_K_M`), `1.91 GB/tok` (`Q8_0`), and `3.58 GB/tok` (`BF16`) rather than an unconditional `6×` reduction.

---

## 7. Real-Model Native Generation (`results/generation.json`)

Prompt (`--chat`, greedy `--temperature 0`): *"Explain photosynthesis in one clear sentence."*

- **`Q4_K_M` Hybrid `1.5 GiB` (32 tok, `1,577.7 MiB` WS)**: *"Photosynthesis is the process by which green plants use sunlight, water, and carbon dioxide to produce oxygen and energy in the form of glucose."*
  - Prefix consistency (`4 ⊂ 8 ⊂ 16 ⊂ 32`): **PASS**.
  - Streaming vs `--no-stream` (8 tok): **EXACT**.
  - Pure `streaming` (`512 MiB` budget, `316.2 MiB` peak WS) vs `hybrid` (`1.5 GiB` budget) greedy parity (8 tok): **EXACT**.
  - Seeded stochastic repeatability (`seed=123, T=0.7, top_k=40, top_p=0.9`, 12 tok, 2 runs): **EXACT** (*"The monsoon's gentle embrace dances through the trees,"*).
- **`Q8_0` Hybrid `1.5 GiB` (16 tok, `1,569.4 MiB` WS)**: *"Photosynthesis is the process by which green plants, algae, and some bacteria convert light"*
- **`BF16` Hybrid `1.5 GiB` (8 tok, `1,566.7 MiB` WS — `10.20 GB` model inside `1.5 GiB` RAM)**: *"Photosynthesis is the process by which green"*

---

## 8. Performance, Expert Grouping, Caching, Residency & Long-Context Scaling

### 8.1 Thread Scaling & Bit-Exact Determinism (`results/thread_scaling.json`)

Measured on `Dhir-5B-A1.7B Q4_K_M`, Workload A (`34 → 16`, `1.5 GiB` Hybrid ExpertAware, `warmup=1, reps=3`):

| Config | Prefill / Decode Threads | Prefill (`tok/s`) | Decode (`tok/s`) | TTFT (`ms`) | Peak WS (`MiB`) | 16-Tok Greedy Match | Full-Vocab `[8, 131072]` Logits vs 1T |
|---|---|---:|---:|---:|---:|---|---|
| `1T` | `1 / 1` | `7.37` | `2.23` | `4,612.1` | `1,580.6` | Reference | `bit_exact = true` (`max_abs = 0.0`) |
| `2T` | `2 / 2` | `12.88` | `3.62` | `2,639.9` | `1,580.9` | **EXACT** | **`bit_exact = true` (`max_abs = 0.0`)** |
| `4T` | `4 / 4` | `9.23` | `3.17` | `3,682.8` | `1,581.5` | **EXACT** | **`bit_exact = true` (`max_abs = 0.0`)** |
| `8T` | `8 / 8` | `10.90` | `3.67` | `3,120.9` | `1,581.8` | **EXACT** | **`bit_exact = true` (`max_abs = 0.0`)** |
| `auto` | `4 / 4` | `9.33` | `3.37` | `3,645.0` | `1,581.5` | **EXACT** | — |
| `split_P4_D8` | `4 / 8` | **`17.66`** | **`4.97`** | **`1,925.7`** | `1,575.5` | **EXACT** | — |

*(Laptop thermal turbo variance on the 4C/8T i5-10300H explains the 4T dip relative to 2T and `split_P4_D8`.)*

### 8.2 Budget Scaling & Memory Accounting (`results/expert_residency.json`, `results/memory_accounting.json`)

Measured on `Dhir-5B-A1.7B Q4_K_M` (`3,355,318,272 B` unique weights = `952.0 MB` shared + `3.44 MB` router + `2,399.8 MB` experts; Workload A `34 → 16`, 4T, `Hybrid/ExpertAware`, `pf=1`):

| Weight Budget | Peak Managed Weights (`B`) | Within Budget | Peak Resident Experts (`B`) | Peak OS WS (`MiB`) | Expert Hit % | Expert Reads / Tok (`MB`) | Prefill (`tok/s`) | Decode (`tok/s`) | TTFT (`ms`) |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `256 MiB` | `268,347,392` | **YES** | `72,806,400` | `299.4` | `0.0%` | `509.6` | `16.77` | `1.24` | `2,027.8` |
| `512 MiB` | `536,819,712` | **YES** | `135,659,520` | `556.5` | `0.0%` | `533.6` | `15.49` | `1.41` | `2,194.9` |
| `768 MiB` | `805,261,312` | **YES** | `212,613,120` | `812.3` | `0.0%` | `459.4` | `14.61` | `1.61` | `2,328.2` |
| `1,024 MiB` | `1,073,713,152` | **YES** | `306,984,960` | `1,068.7` | `0.0%` | `400.0` | `18.02` | `2.50` | `1,887.2` |
| `1,536 MiB` | `1,610,546,592` | **YES** | `843,816,960` | `1,581.5` | `75.96%` | `58.4` | `19.17` | `5.01` | `1,773.9` |
| `2,048 MiB` | `2,127,866,592` | **YES** | `1,361,111,040` | `2,047.5` | **`100.0%`** | **`0.0`** | **`39.40`** | **`7.47`** | **`863.3`** |

Across all budgets, auxiliary runtime buffers remain compact and strictly bounded: KV cache `7.17 MB`, activation pool `4.66–5.18 MB`, worker scratch `0.71–1.06 MB`, routing plan `6.04 KiB`, gather/scatter `696.3 KiB`, expert accum `348.2 KiB`, actively leased/in-flight bytes `0 B` after completion.

**Resident mode feasibility (`results/expert_residency.json`)**: `Q4_K_M` (`~3.88 GiB` required > `3.10 GiB` free physical RAM), `Q8_0` (`5.04 GiB` weights), and `BF16` (`9.49 GiB` weights) are accurately reported as **`BLOCKED: insufficient memory`** on this `7.84 GiB` host.

### 8.3 Cache Policy Comparison — Workload G (`results/expert_cache.json`)

Measured on `Dhir-5B-A1.7B Q4_K_M` at `1.5 GiB` budget (`34 → 16`, 4T, `warmup=1, reps=3`):

| Policy | Expert Hit % | Byte Hit % | Expert Evictions | Expert Reads / Tok (`MB`) | Total Reads / Tok (`MB`) | Expert Acq (`ms`) | Prefetch Wait (`ms`) | Prefill (`tok/s`) | Decode (`tok/s`) | Peak WS (`MiB`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `streaming_sync` (`pf=0`) | `0.00%` | `0.00%` | `3,045` | `399.97` | `1,166.70` | `7,034.3` | `0.0` | `9.47` | `0.75` | `306.2` |
| `streaming_pf1` (`pf=1`) | `0.00%` | `0.00%` | `3,045` | `399.97` | `1,167.87` | `4,061.7` | `662.1` | `11.88` | `1.01` | `584.2` |
| `hybrid_stable_pinned` | `25.81%` | `26.02%` | `2,259` | `296.76` | `296.76` | `2,669.0` | `454.5` | `20.96` | `2.97` | `1,561.2` |
| `hybrid_lru` | `75.96%` | `75.89%` | `734` | `58.44` | `73.65` | `2,360.9` | `102.0` | `12.23` | `4.22` | `1,581.8` |
| **`hybrid_expert_aware`** | **`75.96%`** | **`75.89%`** | **`732`** | **`58.44`** | **`58.44`** | **`2,140.3`** | **`0.0`** | **`19.49`** | **`4.82`** | **`1,581.1`** |

Why `ExpertAware` wins: it pins all shared attention/norm/router weights (plus output projection where budget permits) so expert churn cannot evict shared weights (`58.44 MB/tok` total reads vs `73.65 MB/tok` for plain LRU), delivering **`6.40×` decode speedup** over synchronous streaming and **`+14.2%` decode / `+59.4%` prefill** over generic LRU.

### 8.4 Multi-Encoding & Interactive Workloads (`results/performance.json`)

| Encoding & Workload | Residency & Budget | Snapshot Storage | Prefill (`tok/s`) | Decode (`tok/s`) | TTFT (`ms`) | Decode Active BW (`GB/s`, Shared + Expert) | Expert Hit % | Peak Managed (`B`) | Peak WS (`MiB`) |
|---|---|---|---:|---:|---:|---|---:|---:|---:|
| `Q4_K_M` Workload A (`34→16`) | Hybrid ExpertAware `2 GiB` | NVMe SSD | `39.40` | `7.47` | `863.3` | warm cached (`0 B/tok` expert read) | `100.0%` | `2,127,866,592` | `2,047.5` |
| `Q4_K_M` Workload B (`128→32`) | Hybrid ExpertAware `1.5 GiB` | NVMe SSD | `33.86` | `5.94` | `3,780.2` | `8.05` (`5.68` + `2.38`) | `81.05%` | `1,610,546,592` | `1,608.3` |
| `Q8_0` Workload A (`34→16`) | Hybrid ExpertAware `1.5 GiB` | 7200 RPM HDD | `1.21` | `0.31` | `28,116.2` | `0.60` (`0.38` + `0.22`) | `48.18%` | `1,608,425,952` | `1,573.9` |
| `BF16` Workload A (`34→4`) | Hybrid ExpertAware `1.5 GiB` | 7200 RPM HDD | `0.73` | `0.058` | `46,672.9` | `0.21` (`0.13` + `0.08`) | `0.00%` | `1,607,658,496` | `1,575.5` |

*(For `Q8_0` and `BF16`, decode throughput is storage-I/O bound on the 7200 RPM HDD because `C:` NVMe lacked free space for `5.42–10.20 GB` snapshots; compute latency itself is `~0.94 s` for 15 decode steps in `Q8_0` and `~0.37 s` for 3 decode steps in `BF16`.)*

### 8.5 Expert Grouping — Workloads E & H (`results/expert_grouping.json`)

- **Workload E (Real `Dhir-5B-A1.7B Q4_K_M`, 4T, `1.5 GiB` Hybrid)**:
  - `16` tokens: per-token `5,375.8 ms` (`2.98 tok/s`) → grouped `3,977.4 ms` (`4.02 tok/s`), **`1.35×` speedup**, `max_abs = 1.10e-5`, `cos = 0.99999999999989`, `top1_match = true`.
  - `32` tokens: per-token `8,001.8 ms` (`4.00 tok/s`) → grouped `5,145.8 ms` (`6.22 tok/s`), **`1.56×` speedup**, `max_abs = 1.24e-5`, `cos = 0.99999999999987`, `top1_match = true`.
- **Workload H (Synthetic routing distributions — separate from real-model routing; `H=2560, I=1536, E=12, k=2, M=32`, 4T)**:
  - `Q4_K`: `concentrated` **`5.31×`** (`14.08 ms` vs `74.77 ms`), `repeated` **`4.87×`**, `imbalanced` **`2.60×`**, `balanced` **`2.43×`**, `uniform` **`2.31×`**, `changing` **`2.18×`**.
  - `Q8_0`: `concentrated` **`6.08×`** (`13.71 ms` vs `83.32 ms`), `repeated` **`5.01×`**, `balanced` **`3.08×`**, `imbalanced` **`2.95×`**, `changing` **`2.81×`**, `uniform` **`2.71×`**.

### 8.6 Long-Context Scaling — Workloads C & D (`results/context_scaling.json`)

Measured on `Dhir-5B-A1.7B Q4_K_M` (`1.5 GiB` Hybrid ExpertAware, 4T):

| Prompt Tokens | Gen Tokens | Prefill (`tok/s`) | Decode (`tok/s`) | TTFT (`ms`) | KV Utilized (`MiB`) | Peak Resident Experts (`MiB`) | Peak Managed Weights (`B`) | Peak OS WS (`MiB`) | Prefill Active FFNs (`336` max) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `32` | `8` | `15.30` | `5.65` | `2,092.3` | `5.33` | `804.7` | `1,610,545,152` | `1,578.8` | `175` |
| `128` | `8` | `31.06` | `5.79` | `4,121.9` | `18.46` | `804.7` | `1,610,546,592` | `1,603.9` | `180` |
| `256` | `8` | `37.39` | `5.63` | `6,847.0` | `35.96` | `804.7` | `1,610,545,152` | `1,632.3` | `183` |
| `512` | `8` | **`38.47`** | `4.89` | `13,309.0` | `70.96` | `804.7` | `1,610,546,592` | `1,696.8` | `184` |
| `1,024` | `4` | `37.66` | `4.57` | `27,188.8` | `140.41` | `804.7` | `1,610,546,592` | `1,808.3` | `184` |
| `2,048` | `4` | `35.51` | `2.06` | `57,678.5` | `280.41` | `804.7` | `1,610,546,592` | `2,024.4` | `185` |

KV cache grows linearly at `143,360 B/tok` (`140 KiB/tok`) while resident expert memory stays completely flat at `804.7 MiB` (`843,816,960 B`) across the entire `32`–`2,048` context sweep. Sub-stage MoE timings remain tiny relative to matmul: even at `2,048` tokens, router projection is `82.5 ms`, top-k `37.2 ms`, gather/dispatch `442.3 ms`, and scatter-add aggregation `410.4 ms` vs `25,183.3 ms` expert compute (`< 3.7%` routing/dispatch/aggregation overhead).

---

## 9. Dense Runtime Regression Qualification (`results/dense_regressions.json`)

All 8 prior dense models were benchmarked in the same session against the archived pre-5D.3 release binary (`target/bench-5d21/bench_cpu_profile_5d21.exe`, `34 → 16` greedy, 4T):

| Dense Model | Mode | 5D.2.1 Decode (`tok/s`) | 5D.3 Decode (`tok/s`) | Delta | Exact Greedy Tokens | Status |
|---|---|---:|---:|---:|---|---|
| `smollm2-135m-f16` | Resident | `46.67` | `46.21` | `-0.99%` | **EXACT** | **PASS** |
| `smollm2-135m-q8_0` | Resident | `81.54`* | `84.04`* | **`+3.07%`** | **EXACT** | **PASS** *(5-pair interleaved A/B eliminated initial `-10.6%` sequential thermal drift)* |
| `smollm2-135m-q4_k_m` | Resident | `74.52` | `73.38` | `-1.53%` | **EXACT** | **PASS** |
| `smollm2-135m-q6_k` | Resident | `86.10` | `90.31` | `+4.89%` | **EXACT** | **PASS** |
| `smollm2-1.7b-q4_k_m` | Resident | `6.79`* | `6.95`* | **`+2.37%`** | **EXACT** | **PASS** *(5-pair interleaved A/B eliminated initial `-4.39%` sequential thermal drift)* |
| `dhir-2b-q4_k_m` | Resident | `5.73` | `5.80` | `+1.14%` | **EXACT** | **PASS** |
| `dhir-2b-q8_0` | Resident | `5.63` | `5.54` | `-1.67%` | **EXACT** | **PASS** |
| `dhir-2b-bf16` | Hybrid `1 GiB` | `0.185` | `0.180` | `-2.25%` | **EXACT** | **PASS** *(prefill `+10.81%`)* |

All 8 dense RIF SHA-256 hashes, greedy token sequences, peak working sets (`±0.8 MiB`), and resident throughput (`<= 3%` threshold) are preserved with zero MoE overhead on the dense hot path.

---

## 10. Safety, Failure Injection & Cross-Platform Verification (`results/workspace.json`, `results/failure_injection.json`)

- **Windows x64 MSVC (`rustc 1.100.1`)**:
  - `cargo fmt --all -- --check`: **PASS**
  - `cargo clippy -j 2 --offline --locked --workspace --all-targets -- -D warnings`: **PASS** (0 warnings)
  - `cargo test -j 2 --offline --locked --workspace --all-targets`: **`177` passed, `0` failed, `0` ignored** (including 9 new synthetic MoE conformance tests in `moe_conversion.rs`, `runtime_moe.rs`, `runtime_moe_residency.rs`).
  - `git diff --check`: **PASS** (exit code `0`).
- **Linux x64 GNU (Debian WSL, `rustc 1.100.1`)**:
  - `cargo fmt --all -- --check`: **PASS**
  - `cargo clippy -j 2 --offline --locked --workspace --all-targets -- -D warnings`: **PASS** (0 warnings)
  - `cargo test -j 2 --offline --locked --workspace --all-targets`: **`178` passed, `0` failed, `0` ignored** (+1 `#[cfg(unix)]` symlink test in `checkpoint_conversion.rs`).
- **Safety & compatibility invariants**:
  - `Cargo.lock`: **unchanged** (zero external runtime or numerical dependencies added).
  - `conformance/fixtures/`: **unchanged** (all RIF 1.1 golden fixtures untouched).
  - `weights/src/snapshot.rs` and `cpu-kernels/`: **unchanged** (**`0` new `unsafe` lines added** anywhere in the workspace).
  - Failure injection: mid-MoE transient expert I/O failure rolls back KV cache atomically and recovers bit-exact on retry; fatal truncated expert payload permanently invalidates the residency session; impossible `1 MiB` budget on real `Dhir-5B Q4_K_M` fails closed before weight loading (`exit code 1`, reporting minimum feasible budget `7,225,344 B`).

---

## 11. Remaining Limitations & Hardware Blockers

1. **Full Resident real-model MoE execution**: `BLOCKED: insufficient memory` on the `7.84 GiB` qualification host (`Q4_K_M` requires `~3.88 GiB` free physical RAM vs `3.10 GiB` available; `Q8_0` `5.04 GiB` and `BF16` `9.49 GiB` exceed host RAM). Requires a `>= 16 GiB` RAM host for full resident `Q4_K_M`/`Q8_0`/`BF16` qualification.
2. **Private-snapshot mapped mode (`--weight-residency mapped`)**: intentionally excluded from mandatory MoE qualification pending the separate safety review of the existing `unsafe` mapping block in `weights/src/snapshot.rs`.
3. **SSD-backed `Q8_0` / `BF16` throughput & long-context sweeps**: `Q8_0` (`5.42 GB`) and `BF16` (`10.20 GB`) ran against 7200 RPM HDD snapshots because `C:` NVMe had `< 8.5 GiB` free; NVMe storage with `>= 25 GiB` free is needed for SSD-rate streaming benchmarks and `512–2,048`-token `Q8_0`/`BF16` sweeps.
4. **Unsupported MoE variants (explicitly rejected)**: shared experts / shared-expert gating, router bias, sigmoid/no-aux-loss/top-k-before-softmax routing, mixed dense+MoE layer schedules (`first_k_dense_replace`), capacity-factor token dropping, and non-SwiGLU expert activations.
5. **Native Linux, ARM, and GPU performance**: Debian WSL verified compilation, Clippy, and tests only; native Linux x64, ARM64/NEON, and Vulkan MoE performance remain out of scope for this milestone.
