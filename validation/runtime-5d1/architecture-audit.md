# Dhir checkpoint architecture audit

The dense source profiles were audited from the Dhir-2B local checkpoint and the pinned Dhir-5B configuration, shard index and model source. The latter files were retrieved as data and inspected without executing publisher Python. The [manifest](model-manifest.json) records revisions, digests, shard sizes and which bytes were checked locally.

| Feature | Dhir-2B | Dhir-5B-A1.7B | Current runtime and qualification result |
|---|---|---|---|
| HF type and model class | `dhir`, `DhirForCausalLM` | `dhir_moe`, `DhirMoeForCausalLM` | `org.rif.dhir` configuration revision 1 admits 2B. CLI rejects the exact 5B class and type before weight loading. |
| Vocabulary, width, layers | 131,072 / 2,048 / 28 | 131,072 / 2,560 / 28 | Existing kernels support these dimensions. The 5B profile itself is unsupported. |
| Q heads / KV heads / head dimension | 16 / 8 / 128 | 20 / 5 / 128 | Causal GQA with group sizes 2 and 4 and scale `1/sqrt(128)` in publisher code. |
| Attention and KV ordering | Q/K linear → per-head RMSNorm → split-half RoPE → attention; cache stores rotated K and projected V | Same ordering in the pinned MoE code | Matches the dense Dhir decoder by code inspection. Actual native activation and logical KV comparisons remain open. |
| Normalization | Pre-sublayer RMSNorm, final RMSNorm, ε `1e-6` | Same, ε `1e-6` | Supported for dense Dhir. |
| RoPE and context | θ `1e6`, plain split-half, 16,384 | θ `1e7`, plain split-half, 16,384 | Plain variable-base RoPE is supported. No scaling or sliding window is declared by either pinned config. |
| Attention / FFN projections | Bias-free, attention dropout `0.0` | Bias-free, attention dropout `0.0` | Supported by dense Dhir operators. |
| Feed-forward | One dense SwiGLU with width 8,192 | 12 routed SwiGLU experts per layer, width 1,536 each, top 2, no shared experts | Existing `DhirV1` expects one gate/up/down triplet per layer. MoE needs router weights, expert roles and sparse execution. |
| Router semantics | N/A | Bias-free router, FP32 softmax over all experts, top-2 selection, renormalization, weighted accumulation | No native model operator or configuration for this block. The shard index contains separate `mlp.gate.weight` and `mlp.experts.*` tensors. |
| Embeddings and output | Tied | Untied, separate `lm_head.weight` in shard index | Native storage can express both; published 2B RIF uses an alias. |
| Special tokens | BOS `2`, EOS `[1,12]`, PAD `0`; tokenizer UNK unset | Same | Dense Dhir tokenizer and sampler support these IDs. |
| Publisher generation settings | Sampling on, temperature `0.36`, top-p `0.93`, top-k `40`, min-p `0`, repetition penalty `1.026` | Sampling on, temperature `0.27`, top-p `0.98`, min-p `0.06`, repetition penalty `1.025`, no explicit top-k | Rust exposes temperature, top-k/p and repetition penalty. Positive min-p is outside the current sampler. Record actual settings in parity tests. |
| Chat template | Dhir v5 `nothink`; tools, tool calls and responses supported by publisher template | Same template | Native string role/content API can render ordinary chat and text tool responses. Structured tools, assistant tool calls, multipart content and FIM fields are outside its API. |

Official Q4_K_M GGUF metadata reports `general.architecture=dhir` for 2B and `dhirmoe` for 5B. The RIF GGUF adapter admits only supported `llama` geometry and tensor conventions. A supported Dhir GGUF pathway must describe Q/K RMSNorm, tensor mappings and the producer’s actual RoPE row convention. 5B also needs MoE validation and execution before packed forward parity is meaningful. File metadata and compatibility were checked without relabeling either file. [Publisher dense Dhir-2B](https://huggingface.co/zenteiq-ai/Dhir-2B/tree/7cbe444cd1e45e25197cfa0f683b2cb575858169) · [Publisher Dhir-5B-A1.7B](https://huggingface.co/zenteiq-ai/Dhir-5B-A1.7B/tree/b2e70cd2c335dd9758983992fcc734574dba866e) · [GGUF import compatibility](../../docs/RIF_CONVERSION_COMPATIBILITY.md)

## Prior evidence and qualification gaps

| Evidence | Coverage | Gap for this milestone |
|---|---|---|
| [Milestone 1](../dhir-2b/report.md), [RIF conversion](../rif-conversion/report.md), [RIF consolidation](../rif-consolidation/report.md) | Publisher-trained 2B shards, indexed import, exact BF16 bytes, tie, and auxiliary files. | Current release verification and fresh conversion are recorded separately. 5B has only a metadata audit and admission rejection. |
| [Runtime 1](../runtime-1/report.md) and [Runtime 2](../runtime-2/report.md) | Synthetic Dhir forward/generation and real 2B tokenizer comparison on 17 prompts and 3 chats. | Native scalar and official-reference activation parity on the trained weights, larger multilingual corpus and structured chat. |
| [Runtime 3](../runtime-3/report.md) and [Runtime 4](../runtime-4/report.md) | Synthetic Dhir cache, context and rollback cases and mixed packed execution. Real packed parity uses SmolLM2. | Trained Dhir cache payloads and stepwise logits. Both official Dhir GGUF families require importer work. |
| [Runtime 5A](../runtime-5a/report.md), [5B](../runtime-5b/report.md), [5C](../runtime-5c/report.md), [5D](../runtime-5d/report.md) | Real SmolLM2 profiling and SIMD/threading experiments; synthetic Dhir dense and mixed packed model tests for SIMD, grouped projections, two cache layouts and standard/tiled attention. | Real Dhir full-model error, layout and attention comparisons, projection synchronization, steady-state resource use and Dhir-specific thread scaling. |
| [GGUF qualification](../gguf-conversion/qualification.md) | Real Llama-compatible GGUF and independent packed-weight checks. | Dhir-specific GGUF metadata, projection conventions and official packed-weight reference parity are separate compatibility work. |

Disk-backed conversion and tokenizer checks fit this host. Dense 2B resident execution and the official FP32 reference need more available RAM. 5B execution needs a separate MoE admission and execution profile, plus more RAM for BF16 weights than this host has installed. Long contexts and FP32 reference loads increase those requirements independently of the model’s activated parameter count.
