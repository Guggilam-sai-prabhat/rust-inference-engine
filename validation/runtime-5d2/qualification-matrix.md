# Runtime 5D.2 Qualification Matrix

Every `PASS` cites a real trained-model workload and evidence artifact on the pinned instruction-tuned checkpoints (`zenteiq-ai/Dhir-2B@7cbe444cd1e45e25197cfa0f683b2cb575858169` for BF16 and `zenteiq-ai/Dhir-2B-GGUF@66f5eeb5544cc4b08ade319b3b0f0878e1d88f00` for Q8_0 and Q4_K_M). Synthetic conformance is recorded separately in [workspace.json](results/workspace.json). The original dense BF16 runtime qualification remains `BLOCKED: insufficient memory` on the 7.84 GiB host.

| Feature | Dhir-2B BF16 | Dhir-2B Q8_0 | Dhir-2B Q4_K_M |
|---|---|---|---|
| Architecture admission | [PASS](../runtime-5d1/architecture-audit.md) | [PASS](results/admission.json) | [PASS](results/admission.json) |
| RIF conversion | [PASS](../runtime-5d1/results/conversion.json) | [PASS](results/conversion.json) | [PASS](results/conversion.json) |
| Complete tensor mapping | [PASS](../runtime-5d1/results/dhir-2b-inventory.json) | [PASS](results/tensor_verification.json) | [PASS](results/tensor_verification.json) |
| Exact payload verification | [PASS](../runtime-5d1/results/conversion.json) | [PASS](results/tensor_verification.json) | [PASS](results/tensor_verification.json) |
| Q/K layout verification | [PASS](../runtime-5d1/architecture-audit.md) | [PASS](results/tensor_verification.json) | [PASS](results/tensor_verification.json) |
| Tied weights | [PASS](../runtime-5d1/results/conversion.json) | [PASS](results/tensor_verification.json) | [PASS](results/tensor_verification.json) |
| Tokenizer encoding | [PASS](../runtime-5d1/results/tokenizer.json) | [PASS](results/tokenizer.json) | [PASS](results/tokenizer.json) |
| Tokenizer decoding | [PASS](../runtime-5d1/results/tokenizer.json) | [PASS](results/tokenizer.json) | [PASS](results/tokenizer.json) |
| Chat template | [PASS](../runtime-5d1/results/tokenizer.json) | [PASS](results/tokenizer.json) | [PASS](results/tokenizer.json) |
| Native scalar execution | BLOCKED: insufficient memory | [PASS](results/scalar_correctness.json) | [PASS](results/scalar_correctness.json) |
| Independent reference parity | BLOCKED: insufficient memory | [PASS](results/scalar_correctness.json) | [PASS](results/scalar_correctness.json) |
| Layerwise numerical parity | BLOCKED: insufficient memory | [PASS](results/layerwise_parity.json) | [PASS](results/layerwise_parity.json) |
| Native SIMD execution | BLOCKED: insufficient memory | [PASS](results/simd_correctness.json) | [PASS](results/simd_correctness.json) |
| Q/K RMSNorm | BLOCKED: insufficient memory | [PASS](results/layerwise_parity.json) | [PASS](results/layerwise_parity.json) |
| RoPE | BLOCKED: insufficient memory | [PASS](results/layerwise_parity.json) | [PASS](results/layerwise_parity.json) |
| Grouped-query attention | BLOCKED: insufficient memory | [PASS](results/layerwise_parity.json) | [PASS](results/layerwise_parity.json) |
| Cached execution | BLOCKED: insufficient memory | [PASS](results/kvcache.json) | [PASS](results/kvcache.json) |
| Uncached execution | BLOCKED: insufficient memory | [PASS](results/scalar_correctness.json) | [PASS](results/performance.json) |
| KV head-major layout | BLOCKED: insufficient memory | [PASS](results/kvcache.json) | [PASS](results/kvcache.json) |
| KV rollback | BLOCKED: insufficient memory | [PASS](results/kvcache.json) | [PASS](results/kvcache.json) |
| Tiled attention | BLOCKED: insufficient memory | [PASS](results/kvcache.json) | [PASS](results/attention.json) |
| Multithreaded execution | BLOCKED: insufficient memory | [PASS](results/thread_scaling.json) | [PASS](results/thread_scaling.json) |
| Grouped projections | BLOCKED: insufficient memory | [PASS](results/grouped_projections.json) | [PASS](results/grouped_projections.json) |
| Greedy generation | BLOCKED: insufficient memory | [PASS](results/generation.json) | [PASS](results/generation.json) |
| Stochastic generation | BLOCKED: insufficient memory | [PASS](results/generation.json) | [PASS](results/generation.json) |
| Streaming generation | BLOCKED: insufficient memory | [PASS](results/generation.json) | [PASS](results/generation.json) |
| Long-context execution | BLOCKED: insufficient memory | [PASS](results/context_scaling.json) *(through 2,048 tok)* | [PASS](results/context_scaling.json) *(through 4,096 tok)* |
| Throughput qualification | BLOCKED: insufficient memory | [PASS](results/performance.json) | [PASS](results/performance.json) |
| Memory stability | BLOCKED: insufficient memory | [PASS](results/memory_stability.json) | [PASS](results/memory_stability.json) |
