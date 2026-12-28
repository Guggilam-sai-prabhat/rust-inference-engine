# Real-model qualification matrix

The columns describe the pinned instruction-tuned checkpoints and their official GGUF families. PASS applies only to the operation and coverage described in the report. Synthetic attention results and SmolLM2 regressions are recorded independently.

| Feature | Dhir-2B dense | Dhir-2B quantized | Dhir-5B dense | Dhir-5B quantized |
|---|---|---|---|---|
| Source architecture compatibility | PASS | BLOCKED: incompatible quantized artifact | BLOCKED: unsupported architecture | BLOCKED: unsupported architecture |
| RIF conversion | PASS | BLOCKED: incompatible quantized artifact | BLOCKED: unsupported architecture | BLOCKED: unsupported architecture |
| Exact payload verification | PASS | BLOCKED: incompatible quantized artifact | BLOCKED: unsupported architecture | BLOCKED: unsupported architecture |
| Tokenizer encoding | PASS | BLOCKED: incompatible quantized artifact | BLOCKED: unsupported architecture | BLOCKED: unsupported architecture |
| Tokenizer decoding | PASS | BLOCKED: incompatible quantized artifact | BLOCKED: unsupported architecture | BLOCKED: unsupported architecture |
| Chat template | PASS | BLOCKED: incompatible quantized artifact | BLOCKED: unsupported architecture | BLOCKED: unsupported architecture |
| Scalar forward execution | BLOCKED: insufficient memory | BLOCKED: incompatible quantized artifact | BLOCKED: unsupported architecture | BLOCKED: unsupported architecture |
| Layerwise reference parity | BLOCKED: insufficient memory | BLOCKED: incompatible quantized artifact | BLOCKED: unsupported architecture | BLOCKED: unsupported architecture |
| SIMD forward execution | BLOCKED: insufficient memory | BLOCKED: incompatible quantized artifact | BLOCKED: unsupported architecture | BLOCKED: unsupported architecture |
| Q/K normalization | BLOCKED: insufficient memory | BLOCKED: incompatible quantized artifact | BLOCKED: unsupported architecture | BLOCKED: unsupported architecture |
| RoPE | BLOCKED: insufficient memory | BLOCKED: incompatible quantized artifact | BLOCKED: unsupported architecture | BLOCKED: unsupported architecture |
| GQA | BLOCKED: insufficient memory | BLOCKED: incompatible quantized artifact | BLOCKED: unsupported architecture | BLOCKED: unsupported architecture |
| Uncached execution | BLOCKED: insufficient memory | BLOCKED: incompatible quantized artifact | BLOCKED: unsupported architecture | BLOCKED: unsupported architecture |
| Cached execution | BLOCKED: insufficient memory | BLOCKED: incompatible quantized artifact | BLOCKED: unsupported architecture | BLOCKED: unsupported architecture |
| KV cache rollback | BLOCKED: insufficient memory | BLOCKED: incompatible quantized artifact | BLOCKED: unsupported architecture | BLOCKED: unsupported architecture |
| Head-major KV cache | BLOCKED: insufficient memory | BLOCKED: incompatible quantized artifact | BLOCKED: unsupported architecture | BLOCKED: unsupported architecture |
| Multithreaded execution | BLOCKED: insufficient memory | BLOCKED: incompatible quantized artifact | BLOCKED: unsupported architecture | BLOCKED: unsupported architecture |
| Grouped projections | BLOCKED: insufficient memory | BLOCKED: incompatible quantized artifact | BLOCKED: unsupported architecture | BLOCKED: unsupported architecture |
| SIMD attention | BLOCKED: insufficient memory | BLOCKED: incompatible quantized artifact | BLOCKED: unsupported architecture | BLOCKED: unsupported architecture |
| Tiled attention | BLOCKED: insufficient memory | BLOCKED: incompatible quantized artifact | BLOCKED: unsupported architecture | BLOCKED: unsupported architecture |
| Long-context inference | BLOCKED: insufficient memory | BLOCKED: incompatible quantized artifact | BLOCKED: unsupported architecture | BLOCKED: unsupported architecture |
| Greedy generation | BLOCKED: insufficient memory | BLOCKED: incompatible quantized artifact | BLOCKED: unsupported architecture | BLOCKED: unsupported architecture |
| Stochastic generation | BLOCKED: insufficient memory | BLOCKED: incompatible quantized artifact | BLOCKED: unsupported architecture | BLOCKED: unsupported architecture |
| Streaming generation | BLOCKED: insufficient memory | BLOCKED: incompatible quantized artifact | BLOCKED: unsupported architecture | BLOCKED: unsupported architecture |
| Model quality preservation | BLOCKED: insufficient memory | BLOCKED: incompatible quantized artifact | BLOCKED: unsupported architecture | BLOCKED: unsupported architecture |
| Throughput qualification | BLOCKED: insufficient memory | BLOCKED: incompatible quantized artifact | BLOCKED: unsupported architecture | BLOCKED: unsupported architecture |
| Memory stability | BLOCKED: insufficient memory | BLOCKED: incompatible quantized artifact | BLOCKED: unsupported architecture | BLOCKED: unsupported architecture |

The chat row covers the native role/content API. Structured tool declarations and calls are outside that interface. The exact same tokenizer, tokenizer configuration and standalone template bytes were confirmed on the pinned 5B source. Its model and GGUF bundle still require admission before a tokenizer test through a native 5B RIF is possible.
