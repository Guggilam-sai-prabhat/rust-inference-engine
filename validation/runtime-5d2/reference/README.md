# Independent reference artifacts

The GGUF reference uses the pinned upstream binary reader and block decoder on the original source weights. A NumPy FP32 forward reads a tensor or vocabulary stripe at a time and evaluates causal grouped attention, head-local RMSNorm and split-half RoPE with the producer’s dimensions. It records SHA-256 and shape for captures at the embedding, layers 0/14/27, final RMSNorm and logits. Native captures use the same logical tensor positions.

The raw `.npy` and native `.f32` files stay under `target/`. See the [reproduction commands](../reproduce.md) and [results](../results/).
