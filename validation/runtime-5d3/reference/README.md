# Independent MoE Numerical Reference and Artifact Verifier

This directory provides two completely independent Python/NumPy tools for Runtime 5D.3 qualification (reusing zero Rust runtime or conversion code):

- `moe_reference.py`: Bounded-memory FP32 reference evaluator for official Dhir MoE checkpoints in both GGUF (`Q4_K_M`, `Q8_0` via the pinned upstream `gguf-py` reader and block decoder) and BF16 Safetensors (reading one tensor or active expert at a time directly from shards). Captures embeddings, attention intermediates, router logits/probabilities/selections/weights/margins across all 28 layers, active expert `gate`/`up`/`swiglu`/`down` activations, weighted MoE aggregation, layer outputs (layers 0, 14, 27), final RMSNorm, full vocabulary logits, and cached greedy next tokens.
- `verify_moe_rif.py`: Independent RIF 1.1 container and payload verifier for MoE checkpoints. Independently validates section CRC32s, alignment, architecture configuration, stacked `[E, rows, cols]` GGUF expert-axis coverage (disjoint, complete, finite packed scales), 100% byte-for-byte payload equality across all 1,263 canonical tensors, and sampled upstream block decode parity.

Raw `.npy` and native `.f32` reference captures stay under `target/runtime-5d3/` and are never committed.
