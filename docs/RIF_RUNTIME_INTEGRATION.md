# RIF runtime integration contract

The runtime opens a `RifReader` for RIF 1.1 from a file snapshot, bounded stream capture, or immutable byte slice. A reader is available only after full container validation. Keep that reader alive for setup and subsequent reads. A file-backed load uses a private snapshot of the artifact. Slice-backed access borrows caller-provided immutable storage. [RIF 1.1](RIF_FORMAT_SPEC_v1.1.md)

## Preflight

Use `AdmittedModel::admit(reader, &backend)` in the future runtime loader before preparing executable state. The admission code resolves `(architecture, configuration_version)` from normalized model metadata. It recognizes Llama revision 1, Dhir revision 1 and Llama revision 2. Unknown pairs fail at profile resolution. Both raw and packed tensors use the same RIF 1.1 container. Architecture revisions independently describe model semantics, and provenance documents import history. [Rust capability interface](../engine-format/src/runtime.rs)

Implement `BackendCapabilities` using the execution settings and compatibility rules of the selected backend.

1. `check_model` validates the normalized fields and semantics for the resolved revision. Check dimensions, attention head grouping, context and resource budgets, RoPE type and parameters, norm placement and epsilon, Q/K normalization, gated activation and biases. Resolve the complete canonical role set and expected shapes, reject missing or extra roles, and verify that semantic ties match the validated owner descriptors. Use the normalized configuration as authoritative and apply the revision's rules to any preserved parameters.
2. `check_tensor` receives each logical role with its owner and storage encoding. Check the actual operation for that role and its shape, dtype, layout and block geometry, including embedding lookup and output projection using the same owner. Reject a mix of encodings unless each use has a supported path. Include role-specific requirements such as native consumption or an explicitly selected, budgeted reference decode. Report the reason on failure.
3. Only after all checks pass does admission return the same reader for backend setup. Model-level failures carry the profile and reason. Tensor failures identify the role, encoding, dtype and reason. Admission is scoped to the backend and planning inputs used for the checks. Rerun admission when those inputs change. Backend setup can still fail due to allocation, device or I/O errors.

The capability trait is hardware-neutral. Its implementations own the architecture checks and execution limits. It provides no execution kernels or universal support declaration. The initial gate covers execution from token IDs. A text entry point must separately admit its tokenizer implementation and assets against the model vocabulary, special tokens and tokenization behavior before accepting text.

## Dense and encoded access

| Storage | Access contract |
|---|---|
| Raw | `TensorEncoding::Raw` describes little-endian, contiguous row-major values in the tensor's logical dtype. Consumers explicitly handle byte order, alignment and execution dtype. |
| Block | `TensorEncoding::Block` and its `BlockSpec` identify the canonical stored layout, block byte count and values per block. Logical dtype is F32. The final dimension is the row width and consists of whole blocks. A backend can consume packed rows or create its own derived buffers while retaining canonical storage. |
| Reference decode | `reference::decode_block` consumes one complete encoded block and an exactly sized caller-owned F32 slice. It supports bounded, explicitly budgeted decoding. It leaves the source bytes intact. |
| Alias | `shared_with` names the direct owner ID in the same index. The validated reader resolves byte access through the shared range. Allocate or cache canonical storage by owner ID and preserve each alias's independent logical operation. Borrowed bytes follow the slice lifetime. |

Use `tensor_bytes` with a slice-backed reader, `read_tensor` for an owned copy subject to the configured byte limit (64 MiB by default), or `copy_tensor` for bounded-memory transfer to a sink. Streaming write boundaries are byte boundaries. A block consumer should buffer a partial block until it has a complete one. `copy_section` transfers validated section bytes, including opaque tokenizer assets. Runtime assets require their own bounded parser and compatibility checks.
