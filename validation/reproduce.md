# Reproduce real-checkpoint validation

Use this workspace's unchanged milestone 1 importer and the additional
`conformance/examples/validate_checkpoint.rs` Rust validation harness.

The downloaded weights are **not** distributed in this archive. They are publicly
available from their original publishers. The listed revisions and SHA-256
checksums identify the exact files.

Run from the root of the extracted workspace (stable Rust and curl required):

```sh
mkdir -p checkpoint-test/snapshots
cd checkpoint-test
curl -fL -o pythia-14m.safetensors https://huggingface.co/EleutherAI/pythia-14m/resolve/94f7c35/model.safetensors
curl -fL -o smollm2-135m.safetensors https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/93efa2f/model.safetensors
curl -fL -o smollm2-360m.safetensors https://huggingface.co/HuggingFaceTB/SmolLM2-360M/resolve/ef821dc/model.safetensors
sha256sum -c ../validation/SHA256SUMS
cd ..
cargo build --locked --release -p engine-conformance --example validate_checkpoint
export TMPDIR="$PWD/checkpoint-test/snapshots"

# Exact comparisons of each tensor to upstream safetensors 0.8.0.
for file in checkpoint-test/*.safetensors; do
  cargo run --locked --release -p engine-conformance --example validate_checkpoint -- compare "$file"
done

# Separate native-only processes to avoid including the reference reader's
# heap allocations in the process RSS measurement.
for file in checkpoint-test/*.safetensors; do
  for run in 1 2 3; do
    cargo run --locked --release -p engine-conformance --example validate_checkpoint -- native "$file"
  done
done
```

The benchmark uses Linux `/proc/self/status` to measure process VmHWM. Choose a
disk-backed snapshot directory with adequate free space, not a RAM-backed tmpfs.
OS page cache is not measured by this process RSS metric. Open time includes
the validated copy into the private snapshot and acquiring the mmap, but is
not a durable disk fsync benchmark. Full scan touches every byte using a simple
byte sum; exact equality of all tensor payload bytes is independently checked
in comparison mode. Cache state is not controlled.
