# Dhir-2B milestone 1 real-checkpoint validation

Source: https://huggingface.co/zenteiq-ai/Dhir-2B
Pinned revision: `7cbe444cd1e45e25197cfa0f683b2cb575858169`.

The native engine files are unchanged from milestone 1. This archive adds a
test-only publisher-index conformance example. Its only new direct dependencies
are already-resolved serde and serde_json in engine-conformance's
dev-dependencies. These are not new dependencies in the engine's runtime graph.
No custom Python model code needs to be downloaded or executed.

From the root of the workspace, download the four public files. Use a
disk-backed location with at least ~9 GB of available storage for the
original files and private snapshots. The exact disk capacity required also
depends on other workspace files.

```sh
mkdir -p dhir-2b-test/snapshots
base=https://huggingface.co/zenteiq-ai/Dhir-2B/resolve/7cbe444cd1e45e25197cfa0f683b2cb575858169
for f in config.json model.safetensors.index.json model-00001-of-00002.safetensors model-00002-of-00002.safetensors; do
  curl --fail --location --output "dhir-2b-test/$f" "$base/$f"
done

cd dhir-2b-test
sha256sum -c ../validation/dhir-2b/SHA256SUMS
cd ..
export TMPDIR="$PWD/dhir-2b-test/snapshots"
cargo build --locked --release -p engine-conformance --example validate_checkpoint --example validate_sharded_checkpoint

# Upstream safetensors 0.8.0 reads the full bytes of each individual shard;
# native and reference metadata and payload slices must exactly match.
for file in dhir-2b-test/*.safetensors; do
  cargo run --locked --release -p engine-conformance --example validate_checkpoint -- compare "$file"
done

# Validate the publisher's index against both concurrently held native mappings,
# then read every byte through those mappings while both remain alive.
for i in 1 2 3; do
  cargo run --locked --release -p engine-conformance --example validate_sharded_checkpoint -- dhir-2b-test/model.safetensors.index.json
done

cargo test --locked --workspace --all-targets
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo fmt --all -- --check
```

The publisher index test is a conformance example, not a production sharded
model materializer. Dhir-specific decoder execution is not implemented. The
weight importer copies each file to a private unnamed file, then maps it
read-only; the two snapshots together require approximately 4.06 GB of extra
storage. Process peak RSS before touching the map excludes filesystem page
cache. Full scan touches every byte and verifies a deterministic byte sum; its
timing is not an inference-speed benchmark. Native-vs-reference payload equality
is separately checked for each shard. Cache conditions are not controlled;
open timings exclude download, compilation, and disk fsync.
