# Reproduce the Milestone 2B conversion runs

From the workspace root, with Rust, curl, and a disk-backed scratch directory,
build the converter, the deterministic tiny Llama generator (using the
reference safetensors writer), and the standalone RIF verifier.

```sh
cargo build --locked --release -p engine-format --bin engine
cargo build --locked --release -p engine-conformance \
  --example make_conversion_fixture --example verify_rif_conversion

root=target/rif-conversion
mkdir -p "$root/smol" "$root/dhir" "$root/snapshots"
bin=target/release
"$bin/examples/make_conversion_fixture" "$root/tiny"

smol_rev=93efa2f097d58c2a74874c7e644dbc9b0cee75a2
dhir_rev=7cbe444cd1e45e25197cfa0f683b2cb575858169
smol=https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/$smol_rev
dhir=https://huggingface.co/zenteiq-ai/Dhir-2B/resolve/$dhir_rev

for f in config.json generation_config.json merges.txt model.safetensors \
  special_tokens_map.json tokenizer.json tokenizer_config.json vocab.json; do
  curl --fail --location --output "$root/smol/$f" "$smol/$f" || exit 1
done

for f in config.json generation_config.json model.safetensors.index.json \
  model-00001-of-00002.safetensors model-00002-of-00002.safetensors \
  tokenizer.json tokenizer_config.json chat_template.jinja; do
  curl --fail --location --output "$root/dhir/$f" "$dhir/$f" || exit 1
done

sha256sum "$root/smol/model.safetensors" "$root/dhir/"*.safetensors
```

Compare the results to the following SHA-256 digests before conversion.

| File | SHA-256 |
|---|---|
| SmolLM2 `model.safetensors` | `80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1` |
| Dhir `model-00001-of-00002.safetensors` | `1b843272d1eb7b045f4367c7e3fd029d49b820bcd4a5412dcc8967b5976879df` |
| Dhir `model-00002-of-00002.safetensors` | `0f1ae6e3397a2f39133bfdba01ad23ab2ba869cdeb3a9fc95f33ce1b15822957` |

```sh
convert_and_verify() {
  name=$1
  source=$2
  revision=$3
  "$bin/engine" convert --model "$root/$name" --output "$root/$name.rif" \
    --snapshot-dir "$root/snapshots" --source "$source" --source-revision "$revision" || return
  "$bin/examples/verify_rif_conversion" "$root/$name" "$root/$name.rif" "$root/snapshots"
}
convert_and_verify tiny org.rif.fixture tiny-v1
convert_and_verify smol HuggingFaceTB/SmolLM2-135M "$smol_rev"
convert_and_verify dhir zenteiq-ai/Dhir-2B "$dhir_rev"
```

On Windows use the corresponding `.exe` paths. Prefix the direct converter
invocation with `python validation/rif-conversion/measure_windows.py` to report
process wall time and the peak working-set counter. On Linux,
`/usr/bin/time -v` can report maximum resident set size. Time the release
binary directly to exclude compilation. Allow about 12.2 GB for the Dhir
source, snapshots, and output during conversion. Standalone verification
keeps the original source and published output while snapshotting both, so
it needs about 16.3 GB in total. Choose a new destination when repeating a
conversion.

The artifact comparison verifies the size and byte contents of every logical
tensor, including the resolved output embedding alias, and checks configuration
and auxiliary sections against the same checkpoint. See the
[conformance report](report.md) for measured results.
