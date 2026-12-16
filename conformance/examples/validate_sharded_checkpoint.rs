//! Test-only publisher-index conformance and combined native load measurement.
//! cargo run --locked --release -p engine-conformance --example validate_sharded_checkpoint -- PATH/model.safetensors.index.json
#![forbid(unsafe_code)]

use engine_weights::MappedSafetensors;
use serde::de::{self, MapAccess, Visitor};
use serde::{Deserialize, Deserializer};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::io::Read;
use std::path::{Component, Path};
use std::time::Instant;

const MAX_INDEX_BYTES: u64 = 4 * 1024 * 1024;
const MAX_TENSORS: usize = 100_000;
const MAX_SHARDS: usize = 256;
const MAX_CHECKPOINT_BYTES: u64 = 16 * 1024 * 1024 * 1024;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct IndexMetadata {
    total_size: u64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PublisherIndex {
    metadata: IndexMetadata,
    #[serde(deserialize_with = "unique_weight_map")]
    weight_map: BTreeMap<String, String>,
}

fn unique_weight_map<'de, D: Deserializer<'de>>(
    d: D,
) -> Result<BTreeMap<String, String>, D::Error> {
    struct WeightMapVisitor;
    impl<'de> Visitor<'de> for WeightMapVisitor {
        type Value = BTreeMap<String, String>;
        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a bounded object mapping unique tensor names to shard names")
        }
        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
            let mut result = BTreeMap::new();
            while let Some(name) = map.next_key::<String>()? {
                if result.len() >= MAX_TENSORS || name.len() > 4096 {
                    return Err(de::Error::custom("publisher index tensor limit exceeded"));
                }
                if result.contains_key(&name) {
                    return Err(de::Error::custom("duplicate publisher tensor name"));
                }
                let shard = map.next_value::<String>()?;
                if shard.len() > 255 {
                    return Err(de::Error::custom("shard name too long"));
                }
                result.insert(name, shard);
            }
            Ok(result)
        }
    }
    d.deserialize_map(WeightMapVisitor)
}

fn peak_rss_kib() -> Option<u64> {
    std::fs::read_to_string("/proc/self/status")
        .ok()?
        .lines()
        .find(|line| line.starts_with("VmHWM:"))?
        .split_whitespace()
        .nth(1)?
        .parse()
        .ok()
}

fn shard_basename(shard: &str) -> bool {
    let p = Path::new(shard);
    let mut components = p.components();
    matches!(components.next(), Some(Component::Normal(_)))
        && components.next().is_none()
        && !shard.contains(['/', '\\'])
        && p.extension().is_some_and(|ext| ext == "safetensors")
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let input = args.next().ok_or("missing publisher index path")?;
    if args.next().is_some() {
        return Err("unexpected extra arguments".into());
    }
    let input = Path::new(&input);
    // Reference manifest is bounded too; never interpret code from the repo.
    if !input.metadata()?.is_file() {
        return Err("not a regular index file".into());
    }
    let file = std::fs::File::open(input)?;
    let mut bytes = Vec::new();
    file.take(MAX_INDEX_BYTES + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_INDEX_BYTES {
        return Err("publisher index is too large".into());
    }
    let start = Instant::now();
    let index: PublisherIndex = serde_json::from_slice(&bytes)?;
    if index.weight_map.is_empty() {
        return Err("empty publisher index".into());
    }
    if index.metadata.total_size > MAX_CHECKPOINT_BYTES {
        return Err("publisher checkpoint exceeds test-harness byte limit".into());
    }
    let shard_names: BTreeSet<_> = index.weight_map.values().cloned().collect();
    if shard_names.len() > MAX_SHARDS || !shard_names.iter().all(|s| shard_basename(s)) {
        return Err("invalid or excessive publisher shard names".into());
    }
    let dir = input.parent().ok_or("publisher index has no parent")?;
    let mut loaded = BTreeMap::new();
    let mut actual_names = BTreeMap::new();
    let mut total_size = 0u64;
    let mut dtype_counts = BTreeMap::new();
    let mut total_elements = 0usize;
    let mut file_bytes = 0u64;
    for shard in &shard_names {
        let path = dir.join(shard);
        let shard_file_len = path.metadata()?.len();
        file_bytes = file_bytes
            .checked_add(shard_file_len)
            .ok_or("checkpoint file size overflow")?;
        if file_bytes > MAX_CHECKPOINT_BYTES {
            return Err("checkpoint files exceed test-harness byte limit".into());
        }
        let checkpoint = MappedSafetensors::open_with_limits(
            &path,
            engine_weights::LoadLimits {
                max_file_bytes: shard_file_len,
                ..Default::default()
            },
            None,
        )?;
        let si = checkpoint.index();
        total_size = total_size
            .checked_add(si.data_len() as u64)
            .ok_or("total size overflow")?;
        for (name, info) in si.tensors() {
            if actual_names.insert(name.clone(), shard.clone()).is_some() {
                return Err(format!("duplicate tensor across shards: {name}").into());
            }
            *dtype_counts.entry(info.dtype().as_str()).or_insert(0usize) += 1;
            let elements = info
                .shape()
                .iter()
                .try_fold(1usize, |product, &dim| product.checked_mul(dim))
                .ok_or("element count overflow")?;
            total_elements = total_elements
                .checked_add(elements)
                .ok_or("aggregate element count overflow")?;
        }
        println!(
            "shard_loaded={shard} tensors={} payload_bytes={}",
            si.tensors().len(),
            si.data_len()
        );
        loaded.insert(shard.clone(), checkpoint);
    }
    if actual_names != index.weight_map {
        return Err("publisher weight_map and Rust indexes differ".into());
    }
    if total_size != index.metadata.total_size {
        return Err(format!(
            "publisher total_size {} differs from parsed payload size {total_size}",
            index.metadata.total_size
        )
        .into());
    }
    println!("shard_index_comparison=PASS");
    println!("simultaneously_loaded_shards={}", loaded.len());
    println!("verified_tensor_count={}", actual_names.len());
    println!("verified_element_count={total_elements}");
    println!("verified_payload_bytes={total_size}");
    println!("verified_dtype_counts={dtype_counts:?}");
    println!("combined_open_seconds={:.6}", start.elapsed().as_secs_f64());
    println!("combined_open_peak_rss_kib={:?}", peak_rss_kib());
    // Touch all mapped payload bytes while all shard mappings remain alive.
    let scan_start = Instant::now();
    let mut observed = 0usize;
    let mut sum = 0u64;
    for weights in loaded.values() {
        for name in weights.index().tensors().keys() {
            let view = weights.tensor(name).ok_or("missing native tensor")?;
            observed = observed
                .checked_add(view.bytes.len())
                .ok_or("observed count overflow")?;
            sum = view
                .bytes
                .iter()
                .fold(sum, |acc, &b| acc.wrapping_add(u64::from(b)));
        }
    }
    assert_eq!(observed as u64, total_size);
    println!(
        "combined_full_scan_seconds={:.6}",
        scan_start.elapsed().as_secs_f64()
    );
    println!("combined_scan_peak_rss_kib={:?}", peak_rss_kib());
    println!("combined_byte_sum={}", std::hint::black_box(sum));
    Ok(())
}
