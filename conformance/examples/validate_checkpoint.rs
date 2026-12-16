//! Real-checkpoint validation for milestone 1. Run in separate processes:
//! cargo run --locked --release -p engine-conformance --example validate_checkpoint -- compare PATH
//! cargo run --locked --release -p engine-conformance --example validate_checkpoint -- native PATH
#![forbid(unsafe_code)]
use engine_weights::MappedSafetensors;
use safetensors::SafeTensors;
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

fn peak_rss_kib() -> Option<u64> {
    // Linux-only metric; optional elsewhere. Reflects process RSS, not page cache.
    std::fs::read_to_string("/proc/self/status")
        .ok()?
        .lines()
        .find(|line| line.starts_with("VmHWM:"))?
        .split_whitespace()
        .nth(1)?
        .parse()
        .ok()
}

fn native(path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let start = Instant::now();
    let native = MappedSafetensors::open(path)?;
    let elapsed = start.elapsed().as_secs_f64();
    println!("native_open_seconds={elapsed:.6}");
    println!("native_open_peak_rss_kib={:?}", peak_rss_kib());
    println!("file_bytes={}", std::fs::metadata(path)?.len());
    println!("tensor_count={}", native.index().tensors().len());
    println!("payload_bytes={}", native.index().data_len());
    // Touch every byte to make the mmap working set visible. This is a read
    // pass, not an inference benchmark or cryptographic hash.
    let mut sum: u64 = 0;
    let mut observed_bytes = 0usize;
    let scan_start = Instant::now();
    for name in native.index().tensors().keys() {
        let view = native.tensor(name).ok_or("missing native tensor")?;
        observed_bytes = observed_bytes
            .checked_add(view.bytes.len())
            .ok_or("byte count overflow")?;
        sum = view
            .bytes
            .iter()
            .fold(sum, |acc, &b| acc.wrapping_add(u64::from(b)));
    }
    assert_eq!(observed_bytes, native.index().data_len());
    println!(
        "native_full_scan_seconds={:.6}",
        scan_start.elapsed().as_secs_f64()
    );
    println!("native_scan_peak_rss_kib={:?}", peak_rss_kib());
    println!("native_byte_sum={}", std::hint::black_box(sum));
    Ok(())
}

fn compare(path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let compare_start = Instant::now();
    let native = MappedSafetensors::open(path)?;
    let bytes = std::fs::read(path)?;
    let (header_len, reference_metadata) = SafeTensors::read_metadata(&bytes)?;
    let reference = SafeTensors::deserialize(&bytes)?;
    assert_eq!(native.index().tensors().len(), reference.names().len());
    assert_eq!(native.index().data_start(), header_len + 8);
    assert_eq!(native.index().data_len(), reference_metadata.data_len());
    let expected_metadata: BTreeMap<String, String> = reference_metadata
        .metadata()
        .as_ref()
        .map(|m| m.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
        .unwrap_or_default();
    assert_eq!(native.index().metadata(), &expected_metadata);
    let mut total_bytes = 0usize;
    let mut dtype_counts = BTreeMap::<String, usize>::new();
    for name in reference.names() {
        let reference_tensor = reference.tensor(name)?;
        let reference_info = reference_metadata
            .info(name)
            .ok_or("missing reference info")?;
        let native_tensor = native.tensor(name).ok_or("missing native tensor")?;
        assert_eq!(
            native_tensor.info.dtype().as_str(),
            format!("{:?}", reference_tensor.dtype()),
            "{name}: dtype"
        );
        assert_eq!(
            native_tensor.info.shape(),
            reference_tensor.shape(),
            "{name}: shape"
        );
        assert_eq!(
            native_tensor.info.data_offsets(),
            reference_info.data_offsets.0..reference_info.data_offsets.1,
            "{name}: offsets"
        );
        assert_eq!(
            native_tensor.info.byte_len(),
            reference_tensor.data().len(),
            "{name}: size"
        );
        // Exact comparison of every byte, stronger than matching aggregate checksums.
        assert!(
            native_tensor.bytes == reference_tensor.data(),
            "{name}: payload"
        );
        total_bytes = total_bytes
            .checked_add(native_tensor.bytes.len())
            .ok_or("total overflow")?;
        *dtype_counts
            .entry(native_tensor.info.dtype().as_str().to_string())
            .or_default() += 1;
    }
    assert_eq!(native.index().data_len(), total_bytes);
    println!("comparison=PASS");
    println!("reference_version=0.8.0");
    println!("verified_tensors={}", reference.names().len());
    println!("verified_payload_bytes={total_bytes}");
    println!("verified_dtype_counts={dtype_counts:?}");
    println!("names_shapes_dtypes_offsets_metadata_and_payload=EXACT_MATCH");
    println!(
        "comparison_seconds={:.6}",
        compare_start.elapsed().as_secs_f64()
    );
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let mode = args.next().ok_or("missing mode: compare or native")?;
    let path = args.next().ok_or("missing checkpoint path")?;
    if args.next().is_some() {
        return Err("unexpected extra argument".into());
    }
    let path = Path::new(&path);
    match mode.to_str() {
        Some("native") => native(path),
        Some("compare") => compare(path),
        _ => Err("unknown mode: use compare or native".into()),
    }
}
