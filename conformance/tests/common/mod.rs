//! Shared deterministic generators, numerical parity metrics, and physical GPU
//! discovery helpers for Runtime 6B Vulkan dense conformance suites.
#![forbid(unsafe_code)]
#![allow(dead_code)]

use engine_backend_vk::{
    VkBackend, VkBackendConfig, VkDeviceSelector, VkInstanceContext, VkValidationConfig,
};
use engine_tensor::DType;

/// Detailed numerical comparison between GPU output and independent CPU reference.
#[derive(Debug, Clone, Copy)]
pub struct ParityMetrics {
    pub count: usize,
    pub max_abs: f32,
    pub mean_abs: f64,
    pub max_rel: f32,
    pub rmse: f64,
    pub exact_match_count: usize,
    pub non_finite_count: usize,
    pub cosine_similarity: f64,
}

pub fn compare_f32(reference: &[f32], actual: &[f32]) -> ParityMetrics {
    assert_eq!(
        reference.len(),
        actual.len(),
        "length mismatch: ref={} vs actual={}",
        reference.len(),
        actual.len()
    );
    let mut max_abs = 0.0f32;
    let mut sum_abs = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut max_rel = 0.0f32;
    let mut exact = 0usize;
    let mut non_finite = 0usize;
    let mut dot = 0.0f64;
    let mut ref_norm2 = 0.0f64;
    let mut act_norm2 = 0.0f64;

    for (&r, &a) in reference.iter().zip(actual.iter()) {
        if !a.is_finite() {
            non_finite += 1;
            continue;
        }
        if r.to_bits() == a.to_bits() {
            exact += 1;
        }
        let abs_err = (a - r).abs();
        if abs_err > max_abs {
            max_abs = abs_err;
        }
        sum_abs += f64::from(abs_err);
        sum_sq += f64::from(abs_err) * f64::from(abs_err);
        let denom = r.abs().max(1e-6);
        let rel = abs_err / denom;
        if rel > max_rel {
            max_rel = rel;
        }
        dot += f64::from(r) * f64::from(a);
        ref_norm2 += f64::from(r) * f64::from(r);
        act_norm2 += f64::from(a) * f64::from(a);
    }

    let n = reference.len().max(1) as f64;
    let cos = if ref_norm2 > 0.0 && act_norm2 > 0.0 {
        dot / (ref_norm2.sqrt() * act_norm2.sqrt())
    } else if ref_norm2 == 0.0 && act_norm2 == 0.0 {
        1.0
    } else {
        0.0
    };

    ParityMetrics {
        count: reference.len(),
        max_abs,
        mean_abs: sum_abs / n,
        max_rel,
        rmse: (sum_sq / n).sqrt(),
        exact_match_count: exact,
        non_finite_count: non_finite,
        cosine_similarity: cos,
    }
}

pub fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

pub fn det_f32_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
    (0..len)
        .map(|_| {
            let u = ((splitmix64(&mut s) >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

pub fn det_positive_f32_vec(len: usize, seed: u64) -> Vec<f32> {
    det_f32_vec(len, seed, 0.25)
        .into_iter()
        .map(|v| 1.0 + v)
        .collect()
}

pub fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;
    if exp == 0xFF {
        return sign | 0x7C00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let unb = exp - 127 + 15;
    if unb >= 31 {
        return sign | 0x7C00;
    }
    if unb <= 0 {
        if unb < -10 {
            return sign;
        }
        let m = frac | 0x0080_0000;
        let shift = (14 - unb) as u32;
        return sign | ((m >> shift) as u16);
    }
    sign | ((unb as u16) << 10) | ((frac >> 13) as u16)
}

pub fn encode_dense_bytes(dtype: DType, values: &[f32]) -> Vec<u8> {
    match dtype {
        DType::F32 => {
            let mut out = Vec::with_capacity(values.len() * 4);
            for &v in values {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        }
        DType::F16 => {
            let mut out = Vec::with_capacity(values.len() * 2);
            for &v in values {
                out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
            }
            out
        }
        DType::BF16 => {
            let mut out = Vec::with_capacity(values.len() * 2);
            for &v in values {
                let b = (v.to_bits() >> 16) as u16;
                out.extend_from_slice(&b.to_le_bytes());
            }
            out
        }
        other => panic!("unsupported dense dtype {other}"),
    }
}

pub fn det_dense_weight_bytes(dtype: DType, len: usize, seed: u64, scale: f32) -> Vec<u8> {
    let vals = det_f32_vec(len, seed, scale);
    encode_dense_bytes(dtype, &vals)
}

pub fn det_dense_norm_bytes(dtype: DType, len: usize, seed: u64) -> Vec<u8> {
    let vals = det_positive_f32_vec(len, seed);
    encode_dense_bytes(dtype, &vals)
}

/// Enumerate all eligible physical Vulkan 1.2+ GPUs on the current host.
/// Panics (FAIL) if no physical GPU is available during an explicit hardware test run.
pub fn physical_gpu_indices() -> Vec<(usize, String)> {
    let instance = VkInstanceContext::new(&VkValidationConfig::default())
        .expect("physical Vulkan loader required for hardware qualification");
    let devices = instance
        .enumerate_devices()
        .expect("enumerate physical Vulkan devices");
    let found: Vec<(usize, String)> = devices
        .into_iter()
        .filter(|d| d.kind.is_physical_gpu() && d.meets_compute_baseline())
        .map(|d| (d.index, d.name))
        .collect();
    assert!(
        !found.is_empty(),
        "BLOCKED/FAIL: explicit physical GPU qualification requested, but zero Vulkan 1.2+ physical GPUs were found"
    );
    found
}

/// Create a [`VkBackend`] on `device_idx`, enabling Khronos Validation + Synchronization
/// Validation whenever installed on the host.
pub fn create_validated_vk_backend(device_idx: usize, enable_subgroup: bool) -> VkBackend {
    let mut cfg = VkBackendConfig::default()
        .with_device(VkDeviceSelector::Index(device_idx))
        .with_subgroup_ops(enable_subgroup);
    if VkInstanceContext::is_validation_layer_available() {
        cfg.validation = VkValidationConfig::enabled_with_sync();
    }
    VkBackend::try_new(cfg).expect("initialize physical VkBackend")
}

/// Assert zero Khronos Validation errors and zero live allocations after teardown.
pub fn assert_clean_teardown(backend: &VkBackend) {
    backend.reclaim_idle_memory();
    let stats = backend.context().memory_stats();
    assert_eq!(
        stats.live_allocation_bytes,
        0,
        "expected 0 live allocation bytes after teardown on {}",
        backend.context().device_info().name
    );
    assert_eq!(stats.recorded_unsubmitted_bytes, 0);
    assert_eq!(stats.in_flight_bytes, 0);
    if backend.context().enabled_features().validation_layers {
        backend
            .context()
            .check_validation_errors()
            .expect("zero Khronos Validation / Sync Validation errors");
    }
}
