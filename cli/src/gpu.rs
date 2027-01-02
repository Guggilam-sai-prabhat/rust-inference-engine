//! CLI subcommand implementations for device discovery, GPU inspection, and
//! native Vulkan compute self-test (`#![forbid(unsafe_code)]`).

use engine_backend_cpu::CpuCapabilities;
use std::io::{self, Write};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceBackendFilter {
    All,
    Cpu,
    Vulkan,
}

impl DeviceBackendFilter {
    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "all" => Some(Self::All),
            "cpu" => Some(Self::Cpu),
            "vulkan" | "vk" | "gpu" => Some(Self::Vulkan),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct DevicesOptions {
    pub backend: DeviceBackendFilter,
    pub allow_software_vulkan: bool,
    pub json: bool,
}

impl Default for DevicesOptions {
    fn default() -> Self {
        Self {
            backend: DeviceBackendFilter::All,
            allow_software_vulkan: false,
            json: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GpuInspectOptions {
    pub device: String,
    pub allow_software_vulkan: bool,
    pub validation: bool,
    pub json: bool,
}

impl Default for GpuInspectOptions {
    fn default() -> Self {
        Self {
            device: "auto".into(),
            allow_software_vulkan: false,
            validation: false,
            json: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuSelfTestSuite {
    Foundation,
    DenseOps,
}

impl GpuSelfTestSuite {
    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "foundation" | "6a" => Some(Self::Foundation),
            "dense-ops" | "dense_ops" | "dense" | "6b" => Some(Self::DenseOps),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GpuSelfTestOptions {
    pub device: String,
    pub suite: GpuSelfTestSuite,
    pub elements: u32,
    pub scale: f32,
    pub subgroup: bool,
    pub allow_software_vulkan: bool,
    pub validation: bool,
    pub json: bool,
}

impl Default for GpuSelfTestOptions {
    fn default() -> Self {
        Self {
            device: "auto".into(),
            suite: GpuSelfTestSuite::Foundation,
            elements: 65_536,
            scale: 1.5,
            subgroup: false,
            allow_software_vulkan: false,
            validation: false,
            json: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GpuBenchmarkOptions {
    pub device: String,
    pub operator: String,
    pub dtype: String,
    pub m: Option<usize>,
    pub n: Option<usize>,
    pub k: Option<usize>,
    pub iters: Option<usize>,
    pub subgroup: bool,
    pub allow_software_vulkan: bool,
    pub json: bool,
}

impl Default for GpuBenchmarkOptions {
    fn default() -> Self {
        Self {
            device: "auto".into(),
            operator: "matvec".into(),
            dtype: "f16".into(),
            m: None,
            n: None,
            k: None,
            iters: None,
            subgroup: false,
            allow_software_vulkan: false,
            json: false,
        }
    }
}

pub fn run_devices(opts: DevicesOptions) -> Result<(), Box<dyn std::error::Error>> {
    let cpu_caps = CpuCapabilities::detect();
    let cpu_json = serde_json::json!({
        "arch": format!("{}", cpu_caps.arch),
        "physical_cores": cpu_caps.physical_cores,
        "physical_cores_exact": cpu_caps.physical_cores_exact,
        "logical_threads": cpu_caps.logical_threads,
        "best_hardware_tier": format!("{}", cpu_caps.best_hardware_tier),
        "runtime_features": cpu_caps.runtime_feature_names(),
        "full_llm_inference_available": true
    });

    #[cfg(feature = "vulkan")]
    let vk_payload: Result<serde_json::Value, String> = if matches!(
        opts.backend,
        DeviceBackendFilter::All | DeviceBackendFilter::Vulkan
    ) {
        match engine_backend_vk::VkInstanceContext::new(
            &engine_backend_vk::VkValidationConfig::default(),
        ) {
            Ok(inst) => match inst.enumerate_devices() {
                Ok(devs) => {
                    let default_auto = engine_backend_vk::select_physical_device(
                        &devs,
                        &engine_backend_vk::VkDeviceSelector::Auto,
                        opts.allow_software_vulkan,
                    )
                    .ok();
                    let entries: Vec<serde_json::Value> = devs
                        .iter()
                        .map(|d| {
                            let eligible = engine_backend_vk::validate_selected_device(
                                d,
                                opts.allow_software_vulkan,
                            );
                            serde_json::json!({
                                "index": d.index,
                                "name": d.name,
                                "kind": d.kind.as_str(),
                                "vendor_id": format!("0x{:04x}", d.vendor_id),
                                "device_id": format!("0x{:04x}", d.device_id),
                                "api_version": d.api_version.to_string(),
                                "driver_name": d.driver_name,
                                "driver_info": d.driver_info,
                                "device_uuid": d.device_uuid_string,
                                "unified_memory_architecture": d.capabilities.unified_memory_architecture,
                                "total_device_local_heap_bytes": d.total_device_local_heap_bytes(),
                                "compute_queue_family": d.capabilities.selected_compute_queue_family,
                                "meets_vulkan_1_2_baseline": d.meets_compute_baseline(),
                                "eligible_with_current_policy": eligible.is_ok(),
                                "ineligible_reason": eligible.err().map(|e| e.to_string()),
                                "full_llm_inference_available": d.capabilities.engine_implemented.full_llm_inference,
                            })
                        })
                        .collect();
                    Ok(serde_json::json!({
                        "compiled": true,
                        "loader_available": true,
                        "loader_api_version": inst.loader_api_version().to_string(),
                        "validation_layer_available": engine_backend_vk::VkInstanceContext::is_validation_layer_available(),
                        "allow_software_vulkan": opts.allow_software_vulkan,
                        "default_selected_index": default_auto,
                        "devices": entries,
                    }))
                }
                Err(e) => Err(e.to_string()),
            },
            Err(e) => Err(e.to_string()),
        }
    } else {
        Ok(serde_json::json!({ "skipped": true }))
    };

    #[cfg(not(feature = "vulkan"))]
    let vk_payload: Result<serde_json::Value, String> = if matches!(
        opts.backend,
        DeviceBackendFilter::All | DeviceBackendFilter::Vulkan
    ) {
        Err("this engine binary was compiled CPU-only without the `vulkan` Cargo feature".into())
    } else {
        Ok(serde_json::json!({ "skipped": true }))
    };

    if opts.backend == DeviceBackendFilter::Vulkan {
        if let Err(err) = &vk_payload {
            return Err(format!("vulkan device discovery failed: {err}").into());
        }
    }

    let mut out = io::stdout().lock();
    if opts.json {
        let doc = match opts.backend {
            DeviceBackendFilter::Cpu => serde_json::json!({ "cpu": cpu_json }),
            DeviceBackendFilter::Vulkan => serde_json::json!({
                "vulkan": vk_payload.unwrap_or_else(|e| serde_json::json!({ "error": e }))
            }),
            DeviceBackendFilter::All => serde_json::json!({
                "cpu": cpu_json,
                "vulkan": match vk_payload {
                    Ok(v) => v,
                    Err(e) => serde_json::json!({
                        "compiled": cfg!(feature = "vulkan"),
                        "loader_available": false,
                        "error": e,
                        "devices": []
                    }),
                }
            }),
        };
        writeln!(out, "{}", serde_json::to_string_pretty(&doc)?)?;
        return Ok(());
    }

    if matches!(
        opts.backend,
        DeviceBackendFilter::All | DeviceBackendFilter::Cpu
    ) {
        writeln!(
            out,
            "CPU: arch={} physical_cores={} logical_threads={} best_tier={} features=[{}] llm_inference=supported",
            cpu_caps.arch,
            cpu_caps.physical_cores,
            cpu_caps.logical_threads,
            cpu_caps.best_hardware_tier,
            cpu_caps.runtime_feature_names().join(",")
        )?;
    }

    if matches!(
        opts.backend,
        DeviceBackendFilter::All | DeviceBackendFilter::Vulkan
    ) {
        match vk_payload {
            Ok(v) => {
                writeln!(
                    out,
                    "Vulkan: loader={} validation_layer={} default_device={:?}",
                    v["loader_api_version"].as_str().unwrap_or("unknown"),
                    v["validation_layer_available"].as_bool().unwrap_or(false),
                    v["default_selected_index"].as_u64()
                )?;
                if let Some(devs) = v["devices"].as_array() {
                    if devs.is_empty() {
                        writeln!(out, "  (no physical Vulkan devices enumerated)")?;
                    }
                    for d in devs {
                        let status = if d["eligible_with_current_policy"].as_bool().unwrap_or(false)
                        {
                            "eligible (dense tensor ops 6B; full LLM inference NOT YET IMPLEMENTED)"
                        } else {
                            d["ineligible_reason"].as_str().unwrap_or("ineligible")
                        };
                        writeln!(
                            out,
                            "  [{}] {} ({}) api={} driver={:?} vram={} MiB uma={} uuid={} -> {}",
                            d["index"].as_u64().unwrap_or(0),
                            d["name"].as_str().unwrap_or("?"),
                            d["kind"].as_str().unwrap_or("?"),
                            d["api_version"].as_str().unwrap_or("?"),
                            d["driver_info"].as_str().unwrap_or("?"),
                            d["total_device_local_heap_bytes"].as_u64().unwrap_or(0)
                                / (1024 * 1024),
                            d["unified_memory_architecture"].as_bool().unwrap_or(false),
                            d["device_uuid"].as_str().unwrap_or("none"),
                            status
                        )?;
                    }
                }
            }
            Err(err) => {
                writeln!(out, "Vulkan: unavailable ({err})")?;
            }
        }
    }
    Ok(())
}

#[cfg(feature = "vulkan")]
pub fn run_gpu_inspect(opts: GpuInspectOptions) -> Result<(), Box<dyn std::error::Error>> {
    use engine_backend_vk::{
        VkBackendConfig, VkDeviceContext, VkDeviceSelector, VkValidationConfig,
    };

    let selector = VkDeviceSelector::parse_str(&opts.device)?;
    let cfg = VkBackendConfig {
        device_selector: selector,
        allow_software_device: opts.allow_software_vulkan,
        validation: if opts.validation {
            VkValidationConfig::enabled_with_sync()
        } else {
            VkValidationConfig::default()
        },
        ..VkBackendConfig::default()
    };

    let ctx = VkDeviceContext::new(cfg)?;
    let report = ctx.inspect_report();
    let mut out = io::stdout().lock();
    if opts.json {
        writeln!(out, "{}", serde_json::to_string_pretty(&report)?)?;
        return Ok(());
    }

    writeln!(
        out,
        "GPU [{}]: {} ({})",
        report.device_index, report.device_name, report.device_kind
    )?;
    writeln!(
        out,
        "  API: device={} loader={} vendor={} device_id={} driver={:?} ({:?}) uuid={:?}",
        report.api_version,
        report.loader_api_version,
        report.vendor_id,
        report.device_id,
        report.driver_name,
        report.driver_info,
        report.device_uuid
    )?;
    writeln!(
        out,
        "  Queue: compute_family={} timestamps_enabled={} valid_bits={} period_ns={}",
        report.selected_compute_queue_family,
        report.timestamp_queries_enabled,
        report.timestamp_valid_bits,
        report.timestamp_period_ns
    )?;
    writeln!(
        out,
        "  Memory: uma={} non_coherent_host_visible={} memory_budget_ext={}",
        report.unified_memory_architecture,
        report.has_non_coherent_host_visible_memory,
        report.memory_budget_extension_supported
    )?;
    for h in &report.memory_heaps {
        writeln!(
            out,
            "    Heap[{}]: size={} MiB device_local={} advisory_budget={:?} advisory_usage={:?}",
            h.index,
            h.size_bytes / (1024 * 1024),
            h.device_local,
            h.advisory_budget_bytes,
            h.advisory_usage_bytes
        )?;
    }
    writeln!(
        out,
        "  Engine Budgets: device_local={} MiB host_visible={} MiB staging={} MiB in_flight={} MiB max_allocs={}",
        report.configured_engine_budgets.max_device_local_bytes / (1024 * 1024),
        report.configured_engine_budgets.max_host_visible_bytes / (1024 * 1024),
        report.configured_engine_budgets.max_staging_bytes / (1024 * 1024),
        report.configured_engine_budgets.max_in_flight_bytes / (1024 * 1024),
        report.configured_engine_budgets.max_allocation_count
    )?;
    writeln!(
        out,
        "  Hardware Supported (NOT necessarily enabled/implemented): fp16={} int8={} int16={} bf16={} storage16={} storage8={} int_dot={} subgroup_size={} timeline={} sync2={}",
        report.hardware_supported.shader_float16,
        report.hardware_supported.shader_int8,
        report.hardware_supported.shader_int16,
        report.hardware_supported.shader_bfloat16,
        report.hardware_supported.storage_buffer_16bit_access,
        report.hardware_supported.storage_buffer_8bit_access,
        report.hardware_supported.shader_integer_dot_product,
        report.hardware_supported.subgroup_size,
        report.hardware_supported.timeline_semaphore,
        report.hardware_supported.synchronization2
    )?;
    writeln!(
        out,
        "  Runtime Enabled: baseline_vk12={} timeline={} timestamps={} validation={} sync_validation={}",
        report.runtime_enabled.baseline_vulkan_1_2_compute,
        report.runtime_enabled.timeline_semaphore,
        report.runtime_enabled.timestamp_queries,
        report.validation_layers_enabled,
        report.synchronization_validation_enabled
    )?;
    writeln!(
        out,
        "  Engine Implemented: foundation_shaders=[vector_add,vector_scale,copy_bytes] dense_ops_f32_f16_bf16={} attention_gqa={} gpu_kv_cache={} quantized={} full_llm_inference={}",
        report.engine_implemented.dense_linear_f32
            && report.engine_implemented.dense_linear_f16
            && report.engine_implemented.dense_linear_bf16,
        report.engine_implemented.attention_gqa,
        report.engine_implemented.gpu_kv_cache,
        report.engine_implemented.quantized_linear,
        report.full_llm_inference_available
    )?;
    Ok(())
}

#[cfg(not(feature = "vulkan"))]
pub fn run_gpu_inspect(_opts: GpuInspectOptions) -> Result<(), Box<dyn std::error::Error>> {
    Err("`engine gpu inspect` requires a build with the `vulkan` Cargo feature enabled".into())
}

#[cfg(feature = "vulkan")]
pub fn run_gpu_self_test(opts: GpuSelfTestOptions) -> Result<(), Box<dyn std::error::Error>> {
    use engine_backend_vk::{
        VkBackend, VkBackendConfig, VkDeviceContext, VkDeviceSelector, VkSelfTestConfig,
        VkValidationConfig,
    };

    let selector = VkDeviceSelector::parse_str(&opts.device)?;
    let cfg = VkBackendConfig {
        device_selector: selector,
        allow_software_device: opts.allow_software_vulkan,
        enable_subgroup_ops_if_supported: opts.subgroup,
        validation: if opts.validation {
            VkValidationConfig::enabled_with_sync()
        } else {
            VkValidationConfig::default()
        },
        ..VkBackendConfig::default()
    };

    if opts.suite == GpuSelfTestSuite::DenseOps {
        let backend = VkBackend::try_new(cfg)?;
        let report = backend.run_dense_ops_self_test()?;
        let mut out = io::stdout().lock();
        if opts.json {
            writeln!(out, "{}", serde_json::to_string_pretty(&report)?)?;
            return Ok(());
        }
        writeln!(
            out,
            "Vulkan GPU Dense-Ops Self-Test: {} on [{}] {} ({}, Vulkan {}, driver={:?})",
            if report.passed { "PASS" } else { "FAIL" },
            report.device_index,
            report.device_name,
            report.device_kind,
            report.api_version,
            report.driver_info
        )?;
        writeln!(
            out,
            "  Numerical Policy: weights=[{}] activations={} accum={} shader_path={} subgroup_enabled={}",
            report.tested_weight_dtypes.join(","),
            report.activation_dtype,
            report.accumulation_dtype,
            report.shader_path,
            report.subgroup_matvec_enabled
        )?;
        writeln!(
            out,
            "  Parity: mlp_vocab_chain_max_abs={:.3e} qkv_rope_chain_max_abs={:.3e} non_finite={} readbacks={} readback_bytes={} no_intermediate_readback={}",
            report.chain_max_abs_error,
            report.rope_chain_max_abs_error,
            report.non_finite_count,
            report.host_readbacks_during_chain,
            report.host_readback_bytes_during_chain,
            report.no_intermediate_readback_proven
        )?;
        let gpu_ms = report
            .chain_gpu_ns
            .map(|ns| format!("{:.3} ms", ns as f64 / 1e6))
            .unwrap_or_else(|| "unavailable".into());
        writeln!(
            out,
            "  Execution: submissions={} dispatches={} barriers={} gpu={} wall={:.3} ms post_live={} B validation={} val_errors={} val_warnings={}",
            report.chain_submissions,
            report.chain_dispatches,
            report.chain_barriers,
            gpu_ms,
            report.chain_wall_ns as f64 / 1e6,
            report.memory_stats_post.live_allocation_bytes,
            report.validation_enabled,
            report.validation_errors,
            report.validation_warnings
        )?;
        return Ok(());
    }

    let ctx = VkDeviceContext::new(cfg)?;
    let test_cfg = VkSelfTestConfig {
        elements: opts.elements,
        scale: opts.scale,
        max_abs_tolerance: 1e-5,
    };
    let report = ctx.run_self_test(&test_cfg)?;
    let mut out = io::stdout().lock();
    if opts.json {
        writeln!(out, "{}", serde_json::to_string_pretty(&report)?)?;
        return Ok(());
    }

    writeln!(
        out,
        "Vulkan GPU Self-Test: {} on [{}] {} ({}, Vulkan {}, driver={:?})",
        if report.passed { "PASS" } else { "FAIL" },
        report.device_index,
        report.device_name,
        report.device_kind,
        report.api_version,
        report.driver_info
    )?;
    writeln!(
        out,
        "  Workload: elements={} scale={} dispatches={} barriers={} uploaded={} B downloaded={} B no_intermediate_readback={}",
        report.elements,
        report.scale,
        report.dispatches_executed,
        report.barriers_executed,
        report.uploaded_bytes,
        report.downloaded_bytes,
        report.no_intermediate_readback_proven
    )?;
    writeln!(
        out,
        "  Numerical: exact_matches={}/{} max_abs_err={:.3e} max_rel_err={:.3e} non_finite={}",
        report.numerical.exact_match_count,
        report.numerical.tested_elements,
        report.numerical.max_abs_error,
        report.numerical.max_rel_error,
        report.numerical.non_finite_count
    )?;
    let gpu_ms = report
        .compute_gpu_ns
        .map(|ns| format!("{:.3} ms", ns as f64 / 1e6))
        .unwrap_or_else(|| "unavailable".into());
    writeln!(
        out,
        "  Timings: upload={:.3} ms compute_rec={:.3} ms compute_submit={:.3} ms compute_wait={:.3} ms compute_gpu={} download={:.3} ms total={:.3} ms",
        report.upload_wall_ns as f64 / 1e6,
        report.compute_recording_ns as f64 / 1e6,
        report.compute_submission_ns as f64 / 1e6,
        report.compute_wait_ns as f64 / 1e6,
        gpu_ms,
        report.download_wall_ns as f64 / 1e6,
        report.total_wall_ns as f64 / 1e6
    )?;
    writeln!(
        out,
        "  Memory: peak_live={} B post_device_local={} B post_reusable_staging={} B post_in_flight={} B post_deferred={} B validation_enabled={} val_errors={} val_warnings={}",
        report.peak_live_allocation_bytes,
        report.post_device_local_bytes,
        report.post_reusable_staging_bytes,
        report.post_in_flight_bytes,
        report.post_deferred_release_bytes,
        report.validation_enabled,
        report.validation_errors,
        report.validation_warnings
    )?;
    Ok(())
}

#[cfg(not(feature = "vulkan"))]
pub fn run_gpu_self_test(_opts: GpuSelfTestOptions) -> Result<(), Box<dyn std::error::Error>> {
    Err("`engine gpu self-test` requires a build with the `vulkan` Cargo feature enabled".into())
}

#[cfg(feature = "vulkan")]
pub fn run_gpu_benchmark(opts: GpuBenchmarkOptions) -> Result<(), Box<dyn std::error::Error>> {
    use engine_backend_vk::{
        VkBackend, VkBackendConfig, VkBenchmarkOperator, VkDenseBenchmarkConfig, VkDeviceSelector,
    };
    use engine_format::DType;

    let operator = VkBenchmarkOperator::parse_str(&opts.operator).ok_or_else(|| {
        format!(
            "unsupported --operator {:?}; expected one of: matvec, matmul, rmsnorm, rope, swiglu, add, embedding, grouped, chain",
            opts.operator
        )
    })?;
    let dtype = match opts.dtype.trim().to_ascii_lowercase().as_str() {
        "f32" => DType::F32,
        "f16" => DType::F16,
        "bf16" => DType::BF16,
        other => {
            return Err(format!(
                "unsupported --dtype {other:?}; dense Vulkan benchmarks support f32, f16, bf16"
            )
            .into())
        }
    };

    let selector = VkDeviceSelector::parse_str(&opts.device)?;
    let cfg = VkBackendConfig {
        device_selector: selector,
        allow_software_device: opts.allow_software_vulkan,
        enable_subgroup_ops_if_supported: opts.subgroup,
        ..VkBackendConfig::default()
    };
    let backend = VkBackend::try_new(cfg)?;
    let mut bench_cfg = VkDenseBenchmarkConfig::default_for(operator, dtype);
    if let Some(m) = opts.m {
        bench_cfg.m = m;
    }
    if let Some(n) = opts.n {
        bench_cfg.n = n;
    }
    if let Some(k) = opts.k {
        bench_cfg.k = k;
    }
    if let Some(iters) = opts.iters {
        bench_cfg.measure_iters = iters;
    }

    let report = backend.run_dense_benchmark(&bench_cfg)?;
    let mut out = io::stdout().lock();
    if opts.json {
        writeln!(out, "{}", serde_json::to_string_pretty(&report)?)?;
        return Ok(());
    }

    let gpu_ms = report
        .median_gpu_ms
        .map(|v| format!("{v:.3} ms"))
        .unwrap_or_else(|| "unavailable".into());
    let gflops = report
        .effective_gflops
        .map(|v| format!("{v:.2} GFLOP/s"))
        .unwrap_or_else(|| "n/a".into());
    let bw = report
        .effective_weight_bandwidth_gb_s
        .map(|v| format!("{v:.2} GB/s"))
        .unwrap_or_else(|| "n/a".into());

    writeln!(
        out,
        "Vulkan GPU Benchmark [{}] on [{}] {} ({}, Vulkan {})",
        report.operator,
        report.device_index,
        report.device_name,
        report.device_kind,
        report.api_version
    )?;
    writeln!(
        out,
        "  Config: geometry=({}) weight={} act={} accum={} shader={} subgroup={}",
        report.geometry,
        report.weight_dtype,
        report.activation_dtype,
        report.accumulation_dtype,
        report.shader_implementation,
        report.subgroup_ops_enabled
    )?;
    writeln!(
        out,
        "  Latency: upload={:.3} ms cold_wall={:.3} ms median_wall={:.3} ms p95_wall={:.3} ms median_gpu={}",
        report.weight_upload_ms,
        report.cold_first_run_wall_ms,
        report.median_wall_ms,
        report.p95_wall_ms,
        gpu_ms
    )?;
    writeln!(
        out,
        "  Throughput: effective={} effective_bw={} subs/iter={:.2} dispatches/iter={:.2} readback={} B",
        gflops,
        bw,
        report.submissions_per_iter,
        report.dispatches_per_iter,
        report.readback_bytes_total
    )?;
    writeln!(
        out,
        "  Memory: weight_logical={} B weight_physical={} B peak_live={} B post_live={} B",
        report.unique_weight_logical_bytes,
        report.unique_weight_physical_bytes,
        report.peak_live_allocation_bytes,
        report.memory_stats_post.live_allocation_bytes
    )?;
    Ok(())
}

#[cfg(not(feature = "vulkan"))]
pub fn run_gpu_benchmark(_opts: GpuBenchmarkOptions) -> Result<(), Box<dyn std::error::Error>> {
    Err("`engine gpu benchmark` requires a build with the `vulkan` Cargo feature enabled".into())
}

/// Fail-closed entry point for `engine generate --backend vulkan`.
///
/// Validates Vulkan initialization and device selection, runs fail-closed
/// `DecoderPreflight` via `VkBackend`, and returns a clear diagnostic explaining
/// that full GPU LLM inference is not yet implemented (never silently falling back to CPU).
#[cfg(feature = "vulkan")]
pub fn run_generate_vulkan_fail_closed(
    model_path: &std::path::Path,
    options: &engine_format::checkpoint::Options,
    device_selector_str: &str,
    allow_software_vulkan: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    use engine_backend_vk::{VkBackend, VkBackendConfig, VkDeviceSelector};
    use engine_format::RifReader;
    use engine_models::{DecoderModel, WeightResidencyConfig};

    let selector = VkDeviceSelector::parse_str(device_selector_str)?;
    let cfg = VkBackendConfig {
        device_selector: selector,
        allow_software_device: allow_software_vulkan,
        ..VkBackendConfig::default()
    };
    let vk_backend = VkBackend::try_new(cfg)?;
    let info = vk_backend.context().device_info().clone();

    let reader =
        RifReader::open_with_limits(model_path, options.limits, options.snapshot_dir.as_deref())
            .map_err(|error| format!("{model_path:?}: {error}"))?;

    // Exercise real hardware-neutral DecoderPreflight against VkBackend's empty ExecutionCapabilities.
    let preflight_err = match DecoderModel::load_from_reader_with_residency(
        reader,
        &WeightResidencyConfig::resident(),
        vk_backend,
    ) {
        Ok(_) => {
            return Err(
                "unexpectedly admitted model on Runtime 6A Vulkan foundation backend".into(),
            )
        }
        Err(err) => err,
    };

    Err(format!(
        "Vulkan dense tensor operators (Runtime 6B) are available on device #{} ({:?}, {}, Vulkan {}), \
         but full GPU LLM model execution (GPU attention and GPU KV cache) is not yet implemented (scheduled for Runtime 6C). \
         Preflight failed closed as required ({preflight_err}). \
         Refusing silent CPU fallback; run with `--backend cpu` (the default) for full model generation, \
         or run `engine gpu self-test --device {} --suite dense-ops` to verify dense Vulkan operators.",
        info.index, info.name, info.kind, info.api_version, info.index
    )
    .into())
}

#[cfg(not(feature = "vulkan"))]
pub fn run_generate_vulkan_fail_closed(
    _model_path: &std::path::Path,
    _options: &engine_format::checkpoint::Options,
    _device_selector_str: &str,
    _allow_software_vulkan: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    Err(
        "requested `--backend vulkan`, but this engine binary was built CPU-only without the `vulkan` feature; refusing silent CPU fallback"
            .into(),
    )
}
