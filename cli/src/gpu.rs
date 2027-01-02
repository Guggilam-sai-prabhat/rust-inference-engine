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
                            if d["full_llm_inference_available"].as_bool().unwrap_or(false) {
                                "eligible (native dense LLM inference 6C; packed quantized & MoE not yet implemented)"
                            } else {
                                "eligible (dense tensor ops 6B; full LLM inference NOT YET IMPLEMENTED)"
                            }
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
            "unsupported --operator {:?}; expected one of: matvec, matmul, rmsnorm, rope, swiglu, add, embedding, grouped, chain, attention-decode, attention-prefill",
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

/// Full native Vulkan dense LLM generation request forwarded from `cli/src/main.rs`.
#[cfg_attr(not(feature = "vulkan"), allow(dead_code))]
#[derive(Debug, Clone)]
pub struct VulkanGenerateRequest {
    pub model_path: std::path::PathBuf,
    pub options: engine_format::checkpoint::Options,
    pub device: String,
    pub allow_software_vulkan: bool,
    pub gpu_memory_budget: Option<u64>,
    pub max_kv_cache_bytes: Option<u64>,
    pub max_context: Option<usize>,
    pub weight_residency: engine_models::WeightResidencyPolicy,
    pub max_weight_bytes: Option<u64>,
    pub vulkan_validation: bool,
    pub vulkan_subgroup: bool,
    pub prompt: String,
    pub system: Option<String>,
    pub chat: bool,
    pub force_bos: Option<bool>,
    pub max_new_tokens: usize,
    pub uncached: bool,
    pub temperature: f32,
    pub top_k: Option<usize>,
    pub top_p: f32,
    pub repetition_penalty: f32,
    pub seed: u64,
    pub stop_sequences: Vec<String>,
    pub ignore_eos: bool,
    pub show_special_tokens: bool,
    pub stream: bool,
}

/// Native Vulkan dense LLM generation entry point (`engine generate --backend vulkan`).
///
/// Never silently falls back to CPU. Admits qualified dense models (`F32`/`F16`/`BF16`),
/// enforces conservative GPU memory preflight, executes through the shared hardware-neutral
/// `DecoderModel<VkBackend>`, and emits comprehensive GPU diagnostics on `stderr`.
#[cfg(feature = "vulkan")]
pub fn run_generate_vulkan(req: VulkanGenerateRequest) -> Result<(), Box<dyn std::error::Error>> {
    use engine_backend_vk::{
        VkBackend, VkBackendConfig, VkDeviceSelector, VkMemoryBudgetConfig, VkValidationConfig,
    };
    use engine_format::runtime::AdmittedModel;
    use engine_format::RifReader;
    use engine_models::{
        generate_streaming, generate_streaming_with_cache, DecoderConfig, DecoderModel,
        DecoderPreflight, ExecutionPlan, GenerationConfig, GenerationExecutionMode, KvCacheConfig,
        PromptInput, WeightResidencyConfig, WeightResidencyPolicy,
    };
    use engine_sampler::{SamplingConfig, StopConfig};
    use engine_tokenizer::{ChatMessage, Tokenizer};
    use std::time::Instant;

    let selector = VkDeviceSelector::parse_str(&req.device)?;
    let mut mem_budget = VkMemoryBudgetConfig::default();
    if let Some(dl_bytes) = req.gpu_memory_budget {
        mem_budget.max_device_local_bytes = dl_bytes;
        if mem_budget.slab_size_bytes > dl_bytes {
            mem_budget.slab_size_bytes = dl_bytes.max(4096);
        }
    }
    let mut cfg = VkBackendConfig {
        device_selector: selector,
        allow_software_device: req.allow_software_vulkan,
        memory_budget: mem_budget,
        enable_subgroup_ops_if_supported: req.vulkan_subgroup,
        validation: if req.vulkan_validation {
            VkValidationConfig::enabled_with_sync()
        } else {
            VkValidationConfig::default()
        },
        ..VkBackendConfig::default()
    };
    if let Some(kv_bytes) = req.max_kv_cache_bytes {
        cfg.max_kv_cache_bytes = kv_bytes;
    }
    if let Some(ctx_len) = req.max_context {
        cfg.max_context_len = cfg.max_context_len.max(ctx_len);
    }

    let t_init = Instant::now();
    let vk_backend = VkBackend::try_new(cfg)?;
    let vk_init_s = t_init.elapsed().as_secs_f64();
    let info = vk_backend.context().device_info().clone();

    let t_load = Instant::now();
    let mut reader = RifReader::open_with_limits(
        &req.model_path,
        req.options.limits,
        req.options.snapshot_dir.as_deref(),
    )
    .map_err(|error| format!("{:?}: {error}", req.model_path))?;
    let load_s = t_load.elapsed().as_secs_f64();

    let t_prep = Instant::now();
    let t_tok = Instant::now();
    let tokenizer = Tokenizer::from_rif(&mut reader)?;
    let tok_prep_s = t_tok.elapsed().as_secs_f64();

    let mut residency_cfg = match req.weight_residency {
        WeightResidencyPolicy::Resident => WeightResidencyConfig::resident(),
        WeightResidencyPolicy::Mapped => WeightResidencyConfig::mapped(),
        WeightResidencyPolicy::Streaming => {
            WeightResidencyConfig::streaming(req.max_weight_bytes.unwrap_or(u64::MAX))
        }
        WeightResidencyPolicy::Hybrid => {
            WeightResidencyConfig::hybrid(req.max_weight_bytes.unwrap_or(u64::MAX))
        }
    };
    if let Some(w_budget) = req.max_weight_bytes {
        residency_cfg = residency_cfg.with_budget(w_budget);
    }

    // 1. Hardware-neutral preflight (architecture, dtypes, head_dim, MoE/quantized/residency fail-closed).
    let t_admit = Instant::now();
    let vk_caps = vk_backend.execution_capabilities();
    let preflight = DecoderPreflight::with_residency(vk_caps, residency_cfg.clone());
    let admitted = AdmittedModel::admit(reader, &preflight).map_err(|err| {
        format!(
            "Vulkan model admission rejected {:?} on device #{} ({:?}, Vulkan {}): {err}. \
             Refusing silent CPU fallback; use `--backend cpu` for models not yet supported on Vulkan.",
            req.model_path, info.index, info.name, info.api_version
        )
    })?;
    let (profile, reader) = admitted.into_parts();
    let admit_s = t_admit.elapsed().as_secs_f64();

    // 2. Conservative GPU peak-memory preflight (unique weights + padding + backing + KV + activations + scratch).
    let dec_cfg = DecoderConfig::from_index(profile, reader.index())
        .map_err(|e| format!("failed decoding model config: {e}"))?;
    let plan = ExecutionPlan::from_index(reader.index(), &dec_cfg)
        .map_err(|e| format!("failed building execution plan: {e}"))?;
    let est_ctx_tokens = req
        .max_context
        .unwrap_or(dec_cfg.max_position_embeddings.min(2048))
        .min(dec_cfg.max_position_embeddings);
    let max_kv_for_est = vk_caps.max_kv_cache_bytes;
    let est_kv_bytes = if req.uncached {
        0
    } else {
        let spec_bytes = (dec_cfg.layer_count as u64)
            .saturating_mul(dec_cfg.kv_heads as u64)
            .saturating_mul(dec_cfg.head_dim as u64)
            .saturating_mul(est_ctx_tokens.min(256) as u64)
            .saturating_mul(8);
        spec_bytes.min(max_kv_for_est)
    };
    let mem_est = vk_backend.estimate_dense_model_memory(
        plan.total_unique_weight_bytes,
        plan.owners.len(),
        dec_cfg.layer_count,
        dec_cfg.hidden_size,
        dec_cfg.intermediate_size,
        dec_cfg.vocab_size,
        dec_cfg.kv_heads,
        dec_cfg.head_dim,
        if req.uncached {
            0
        } else {
            est_ctx_tokens.min(256)
        },
        est_ctx_tokens.min(256),
    );
    if !mem_est.fits_configured_budget {
        return Err(format!(
            "RESOURCE BLOCKED on Vulkan device #{} ({:?}, uma={}): dense model unique weights={} MiB, \
             estimated peak GPU memory={} MiB (weights+pad={} MiB, backing_overhead={} MiB, kv~{} MiB, \
             activations={} MiB, in_flight={} MiB), configured GPU device budget={} MiB \
             (weight_budget={} MiB), physical device_local heap={} MiB (advisory_budget={:?}). \
             Refusing silent CPU fallback; adjust `--gpu-memory-budget` / `--max-context` if VRAM permits or run with `--backend cpu`.",
            info.index,
            info.name,
            mem_est.is_uma,
            mem_est.unique_resident_weight_logical_bytes / (1024 * 1024),
            mem_est.estimated_peak_device_bytes / (1024 * 1024),
            (mem_est.unique_resident_weight_logical_bytes + mem_est.weight_padding_bytes)
                / (1024 * 1024),
            mem_est.allocator_backing_overhead_bytes / (1024 * 1024),
            est_kv_bytes / (1024 * 1024),
            mem_est.peak_activation_bytes / (1024 * 1024),
            mem_est.in_flight_retention_bytes / (1024 * 1024),
            mem_est.configured_device_budget_bytes / (1024 * 1024),
            mem_est.configured_weight_budget_bytes / (1024 * 1024),
            mem_est.device_local_heap_bytes / (1024 * 1024),
            mem_est
                .advisory_driver_budget_bytes
                .map(|b| format!("{} MiB", b / (1024 * 1024))),
        )
        .into());
    }

    // 3. Upload resident dense weights onto GPU via shared DecoderModel<VkBackend>.
    let t_weights = Instant::now();
    let model = DecoderModel::load_from_reader_with_residency(reader, &residency_cfg, vk_backend)?;
    let weight_prep_s = t_weights.elapsed().as_secs_f64();
    let prep_s = t_prep.elapsed().as_secs_f64();

    let prompt_input = if req.chat {
        let mut messages = Vec::new();
        if let Some(sys) = req.system {
            messages.push(ChatMessage::system(sys));
        }
        messages.push(ChatMessage::user(req.prompt));
        PromptInput::Chat {
            messages,
            add_generation_prompt: true,
        }
    } else {
        PromptInput::Raw {
            prompt: req.prompt,
            force_bos: req.force_bos,
        }
    };

    let eos_token_ids = if req.ignore_eos {
        Vec::new()
    } else {
        tokenizer.special_tokens().eos_token_ids.clone()
    };

    let gen_cfg = GenerationConfig {
        sampling: SamplingConfig {
            temperature: req.temperature,
            top_k: req.top_k,
            top_p: req.top_p,
            repetition_penalty: req.repetition_penalty,
            seed: req.seed,
        },
        stop: StopConfig {
            max_new_tokens: req.max_new_tokens,
            eos_token_ids,
            stop_sequences: req.stop_sequences,
            max_context_len: req.max_context,
        },
        skip_special_tokens: !req.show_special_tokens,
        execution_mode: if req.uncached {
            GenerationExecutionMode::UncachedReference
        } else {
            GenerationExecutionMode::Cached
        },
        kv_cache: None,
    };

    let pre_exec = model.backend().context().execution_stats();
    let pre_scope = model.backend().scope_stats();
    let pre_attn = model.backend().attention_dispatch_stats();

    let mut stdout = io::stdout().lock();
    let (result, kv_details) = if req.uncached {
        let res = generate_streaming(&model, &tokenizer, &prompt_input, &gen_cfg, |chunk| {
            if req.stream {
                stdout
                    .write_all(chunk.as_bytes())
                    .and_then(|()| stdout.flush())
                    .map_err(|e| format!("stdout write failed: {e}"))?;
            }
            Ok(())
        })?;
        (res, None)
    } else {
        let model_vk_caps = model.backend().execution_capabilities();
        let effective_max_ctx = req
            .max_context
            .unwrap_or(model.config().max_position_embeddings)
            .min(model.config().max_position_embeddings)
            .min(model_vk_caps.max_context_len);
        let budget = model_vk_caps.max_kv_cache_bytes;
        let spec = model.kv_cache_spec(Some(effective_max_ctx))?;
        let max_budget_tokens = spec.max_tokens_within_budget(budget)?;
        let initial_cap = 256usize.min(effective_max_ctx).min(max_budget_tokens);
        let kv_cfg = KvCacheConfig::with_budget(budget).with_initial_capacity(initial_cap);
        let mut cache = model.create_kv_cache(Some(effective_max_ctx), kv_cfg)?;
        let res = generate_streaming_with_cache(
            &model,
            &tokenizer,
            &prompt_input,
            &gen_cfg,
            &mut cache,
            |chunk| {
                if req.stream {
                    stdout
                        .write_all(chunk.as_bytes())
                        .and_then(|()| stdout.flush())
                        .map_err(|e| format!("stdout write failed: {e}"))?;
                }
                Ok(())
            },
        )?;
        let details = cache.memory_details();
        (res, Some(details))
    };

    if !req.stream {
        stdout.write_all(result.generated_text.as_bytes())?;
    }
    if !result.generated_text.is_empty() && !result.generated_text.ends_with('\n') {
        writeln!(stdout)?;
    }
    stdout.flush()?;

    model.backend().synchronize()?;
    let val_errors = model.backend().context().validation_error_count();
    let val_warnings = model.backend().context().validation_warning_count();
    if req.vulkan_validation && val_errors > 0 {
        model.backend().context().check_validation_errors()?;
    }

    let post_exec = model.backend().context().execution_stats();
    let post_scope = model.backend().scope_stats();
    let post_attn = model.backend().attention_dispatch_stats();
    let mem_stats = model.backend().context().memory_stats();

    let gen_s = result.timings.generation.as_secs_f64();
    let tok_per_s = if gen_s > 0.0 {
        result.generated_tokens.len() as f64 / gen_s
    } else {
        0.0
    };
    let mode_label = match result.execution_mode {
        GenerationExecutionMode::Cached => "cached",
        GenerationExecutionMode::UncachedReference => "uncached",
    };
    let encoding_list = model
        .weight_encoding_summary()
        .iter()
        .map(|s| format!("{}:{}", s.encoding.name(), s.owner_count))
        .collect::<Vec<_>>()
        .join(",");

    let subs_delta = post_exec
        .submission_count
        .saturating_sub(pre_exec.submission_count);
    let disp_delta = post_exec
        .dispatch_count
        .saturating_sub(pre_exec.dispatch_count);
    let barr_delta = post_exec
        .barrier_count
        .saturating_sub(pre_exec.barrier_count);
    let batches_delta = post_scope
        .batches_submitted
        .saturating_sub(pre_scope.batches_submitted);
    let gpu_exec_ns_delta = post_exec
        .total_gpu_execution_ns
        .unwrap_or(0)
        .saturating_sub(pre_exec.total_gpu_execution_ns.unwrap_or(0));
    let readback_cnt = post_scope
        .host_readback_count
        .saturating_sub(pre_scope.host_readback_count);
    let readback_bytes = post_scope
        .host_readback_bytes
        .saturating_sub(pre_scope.host_readback_bytes);
    let status_cnt = post_scope
        .status_readback_count
        .saturating_sub(pre_scope.status_readback_count);
    let status_bytes = post_scope
        .status_readback_bytes
        .saturating_sub(pre_scope.status_readback_bytes);

    let prefill_s = result.timings.prefill.map_or(0.0, |d| d.as_secs_f64());
    let prefill_tok_per_s = if prefill_s > 0.0 {
        result.prompt_tokens.len() as f64 / prefill_s
    } else {
        0.0
    };
    let decode_s = result.timings.decode.as_secs_f64();
    let decode_ms_per_tok = if result.timings.decode_steps > 0 {
        (decode_s * 1000.0) / (result.timings.decode_steps as f64)
    } else {
        0.0
    };
    let decode_tok_per_s = if decode_s > 0.0 && result.timings.decode_steps > 0 {
        result.timings.decode_steps as f64 / decode_s
    } else {
        0.0
    };

    let mut stderr = io::stderr().lock();
    writeln!(
        stderr,
        "[engine] gpu: device=[{}] name={:?} kind={} api={} driver={:?} uma={} subgroup={} validation={} val_errors={} val_warnings={}",
        info.index,
        info.name,
        info.kind,
        info.api_version,
        info.driver_info,
        info.capabilities.unified_memory_architecture,
        model.backend().context().enabled_features().subgroup_arithmetic_compute,
        req.vulkan_validation,
        val_errors,
        val_warnings,
    )?;
    writeln!(
        stderr,
        "[engine] policy: weights=[{encoding_list}] activations=F32 attention=F32 kv_cache=F32 sampling=CPU"
    )?;
    writeln!(
        stderr,
        "[engine] mode={mode_label} profile={:?} tokenizer={:?} prompt_tokens={} generated_tokens={} max_context={} stop={:?}",
        model.profile(),
        tokenizer.profile(),
        result.prompt_tokens.len(),
        result.generated_tokens.len(),
        result.effective_max_context,
        result.stop_reason,
    )?;
    writeln!(
        stderr,
        "[engine] weights: unique_owners={} unique_logical_bytes={} unique_physical_bytes={} tied={}",
        model.unique_owner_count(),
        model.unique_weight_bytes(),
        mem_stats.unique_resident_weight_physical_bytes,
        model.config().tied_embeddings,
    )?;
    writeln!(
        stderr,
        "[engine] gpu_memory: budget_device_local={} est_peak_device={} peak_live_bytes={} peak_backing_bytes={} peak_activation_bytes={} peak_scratch_bytes={} peak_in_flight_bytes={} live_staging_bytes={}",
        mem_est.configured_device_budget_bytes,
        mem_est.estimated_peak_device_bytes,
        mem_stats.peak_live_allocation_bytes,
        mem_stats.peak_backing_allocation_bytes,
        mem_stats.peak_activation_allocation_bytes,
        mem_stats.peak_scratch_bytes,
        mem_stats.peak_in_flight_bytes,
        mem_stats.staging_bytes,
    )?;
    if let Some(stats) = result.kv_cache_stats {
        if let Some(det) = kv_details {
            writeln!(
                stderr,
                "[engine] kv_cache: seq_len={} capacity={} max_capacity={} utilized_bytes={} allocated_bytes={} vulkan_buffer_bytes={} backing_bytes={} budget_bytes={} growths={} growth_migration_bytes={} growth_migration_ms={:.3}",
                stats.seq_len,
                stats.capacity_tokens,
                stats.max_capacity_tokens,
                stats.utilized_bytes,
                stats.allocated_bytes,
                det.actual_vulkan_buffer_bytes,
                det.backing_allocation_bytes,
                stats.budget_bytes,
                det.growth_count,
                det.growth_migration_bytes,
                det.growth_migration_time_ns as f64 / 1e6,
            )?;
        }
    }
    writeln!(
        stderr,
        "[engine] gpu_exec: submissions={} dispatches={} barriers={} batches={} attn_decode={} attn_prefill_head={} attn_prefill_token={} attn_kv_append={} host_upload_bytes={} host_readback_count={} host_readback_bytes={} status_readback_count={} status_readback_bytes={} gpu_exec_ms={:.3}",
        subs_delta,
        disp_delta,
        barr_delta,
        batches_delta,
        post_attn
            .decode_gqa_dispatches
            .saturating_sub(pre_attn.decode_gqa_dispatches),
        post_attn
            .prefill_head_major_dispatches
            .saturating_sub(pre_attn.prefill_head_major_dispatches),
        post_attn
            .prefill_token_major_dispatches
            .saturating_sub(pre_attn.prefill_token_major_dispatches),
        post_attn
            .kv_append_dispatches
            .saturating_sub(pre_attn.kv_append_dispatches),
        post_exec.uploaded_bytes,
        readback_cnt,
        readback_bytes,
        status_cnt,
        status_bytes,
        gpu_exec_ns_delta as f64 / 1e6,
    )?;
    writeln!(
        stderr,
        "[engine] timing: vk_init_s={vk_init_s:.4} load_s={load_s:.4} admit_s={admit_s:.4} prepare_s={prep_s:.4} (tokenizer_s={tok_prep_s:.4} weights_s={weight_prep_s:.4}) tokenize_s={:.6} prefill_s={prefill_s:.4} prefill_tok_per_s={prefill_tok_per_s:.2} first_token_s={:.4} decode_s={decode_s:.4} decode_steps={} decode_ms_per_tok={decode_ms_per_tok:.2} decode_tok_per_s={decode_tok_per_s:.2} generate_s={gen_s:.4} tok_per_s={tok_per_s:.2}",
        result.timings.prompt_tokenize.as_secs_f64(),
        result.timings.first_token.map_or(0.0, |d| d.as_secs_f64()),
        result.timings.decode_steps,
    )?;
    Ok(())
}

#[cfg(not(feature = "vulkan"))]
pub fn run_generate_vulkan(_req: VulkanGenerateRequest) -> Result<(), Box<dyn std::error::Error>> {
    Err(
        "requested `--backend vulkan`, but this engine binary was built CPU-only without the `vulkan` feature; refusing silent CPU fallback"
            .into(),
    )
}
