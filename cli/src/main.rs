//! Native CLI for RIF 1.1 inspection, validation, conversion, text generation,
//! device discovery, and Vulkan GPU compute diagnostics.
#![forbid(unsafe_code)]

mod gpu;

use engine_backend_cpu::{
    CpuBackend, CpuBackendConfig, CpuExecutionMode, CpuReferenceConfig, ThreadCount,
    MAX_CPU_THREADS,
};
use engine_format::runtime::Profile;
use engine_format::{checkpoint, RifReader, CHAT_TEMPLATES, GENERATION_DEFAULTS, TOKENIZER};
use engine_models::{
    generate_streaming, DecoderConfig, DecoderModel, ExecutionPlan, GenerationConfig,
    GenerationExecutionMode, HybridCachePolicy, PromptInput, WeightResidencyConfig,
    WeightResidencyPolicy, MAX_PREFETCH_DEPTH,
};
use engine_sampler::{SamplingConfig, StopConfig};
use engine_tokenizer::{ChatMessage, Tokenizer};
use gpu::{
    run_devices, run_generate_vulkan, run_gpu_benchmark, run_gpu_inspect, run_gpu_self_test,
    DeviceBackendFilter, DevicesOptions, GpuBenchmarkOptions, GpuInspectOptions,
    GpuSelfTestOptions, GpuSelfTestSuite, VulkanGenerateRequest,
};
use std::io::{self, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

const USAGE: &str = "\
Usage: engine inspect --model <RIF> [--snapshot-dir <DIR>] [--max-file-bytes <N>]
       engine validate --model <RIF> [--against <DIR|GGUF>] [--snapshot-dir <DIR>]
                       [--max-file-bytes <N>]
       engine convert --model <DIR|GGUF> --output <FILE> [--snapshot-dir <DIR>]
                      [--max-file-bytes <N>] [--source <ID>] [--source-revision <REV>]
       engine devices [--backend <all|cpu|vulkan>] [--allow-software-vulkan] [--json]
       engine gpu inspect [--device <auto|INDEX|UUID>] [--allow-software-vulkan]
                          [--validation] [--json]
       engine gpu self-test [--device <auto|INDEX|UUID>] [--suite <foundation|dense-ops>]
                            [--elements <N>] [--scale <F>] [--subgroup]
                            [--allow-software-vulkan] [--validation] [--json]
       engine gpu benchmark [--device <auto|INDEX|UUID>] [--operator <OP>]
                            [--dtype <f32|f16|bf16>] [--m <N>] [--n <N>] [--k <N>]
                            [--iters <N>] [--subgroup] [--allow-software-vulkan] [--json]
       engine generate --model <RIF> --prompt <TEXT> [--backend <cpu|vulkan>]
                       [--device <auto|INDEX|UUID>] [--allow-software-vulkan]
                       [--gpu-memory-budget <N>] [--vulkan-validation] [--vulkan-subgroup]
                       [--system <TEXT>] [--chat]
                       [--add-bos | --no-bos] [--max-new-tokens <N> | --max-tokens <N>] [--max-context <N>]
                       [--weight-residency <resident|streaming|hybrid|mapped>]
                       [--allow-experimental-mapped]
                       [--weight-memory-budget <N> | --max-weight-bytes <N>]
                       [--weight-prefetch-depth <N>] [--hybrid-cache-policy <pinned|lru|expert-aware>]
                       [--max-kv-cache-bytes <N>] [--uncached]
                       [--cpu-mode <auto|scalar|simd|optimized|int-dot>]
                       [--threads <auto|N>] [--threads-prefill <N>] [--threads-decode <N>]
                       [--temperature <F>] [--top-k <N>] [--top-p <F>]
                       [--repetition-penalty <F>] [--seed <U64>] [--stop <TEXT>]...
                       [--ignore-eos] [--show-special-tokens] [--no-stream]
                       [--snapshot-dir <DIR>] [--max-file-bytes <N>]";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GenerateBackend {
    Cpu,
    Vulkan,
}

struct GenerateOptions {
    backend: GenerateBackend,
    device: String,
    allow_software_vulkan: bool,
    gpu_memory_budget: Option<u64>,
    vulkan_validation: bool,
    vulkan_subgroup: bool,
    prompt: String,
    system: Option<String>,
    chat: bool,
    force_bos: Option<bool>,
    max_new_tokens: usize,
    max_context: Option<usize>,
    weight_residency: WeightResidencyPolicy,
    allow_experimental_mapped: bool,
    weight_prefetch_depth: Option<usize>,
    hybrid_cache_policy: HybridCachePolicy,
    max_weight_bytes: u64,
    weight_budget_explicit: bool,
    max_kv_cache_bytes: u64,
    kv_cache_budget_explicit: bool,
    uncached: bool,
    cpu_mode: CpuExecutionMode,
    threads: ThreadCount,
    prefill_threads: Option<usize>,
    decode_threads: Option<usize>,
    temperature: f32,
    top_k: Option<usize>,
    top_p: f32,
    repetition_penalty: f32,
    seed: u64,
    stop_sequences: Vec<String>,
    ignore_eos: bool,
    show_special_tokens: bool,
    stream: bool,
}

impl Default for GenerateOptions {
    fn default() -> Self {
        let cpu_defaults = CpuReferenceConfig::default();
        Self {
            backend: GenerateBackend::Cpu,
            device: "auto".into(),
            allow_software_vulkan: false,
            gpu_memory_budget: None,
            vulkan_validation: false,
            vulkan_subgroup: false,
            prompt: String::new(),
            system: None,
            chat: false,
            force_bos: None,
            max_new_tokens: 64,
            max_context: None,
            weight_residency: WeightResidencyPolicy::Resident,
            allow_experimental_mapped: false,
            weight_prefetch_depth: None,
            hybrid_cache_policy: HybridCachePolicy::StablePinned,
            max_weight_bytes: cpu_defaults.max_weight_bytes,
            weight_budget_explicit: false,
            max_kv_cache_bytes: cpu_defaults.max_kv_cache_bytes,
            kv_cache_budget_explicit: false,
            uncached: false,
            cpu_mode: CpuExecutionMode::Auto,
            threads: ThreadCount::Auto,
            prefill_threads: None,
            decode_threads: None,
            temperature: 0.0,
            top_k: None,
            top_p: 1.0,
            repetition_penalty: 1.0,
            seed: 0,
            stop_sequences: Vec::new(),
            ignore_eos: false,
            show_special_tokens: false,
            stream: true,
        }
    }
}

enum CommandArgs {
    Model(Box<Arguments>),
    Devices(DevicesOptions),
    GpuInspect(GpuInspectOptions),
    GpuSelfTest(GpuSelfTestOptions),
    GpuBenchmark(GpuBenchmarkOptions),
}

struct Arguments {
    command: std::ffi::OsString,
    model: PathBuf,
    other: Option<PathBuf>,
    options: checkpoint::Options,
    generate: GenerateOptions,
}

fn parse_devices_args(
    mut args: std::iter::Peekable<std::iter::Skip<std::env::ArgsOs>>,
) -> Result<Option<CommandArgs>, String> {
    let mut opts = DevicesOptions::default();
    let mut backend_set = false;
    while let Some(flag) = args.next() {
        if flag == "--help" || flag == "-h" {
            return Ok(None);
        }
        match flag.to_str() {
            Some("--json") => opts.json = true,
            Some("--allow-software-vulkan") => opts.allow_software_vulkan = true,
            Some("--backend") if !backend_set => {
                let value = args
                    .next_if(|v| !v.to_string_lossy().starts_with("--") && v != "-h")
                    .filter(|v| !v.is_empty())
                    .ok_or("--backend requires a value")?;
                let raw = value.to_str().ok_or("--backend requires UTF-8")?;
                opts.backend = DeviceBackendFilter::parse_str(raw)
                    .ok_or("--backend requires one of: all, cpu, vulkan")?;
                backend_set = true;
            }
            Some("--backend") => return Err("duplicate option --backend".into()),
            _ => return Err(format!("unexpected option {flag:?} for \"devices\"")),
        }
    }
    Ok(Some(CommandArgs::Devices(opts)))
}

fn parse_gpu_args(
    mut args: std::iter::Peekable<std::iter::Skip<std::env::ArgsOs>>,
) -> Result<Option<CommandArgs>, String> {
    let sub = args
        .next()
        .ok_or("expected gpu subcommand: inspect, self-test, or benchmark")?;
    if sub == "--help" || sub == "-h" {
        return Ok(None);
    }
    if sub == "inspect" {
        let mut opts = GpuInspectOptions::default();
        let mut device_set = false;
        while let Some(flag) = args.next() {
            if flag == "--help" || flag == "-h" {
                return Ok(None);
            }
            match flag.to_str() {
                Some("--json") => opts.json = true,
                Some("--validation") => opts.validation = true,
                Some("--allow-software-vulkan") => opts.allow_software_vulkan = true,
                Some("--device") if !device_set => {
                    let value = args
                        .next_if(|v| !v.to_string_lossy().starts_with("--") && v != "-h")
                        .filter(|v| !v.is_empty())
                        .ok_or("--device requires a value")?;
                    opts.device = value.to_str().ok_or("--device requires UTF-8")?.to_string();
                    device_set = true;
                }
                Some("--device") => return Err("duplicate option --device".into()),
                _ => return Err(format!("unexpected option {flag:?} for \"gpu inspect\"")),
            }
        }
        return Ok(Some(CommandArgs::GpuInspect(opts)));
    }
    if sub == "self-test" {
        let mut opts = GpuSelfTestOptions::default();
        let mut device_set = false;
        let mut suite_set = false;
        let mut elements_set = false;
        let mut scale_set = false;
        while let Some(flag) = args.next() {
            if flag == "--help" || flag == "-h" {
                return Ok(None);
            }
            match flag.to_str() {
                Some("--json") => opts.json = true,
                Some("--validation") => opts.validation = true,
                Some("--subgroup") => opts.subgroup = true,
                Some("--allow-software-vulkan") => opts.allow_software_vulkan = true,
                Some("--device") if !device_set => {
                    let value = args
                        .next_if(|v| !v.to_string_lossy().starts_with("--") && v != "-h")
                        .filter(|v| !v.is_empty())
                        .ok_or("--device requires a value")?;
                    opts.device = value.to_str().ok_or("--device requires UTF-8")?.to_string();
                    device_set = true;
                }
                Some("--suite") if !suite_set => {
                    let value = args
                        .next_if(|v| !v.to_string_lossy().starts_with("--") && v != "-h")
                        .filter(|v| !v.is_empty())
                        .ok_or("--suite requires a value")?;
                    let raw = value.to_str().ok_or("--suite requires UTF-8")?;
                    opts.suite = GpuSelfTestSuite::parse_str(raw)
                        .ok_or("--suite requires one of: foundation, dense-ops")?;
                    suite_set = true;
                }
                Some("--elements") if !elements_set => {
                    let value = args
                        .next_if(|v| !v.to_string_lossy().starts_with("--") && v != "-h")
                        .filter(|v| !v.is_empty())
                        .ok_or("--elements requires a value")?;
                    let n = value
                        .to_str()
                        .ok_or("--elements requires UTF-8")?
                        .parse::<u32>()
                        .ok()
                        .filter(|&v| v > 0)
                        .ok_or("--elements requires a positive integer (u32)")?;
                    opts.elements = n;
                    elements_set = true;
                }
                Some("--scale") if !scale_set => {
                    let value = args
                        .next_if(|v| !v.to_string_lossy().starts_with("--") && v != "-h")
                        .filter(|v| !v.is_empty())
                        .ok_or("--scale requires a value")?;
                    let s = value
                        .to_str()
                        .ok_or("--scale requires UTF-8")?
                        .parse::<f32>()
                        .ok()
                        .filter(|v| v.is_finite())
                        .ok_or("--scale requires a finite float")?;
                    opts.scale = s;
                    scale_set = true;
                }
                Some(dup @ ("--device" | "--suite" | "--elements" | "--scale")) => {
                    return Err(format!("duplicate option {dup}"))
                }
                _ => return Err(format!("unexpected option {flag:?} for \"gpu self-test\"")),
            }
        }
        return Ok(Some(CommandArgs::GpuSelfTest(opts)));
    }
    if sub == "benchmark" {
        let mut opts = GpuBenchmarkOptions::default();
        let mut device_set = false;
        let mut op_set = false;
        let mut dtype_set = false;
        let mut m_set = false;
        let mut n_set = false;
        let mut k_set = false;
        let mut iters_set = false;
        while let Some(flag) = args.next() {
            if flag == "--help" || flag == "-h" {
                return Ok(None);
            }
            match flag.to_str() {
                Some("--json") => opts.json = true,
                Some("--subgroup") => opts.subgroup = true,
                Some("--allow-software-vulkan") => opts.allow_software_vulkan = true,
                Some("--device") if !device_set => {
                    let value = args
                        .next_if(|v| !v.to_string_lossy().starts_with("--") && v != "-h")
                        .filter(|v| !v.is_empty())
                        .ok_or("--device requires a value")?;
                    opts.device = value.to_str().ok_or("--device requires UTF-8")?.to_string();
                    device_set = true;
                }
                Some("--operator") if !op_set => {
                    let value = args
                        .next_if(|v| !v.to_string_lossy().starts_with("--") && v != "-h")
                        .filter(|v| !v.is_empty())
                        .ok_or("--operator requires a value")?;
                    let raw = value.to_str().ok_or("--operator requires UTF-8")?;
                    if !matches!(
                        raw.trim().to_ascii_lowercase().as_str(),
                        "matvec"
                            | "gemv"
                            | "matmul"
                            | "gemm"
                            | "rmsnorm"
                            | "rms_norm"
                            | "rms-norm"
                            | "rope"
                            | "rope_split_half"
                            | "rope-split-half"
                            | "swiglu"
                            | "add"
                            | "residual"
                            | "embedding"
                            | "embedding_lookup"
                            | "grouped"
                            | "linear_grouped"
                            | "chain"
                            | "dense_chain"
                            | "attention-decode"
                            | "attention_decode"
                            | "attn-decode"
                            | "attn_decode"
                            | "attention-prefill"
                            | "attention_prefill"
                            | "attn-prefill"
                            | "attn_prefill"
                    ) {
                        return Err(format!(
                            "unsupported --operator '{raw}' (expected: matvec, matmul, rmsnorm, rope, swiglu, add, embedding, grouped, chain, attention-decode, attention-prefill)"
                        ));
                    }
                    opts.operator = raw.to_string();
                    op_set = true;
                }
                Some("--dtype") if !dtype_set => {
                    let value = args
                        .next_if(|v| !v.to_string_lossy().starts_with("--") && v != "-h")
                        .filter(|v| !v.is_empty())
                        .ok_or("--dtype requires a value")?;
                    let raw = value.to_str().ok_or("--dtype requires UTF-8")?;
                    if !matches!(
                        raw.trim().to_ascii_lowercase().as_str(),
                        "f32" | "f16" | "bf16"
                    ) {
                        return Err(format!(
                            "unsupported --dtype '{raw}' (expected: f32, f16, bf16)"
                        ));
                    }
                    opts.dtype = raw.to_string();
                    dtype_set = true;
                }
                Some("--m") if !m_set => {
                    let value = args
                        .next_if(|v| !v.to_string_lossy().starts_with("--") && v != "-h")
                        .filter(|v| !v.is_empty())
                        .ok_or("--m requires a value")?;
                    let v = value
                        .to_str()
                        .ok_or("--m requires UTF-8")?
                        .parse::<usize>()
                        .ok()
                        .filter(|&x| x > 0)
                        .ok_or("--m requires a positive integer")?;
                    opts.m = Some(v);
                    m_set = true;
                }
                Some("--n") if !n_set => {
                    let value = args
                        .next_if(|v| !v.to_string_lossy().starts_with("--") && v != "-h")
                        .filter(|v| !v.is_empty())
                        .ok_or("--n requires a value")?;
                    let v = value
                        .to_str()
                        .ok_or("--n requires UTF-8")?
                        .parse::<usize>()
                        .ok()
                        .filter(|&x| x > 0)
                        .ok_or("--n requires a positive integer")?;
                    opts.n = Some(v);
                    n_set = true;
                }
                Some("--k") if !k_set => {
                    let value = args
                        .next_if(|v| !v.to_string_lossy().starts_with("--") && v != "-h")
                        .filter(|v| !v.is_empty())
                        .ok_or("--k requires a value")?;
                    let v = value
                        .to_str()
                        .ok_or("--k requires UTF-8")?
                        .parse::<usize>()
                        .ok()
                        .filter(|&x| x > 0)
                        .ok_or("--k requires a positive integer")?;
                    opts.k = Some(v);
                    k_set = true;
                }
                Some("--iters") if !iters_set => {
                    let value = args
                        .next_if(|v| !v.to_string_lossy().starts_with("--") && v != "-h")
                        .filter(|v| !v.is_empty())
                        .ok_or("--iters requires a value")?;
                    let v = value
                        .to_str()
                        .ok_or("--iters requires UTF-8")?
                        .parse::<usize>()
                        .ok()
                        .filter(|&x| x > 0)
                        .ok_or("--iters requires a positive integer")?;
                    opts.iters = Some(v);
                    iters_set = true;
                }
                Some(
                    dup @ ("--device" | "--operator" | "--dtype" | "--m" | "--n" | "--k"
                    | "--iters"),
                ) => return Err(format!("duplicate option {dup}")),
                _ => return Err(format!("unexpected option {flag:?} for \"gpu benchmark\"")),
            }
        }
        return Ok(Some(CommandArgs::GpuBenchmark(opts)));
    }
    Err(format!(
        "unknown gpu subcommand {sub:?}; expected inspect, self-test, or benchmark"
    ))
}

fn parse() -> Result<Option<CommandArgs>, String> {
    let mut args = std::env::args_os().skip(1).peekable();
    let command = args
        .next()
        .ok_or("expected inspect, validate, convert, generate, devices, or gpu")?;
    if command == "--help" || command == "-h" {
        return Ok(None);
    }
    if command == "devices" {
        return parse_devices_args(args);
    }
    if command == "gpu" {
        return parse_gpu_args(args);
    }
    let convert = command == "convert";
    let generate = command == "generate";
    if command != "inspect" && command != "validate" && !convert && !generate {
        return Err(format!("unknown command {command:?}"));
    }
    let mut model = None;
    let mut other = None;
    let mut options = checkpoint::Options::default();
    let mut gen = GenerateOptions::default();
    let mut file_limit_set = false;
    let mut backend_set = false;
    let mut device_set = false;
    let mut gpu_budget_set = false;
    let mut prompt_set = false;
    let mut max_new_set = false;
    let mut max_ctx_set = false;
    let mut max_weight_set = false;
    let mut residency_set = false;
    let mut prefetch_set = false;
    let mut hybrid_cache_set = false;
    let mut max_kv_cache_set = false;
    let mut cpu_mode_set = false;
    let mut threads_set = false;
    let mut prefill_threads_set = false;
    let mut decode_threads_set = false;
    let mut temp_set = false;
    let mut top_k_set = false;
    let mut top_p_set = false;
    let mut rep_pen_set = false;
    let mut seed_set = false;

    while let Some(flag) = args.next() {
        if flag == "--help" || flag == "-h" {
            return Ok(None);
        }
        // Boolean flags for `generate`.
        if generate {
            match flag.to_str() {
                Some("--chat") => {
                    gen.chat = true;
                    continue;
                }
                Some("--add-bos") => {
                    if gen.force_bos == Some(false) {
                        return Err("--add-bos and --no-bos are mutually exclusive".into());
                    }
                    gen.force_bos = Some(true);
                    continue;
                }
                Some("--no-bos") => {
                    if gen.force_bos == Some(true) {
                        return Err("--add-bos and --no-bos are mutually exclusive".into());
                    }
                    gen.force_bos = Some(false);
                    continue;
                }
                Some("--ignore-eos") => {
                    gen.ignore_eos = true;
                    continue;
                }
                Some("--show-special-tokens") => {
                    gen.show_special_tokens = true;
                    continue;
                }
                Some("--no-stream") => {
                    gen.stream = false;
                    continue;
                }
                Some("--uncached") => {
                    gen.uncached = true;
                    continue;
                }
                Some("--allow-experimental-mapped") => {
                    gen.allow_experimental_mapped = true;
                    continue;
                }
                Some("--allow-software-vulkan") => {
                    gen.allow_software_vulkan = true;
                    continue;
                }
                Some("--vulkan-validation") => {
                    gen.vulkan_validation = true;
                    continue;
                }
                Some("--vulkan-subgroup") => {
                    gen.vulkan_subgroup = true;
                    continue;
                }
                _ => {}
            }
        }

        let name = match flag.to_str() {
            Some(name @ ("--model" | "--snapshot-dir" | "--max-file-bytes")) => name,
            Some(name @ ("--output" | "--source" | "--source-revision")) if convert => name,
            Some("--against") if command == "validate" => "--against",
            Some(
                name @ ("--backend"
                | "--device"
                | "--gpu-memory-budget"
                | "--prompt"
                | "--system"
                | "--max-new-tokens"
                | "--max-tokens"
                | "--max-context"
                | "--weight-residency"
                | "--weight-memory-budget"
                | "--weight-prefetch-depth"
                | "--hybrid-cache-policy"
                | "--max-weight-bytes"
                | "--max-kv-cache-bytes"
                | "--cpu-mode"
                | "--threads"
                | "--threads-prefill"
                | "--threads-decode"
                | "--temperature"
                | "--top-k"
                | "--top-p"
                | "--repetition-penalty"
                | "--seed"
                | "--stop"),
            ) if generate => name,
            _ => return Err(format!("unexpected option {flag:?} for {command:?}")),
        };
        let value = args
            .next_if(|value| !value.to_string_lossy().starts_with("--") && value != "-h")
            .filter(|value| !value.is_empty())
            .ok_or_else(|| format!("{name} requires a value"))?;
        let utf8 = || {
            value
                .to_str()
                .ok_or_else(|| format!("{name} requires UTF-8"))
        };
        match name {
            "--model" if model.is_none() => model = Some(PathBuf::from(value)),
            "--output" | "--against" if other.is_none() => other = Some(PathBuf::from(value)),
            "--source" if options.source.is_none() => {
                options.source = Some(utf8()?.into());
            }
            "--source-revision" if options.source_revision.is_none() => {
                options.source_revision = Some(utf8()?.into());
            }
            "--snapshot-dir" if options.snapshot_dir.is_none() => {
                options.snapshot_dir = Some(PathBuf::from(value));
            }
            "--max-file-bytes" if !file_limit_set => {
                options.limits.max_file_bytes = utf8()?
                    .parse::<u64>()
                    .ok()
                    .filter(|&limit| limit > 0)
                    .ok_or("--max-file-bytes requires a positive byte count (u64)")?;
                file_limit_set = true;
            }
            "--backend" if !backend_set => {
                gen.backend = match utf8()?.trim().to_ascii_lowercase().as_str() {
                    "cpu" => GenerateBackend::Cpu,
                    "vulkan" | "vk" => GenerateBackend::Vulkan,
                    _ => return Err("--backend requires one of: cpu, vulkan".into()),
                };
                backend_set = true;
            }
            "--device" if !device_set => {
                gen.device = utf8()?.to_string();
                device_set = true;
            }
            "--gpu-memory-budget" if !gpu_budget_set => {
                let bytes = utf8()?
                    .parse::<u64>()
                    .ok()
                    .filter(|&n| n > 0)
                    .ok_or("--gpu-memory-budget requires a positive byte count (u64)")?;
                gen.gpu_memory_budget = Some(bytes);
                gpu_budget_set = true;
            }
            "--prompt" if !prompt_set => {
                gen.prompt = utf8()?.to_string();
                prompt_set = true;
            }
            "--system" if gen.system.is_none() => {
                gen.system = Some(utf8()?.to_string());
            }
            "--max-new-tokens" | "--max-tokens" if !max_new_set => {
                gen.max_new_tokens = utf8()?
                    .parse::<usize>()
                    .map_err(|_| "--max-new-tokens requires a non-negative integer")?;
                max_new_set = true;
            }
            "--max-context" if !max_ctx_set => {
                let ctx = utf8()?
                    .parse::<usize>()
                    .ok()
                    .filter(|&n| n > 0)
                    .ok_or("--max-context requires a positive integer")?;
                gen.max_context = Some(ctx);
                max_ctx_set = true;
            }
            "--weight-residency" if !residency_set => {
                gen.weight_residency = WeightResidencyPolicy::parse_str(utf8()?).ok_or(
                    "--weight-residency requires one of: resident, mapped, streaming, hybrid",
                )?;
                residency_set = true;
            }
            "--weight-prefetch-depth" if !prefetch_set => {
                let d = utf8()?
                    .parse::<usize>()
                    .ok()
                    .filter(|&n| n <= MAX_PREFETCH_DEPTH)
                    .ok_or_else(|| {
                        format!("--weight-prefetch-depth requires an integer in 0..={MAX_PREFETCH_DEPTH}")
                    })?;
                gen.weight_prefetch_depth = Some(d);
                prefetch_set = true;
            }
            "--hybrid-cache-policy" if !hybrid_cache_set => {
                gen.hybrid_cache_policy = HybridCachePolicy::parse_str(utf8()?)
                    .ok_or("--hybrid-cache-policy requires one of: pinned, lru, expert-aware")?;
                hybrid_cache_set = true;
            }
            "--max-weight-bytes" | "--weight-memory-budget" if !max_weight_set => {
                gen.max_weight_bytes = utf8()?
                    .parse::<u64>()
                    .ok()
                    .filter(|&n| n > 0)
                    .ok_or_else(|| format!("{name} requires a positive byte count (u64)"))?;
                gen.weight_budget_explicit = true;
                max_weight_set = true;
            }
            "--max-kv-cache-bytes" if !max_kv_cache_set => {
                gen.max_kv_cache_bytes = utf8()?
                    .parse::<u64>()
                    .ok()
                    .filter(|&n| n > 0)
                    .ok_or("--max-kv-cache-bytes requires a positive byte count (u64)")?;
                gen.kv_cache_budget_explicit = true;
                max_kv_cache_set = true;
            }
            "--cpu-mode" if !cpu_mode_set => {
                gen.cpu_mode = CpuExecutionMode::parse_str(utf8()?)
                    .ok_or("--cpu-mode requires one of: auto, scalar, simd, optimized, int-dot")?;
                cpu_mode_set = true;
            }
            "--threads" if !threads_set => {
                gen.threads = ThreadCount::parse_str(utf8()?).ok_or_else(|| {
                    format!("--threads requires 'auto' or an integer in 1..={MAX_CPU_THREADS}")
                })?;
                threads_set = true;
            }
            "--threads-prefill" if !prefill_threads_set => {
                let n = utf8()?
                    .parse::<usize>()
                    .ok()
                    .filter(|n| (1..=MAX_CPU_THREADS).contains(n))
                    .ok_or_else(|| {
                        format!("--threads-prefill requires an integer in 1..={MAX_CPU_THREADS}")
                    })?;
                gen.prefill_threads = Some(n);
                prefill_threads_set = true;
            }
            "--threads-decode" if !decode_threads_set => {
                let n = utf8()?
                    .parse::<usize>()
                    .ok()
                    .filter(|n| (1..=MAX_CPU_THREADS).contains(n))
                    .ok_or_else(|| {
                        format!("--threads-decode requires an integer in 1..={MAX_CPU_THREADS}")
                    })?;
                gen.decode_threads = Some(n);
                decode_threads_set = true;
            }
            "--temperature" if !temp_set => {
                let t = utf8()?
                    .parse::<f32>()
                    .ok()
                    .filter(|t| t.is_finite() && *t >= 0.0)
                    .ok_or("--temperature requires a finite number >= 0.0")?;
                gen.temperature = t;
                temp_set = true;
            }
            "--top-k" if !top_k_set => {
                let k = utf8()?
                    .parse::<usize>()
                    .ok()
                    .filter(|&k| k > 0)
                    .ok_or("--top-k requires a positive integer")?;
                gen.top_k = Some(k);
                top_k_set = true;
            }
            "--top-p" if !top_p_set => {
                let p = utf8()?
                    .parse::<f32>()
                    .ok()
                    .filter(|p| p.is_finite() && *p > 0.0 && *p <= 1.0)
                    .ok_or("--top-p requires a finite number in (0.0, 1.0]")?;
                gen.top_p = p;
                top_p_set = true;
            }
            "--repetition-penalty" if !rep_pen_set => {
                let rp = utf8()?
                    .parse::<f32>()
                    .ok()
                    .filter(|rp| rp.is_finite() && *rp > 0.0)
                    .ok_or("--repetition-penalty requires a finite number > 0.0")?;
                gen.repetition_penalty = rp;
                rep_pen_set = true;
            }
            "--seed" if !seed_set => {
                gen.seed = utf8()?
                    .parse::<u64>()
                    .map_err(|_| "--seed requires a non-negative integer (u64)")?;
                seed_set = true;
            }
            "--stop" => {
                gen.stop_sequences.push(utf8()?.to_string());
            }
            _ => return Err(format!("duplicate option {name}")),
        }
    }
    let model = model.ok_or("missing required option --model")?;
    if convert && other.is_none() {
        return Err("missing required option --output".into());
    }
    if generate {
        if !prompt_set {
            return Err("missing required option --prompt".into());
        }
        if gen.system.is_some() && !gen.chat {
            return Err("--system requires --chat".into());
        }
        if gen.chat && gen.force_bos.is_some() {
            return Err("--add-bos / --no-bos cannot be combined with --chat".into());
        }
        if gen.weight_residency == WeightResidencyPolicy::Mapped && !gen.allow_experimental_mapped {
            return Err(
                "weight residency policy 'mapped' is experimental and pending explicit maintainer safety approval (see validation/runtime-5d4/mapped-storage-safety-review.md); use 'resident', 'streaming', or 'hybrid', or pass --allow-experimental-mapped to opt in explicitly".into(),
            );
        }
    }
    Ok(Some(CommandArgs::Model(Box::new(Arguments {
        command,
        model,
        other,
        options,
        generate: gen,
    }))))
}

fn run(args: Arguments) -> Result<(), Box<dyn std::error::Error>> {
    let Arguments {
        command,
        model,
        other,
        options,
        generate,
    } = args;

    if command == "generate" {
        return run_generate(model, options, generate);
    }

    let mut out = io::stdout().lock();
    if command == "validate" {
        if let Some(source) = &other {
            let report = checkpoint::verify(source, &model, &options)?;
            writeln!(
                out,
                "Valid RIF 1.1, {} tensors, {} bytes, exact checkpoint comparison passed",
                report.rif_tensors, report.rif_bytes
            )?;
            return Ok(());
        }
    }
    if command == "convert" {
        let report = checkpoint::convert(&model, &other.expect("parsed --output"), &options)?;
        writeln!(
            out,
            "Converted {} source tensors in {} shard(s) to {} RIF tensors, exact payload comparison passed",
            report.source_tensors, report.shard_count, report.rif_tensors,
        )?;
        let weight_format = if report.gguf_io.is_some() {
            "GGUF file"
        } else {
            "safetensors files"
        };
        writeln!(
            out,
            "Source {} bytes ({} in {weight_format}, {} payload), RIF {} bytes, {:.3} seconds",
            report.source_bytes,
            report.source_weight_file_bytes,
            report.source_payload_bytes,
            report.rif_bytes,
            report.elapsed.as_secs_f64(),
        )?;
        if let Some(io) = report.gguf_io {
            let source_architecture = match report.architecture.as_str() {
                "org.rif.dhir_moe" => "dhirmoe",
                other => other.strip_prefix("org.rif.").expect("native GGUF profile"),
            };
            writeln!(
                out,
                "GGUF architecture {source_architecture}, RIF profile {} revision {}",
                report.architecture, report.configuration_version,
            )?;
            writeln!(
                out,
                "GGUF snapshot {} bytes read and written; snapshot planning {} bytes/{} seeks, write {} bytes/{} seeks, verification {} bytes/{} seeks; staged RIF {} bytes written and read",
                report.source_bytes, io.planning.bytes, io.planning.seeks, io.writing.bytes,
                io.writing.seeks, io.verifying.bytes, io.verifying.seeks, report.rif_bytes,
            )?;
            if let Some(phases) = io.publication {
                let millis = |time: std::time::Duration| time.as_secs_f64() * 1000.0;
                writeln!(
                    out,
                    "GGUF timings ms: capture={:.3} plan={:.3} write={:.3} sync={:.3} verify={:.3} publish={:.3} write_rows={:.3} verify_rows={:.3} plan_seeks={:.3} write_seeks={:.3} verify_seeks={:.3}",
                    millis(io.capture_time), millis(io.planning_time), millis(phases.writing),
                    millis(phases.syncing), millis(phases.verifying), millis(phases.publishing),
                    millis(io.writing.row_time), millis(io.verifying.row_time),
                    millis(io.planning.seek_time), millis(io.writing.seek_time),
                    millis(io.verifying.seek_time),
                )?;
            }
        }
        return Ok(());
    }
    let model =
        RifReader::open_with_limits(&model, options.limits, options.snapshot_dir.as_deref())
            .map_err(|error| format!("{model:?}: {error}"))?;
    let index = model.index();
    if command == "validate" {
        writeln!(
            out,
            "Valid RIF 1.1, {} tensors, {} bytes",
            index.tensors().len(),
            index.file_len()
        )?;
        return Ok(());
    }
    let metadata = index.metadata();
    writeln!(out, "RIF 1.1, {} bytes", index.file_len())?;
    writeln!(
        out,
        "Architecture {:?}, configuration version {}",
        metadata.architecture, metadata.configuration_version
    )?;
    if let Ok(profile) = Profile::resolve(index) {
        if let Ok(cfg) = DecoderConfig::from_index(profile, index) {
            if let Ok(plan) = ExecutionPlan::from_index(index, &cfg) {
                let stream_cfg = WeightResidencyConfig::streaming(u64::MAX);
                let min_stream_budget = plan
                    .budget_requirements(&stream_cfg)
                    .map(|r| r.selected_min_feasible_bytes)
                    .unwrap_or(0);
                if let Some(moe) = cfg.moe() {
                    let mut expert_encs = std::collections::BTreeMap::<&'static str, usize>::new();
                    for spec in plan.owners.values() {
                        if spec.role_category.is_expert() {
                            *expert_encs.entry(spec.encoding.name()).or_insert(0) += 1;
                        }
                    }
                    let exp_enc_list = expert_encs
                        .into_iter()
                        .map(|(k, v)| format!("{k}:{v}"))
                        .collect::<Vec<_>>()
                        .join(",");
                    writeln!(
                        out,
                        "Execution: sparse MoE ({} layers, {} experts/layer, top-{} active, expert_intermediate={}, router={:?}/{:?}, normalize_topk={}, scale={})",
                        cfg.layer_count,
                        moe.expert_count,
                        moe.experts_per_token,
                        moe.expert_intermediate_size,
                        moe.routing.function,
                        moe.routing.selection,
                        moe.routing.normalize_topk_weights,
                        moe.routing.scale,
                    )?;
                    writeln!(
                        out,
                        "Weights: total_unique={} bytes (shared={} bytes, router={} bytes, experts={} bytes), expert_encodings=[{exp_enc_list}], min_feasible_streaming_budget={min_stream_budget} bytes",
                        plan.total_unique_weight_bytes,
                        plan.shared_model_weight_bytes,
                        plan.router_weight_bytes,
                        plan.total_expert_weight_bytes,
                    )?;
                } else {
                    writeln!(
                        out,
                        "Execution: dense Transformer ({} layers, hidden={}, intermediate={})",
                        cfg.layer_count, cfg.hidden_size, cfg.intermediate_size,
                    )?;
                    writeln!(
                        out,
                        "Weights: total_unique={} bytes, min_feasible_streaming_budget={min_stream_budget} bytes",
                        plan.total_unique_weight_bytes,
                    )?;
                }
            }
        }
    }
    match index
        .sections()
        .iter()
        .find(|section| section.id == TOKENIZER)
    {
        Some(section) => writeln!(
            out,
            "Tokenizer section present ({} bytes). Execution compatibility unchecked.",
            section.len
        )?,
        None => writeln!(out, "Tokenizer section absent.")?,
    }
    if let Some(section) = index
        .sections()
        .iter()
        .find(|section| section.id == CHAT_TEMPLATES)
    {
        writeln!(
            out,
            "Chat template section present ({} bytes).",
            section.len
        )?;
    }
    if let Some(section) = index
        .sections()
        .iter()
        .find(|section| section.id == GENERATION_DEFAULTS)
    {
        writeln!(
            out,
            "Generation defaults section present ({} bytes).",
            section.len
        )?;
    }
    writeln!(
        out,
        "Configuration {:?}",
        serde_json::to_string(&metadata.configuration)?
    )?;
    writeln!(
        out,
        "Provenance {:?}",
        serde_json::to_string(&metadata.provenance)?
    )?;
    writeln!(out, "SECTION\tREQUIRED\tOFFSET\tBYTES")?;
    for section in index.sections() {
        writeln!(
            out,
            "{:#x}\t{}\t{}\t{}",
            section.id, section.required, section.offset, section.len
        )?;
    }
    writeln!(
        out,
        "ID\tNAME\tDTYPE\tSHAPE\tENCODING\tLAYOUT\tPAYLOAD\tSHARED_WITH\tENCODING_NAME"
    )?;
    for tensor in index.tensors() {
        writeln!(
            out,
            "{}\t{:?}\t{}\t{:?}\t{}\t{}\t{:?}\t{:?}\t{}",
            tensor.id,
            tensor.name,
            tensor.dtype,
            tensor.shape,
            tensor.encoding,
            tensor.layout,
            tensor.payload,
            tensor.shared_with,
            tensor.storage_encoding()?.name()
        )?;
    }
    Ok(())
}

fn run_generate(
    model_path: PathBuf,
    options: checkpoint::Options,
    gen: GenerateOptions,
) -> Result<(), Box<dyn std::error::Error>> {
    if gen.backend == GenerateBackend::Vulkan {
        return run_generate_vulkan(VulkanGenerateRequest {
            model_path,
            options,
            device: gen.device,
            allow_software_vulkan: gen.allow_software_vulkan,
            gpu_memory_budget: gen.gpu_memory_budget,
            max_kv_cache_bytes: gen
                .kv_cache_budget_explicit
                .then_some(gen.max_kv_cache_bytes),
            max_context: gen.max_context,
            weight_residency: gen.weight_residency,
            max_weight_bytes: gen.weight_budget_explicit.then_some(gen.max_weight_bytes),
            vulkan_validation: gen.vulkan_validation,
            vulkan_subgroup: gen.vulkan_subgroup,
            prompt: gen.prompt,
            system: gen.system,
            chat: gen.chat,
            force_bos: gen.force_bos,
            max_new_tokens: gen.max_new_tokens,
            uncached: gen.uncached,
            temperature: gen.temperature,
            top_k: gen.top_k,
            top_p: gen.top_p,
            repetition_penalty: gen.repetition_penalty,
            seed: gen.seed,
            stop_sequences: gen.stop_sequences,
            ignore_eos: gen.ignore_eos,
            show_special_tokens: gen.show_special_tokens,
            stream: gen.stream,
        });
    }

    // 1. Model file open + RIF 1.1 container validation (single private snapshot).
    let t_load = Instant::now();
    let mut reader =
        RifReader::open_with_limits(&model_path, options.limits, options.snapshot_dir.as_deref())
            .map_err(|error| format!("{model_path:?}: {error}"))?;
    let load_s = t_load.elapsed().as_secs_f64();

    // 2. Prepare phase: tokenizer load/validation + backend preflight + weight upload.
    let t_prep = Instant::now();
    let t_tok = Instant::now();
    let tokenizer = Tokenizer::from_rif(&mut reader)?;
    let tok_prep_s = t_tok.elapsed().as_secs_f64();

    let t_weights = Instant::now();
    let backend = CpuBackend::try_with_config(CpuBackendConfig {
        max_weight_bytes: gen.max_weight_bytes,
        max_context_len: gen
            .max_context
            .unwrap_or(CpuReferenceConfig::default().max_context_len)
            .max(CpuReferenceConfig::default().max_context_len),
        max_kv_cache_bytes: gen.max_kv_cache_bytes,
        execution_mode: gen.cpu_mode,
        tier_override: None,
        threads: gen.threads,
        decode_threads: gen.decode_threads,
        prefill_threads: gen.prefill_threads,
        ..CpuBackendConfig::default()
    })?;
    let mut residency_cfg = match gen.weight_residency {
        WeightResidencyPolicy::Resident => WeightResidencyConfig::resident(),
        WeightResidencyPolicy::Mapped => WeightResidencyConfig::mapped(),
        WeightResidencyPolicy::Streaming => WeightResidencyConfig::streaming(gen.max_weight_bytes),
        WeightResidencyPolicy::Hybrid => WeightResidencyConfig::hybrid(gen.max_weight_bytes)
            .with_hybrid_cache_policy(gen.hybrid_cache_policy),
    };
    if gen.weight_budget_explicit {
        residency_cfg = residency_cfg.with_budget(gen.max_weight_bytes);
    }
    if let Some(depth) = gen.weight_prefetch_depth {
        residency_cfg = residency_cfg.with_prefetch_depth(depth);
    }
    let model = DecoderModel::load_from_reader_with_residency(reader, &residency_cfg, backend)?;
    let weight_prep_s = t_weights.elapsed().as_secs_f64();
    let prep_s = t_prep.elapsed().as_secs_f64();

    let prompt_input = if gen.chat {
        let mut messages = Vec::new();
        if let Some(sys) = gen.system {
            messages.push(ChatMessage::system(sys));
        }
        messages.push(ChatMessage::user(gen.prompt));
        PromptInput::Chat {
            messages,
            add_generation_prompt: true,
        }
    } else {
        PromptInput::Raw {
            prompt: gen.prompt,
            force_bos: gen.force_bos,
        }
    };

    let eos_token_ids = if gen.ignore_eos {
        Vec::new()
    } else {
        tokenizer.special_tokens().eos_token_ids.clone()
    };

    let config = GenerationConfig {
        sampling: SamplingConfig {
            temperature: gen.temperature,
            top_k: gen.top_k,
            top_p: gen.top_p,
            repetition_penalty: gen.repetition_penalty,
            seed: gen.seed,
        },
        stop: StopConfig {
            max_new_tokens: gen.max_new_tokens,
            eos_token_ids,
            stop_sequences: gen.stop_sequences,
            max_context_len: gen.max_context,
        },
        skip_special_tokens: !gen.show_special_tokens,
        execution_mode: if gen.uncached {
            GenerationExecutionMode::UncachedReference
        } else {
            GenerationExecutionMode::Cached
        },
        kv_cache: None,
    };

    let mut stdout = io::stdout().lock();
    let result = generate_streaming(&model, &tokenizer, &prompt_input, &config, |chunk| {
        if gen.stream {
            stdout
                .write_all(chunk.as_bytes())
                .and_then(|()| stdout.flush())
                .map_err(|e| format!("stdout write failed: {e}"))?;
        }
        Ok(())
    })?;

    if !gen.stream {
        stdout.write_all(result.generated_text.as_bytes())?;
    }
    if !result.generated_text.is_empty() && !result.generated_text.ends_with('\n') {
        writeln!(stdout)?;
    }
    stdout.flush()?;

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
    let mut stderr = io::stderr().lock();
    let krep = model.backend().kernel_report();
    let phys_kind = if krep.capabilities.physical_cores_exact {
        "exact"
    } else {
        "est"
    };
    let int_dot_encs: Vec<&str> = krep
        .supported_int_dot_encodings
        .iter()
        .map(|e| e.name())
        .collect();
    writeln!(
        stderr,
        "[engine] cpu: arch={} mode={} tier={} best_hw_tier={} int_dot_active={} supported_int_dot=[{}] threads_cfg={} workers={} bg_threads={} decode_threads={} prefill_threads={} physical_cores={}({}) logical_threads={} kv_layout={} attn_algo={} attn_tile={} grouped_proj={} features=[{}] int_dot_calls={} exact_simd_calls={} scalar_calls={} dense_exact_calls={} int_dot_fallbacks={} act_pack_calls={} act_pack_reuses={} transformed_weight_bytes={} peak_temp_buffer_bytes={} peak_temp_act_quant_bytes={} peak_worker_scratch_bytes={} peak_attn_scratch_bytes={} rope_table_bytes={} buffer_pool_peak_bytes={}",
        krep.capabilities.arch,
        krep.execution_mode,
        krep.active_tier,
        krep.capabilities.best_hardware_tier,
        krep.int_dot_active,
        int_dot_encs.join(","),
        krep.configured_threads,
        krep.worker_count,
        krep.background_threads,
        krep.decode_threads,
        krep.prefill_threads,
        krep.capabilities.physical_cores,
        phys_kind,
        krep.capabilities.logical_threads,
        krep.kv_cache_layout,
        krep.attention_algorithm,
        krep.attention_tile_size,
        krep.grouped_projections_enabled,
        krep.capabilities.runtime_feature_names().join(","),
        krep.quant_int_dot_calls,
        krep.quant_exact_simd_calls,
        krep.quant_scalar_calls,
        krep.dense_exact_calls,
        krep.int_dot_fallback_to_exact_calls,
        krep.activation_pack_calls,
        krep.activation_pack_reuses,
        krep.transformed_weight_bytes,
        krep.peak_temp_buffer_bytes,
        krep.peak_temp_act_quant_bytes,
        krep.peak_worker_scratch_bytes,
        krep.peak_attention_scratch_bytes,
        krep.rope_table_bytes,
        krep.buffer_pool_peak_bytes,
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
    let encoding_list = model
        .weight_encoding_summary()
        .iter()
        .map(|s| format!("{}:{}", s.encoding.name(), s.owner_count))
        .collect::<Vec<_>>()
        .join(",");
    writeln!(
        stderr,
        "[engine] weights: unique_owners={} unique_bytes={} dense_bytes={} quantized_bytes={} encodings=[{encoding_list}] tied={}",
        model.unique_owner_count(),
        model.unique_weight_bytes(),
        model.dense_weight_bytes(),
        model.quantized_weight_bytes(),
        model.config().tied_embeddings,
    )?;
    let rstats = model.residency_stats();
    writeln!(
        stderr,
        "[engine] residency: requested={} selected={} cache_policy={} source={} granularity={} range_emb={} tiled_vocab={} vocab_tile_rows={} prefetch_depth={} total_weight_bytes={} min_feasible_budget={} budget_bytes={} peak_resident_bytes={} pinned_bytes={} pinned_layers={} cached_bytes={} prefetched_bytes={} peak_io_buf_bytes={} mapped_virtual_bytes={} bytes_read={} cache_hits={} cache_misses={} evictions={} prefetch_hits={} prefetch_hit_rate={:.1}% fg_load_ms={:.2} prefetch_wait_ms={:.2} overlapped_io_ms={:.2} snapshot_s={:.4} validate_s={:.4}",
        rstats.requested_policy,
        rstats.selected_policy,
        rstats.hybrid_cache_policy,
        rstats.source_kind,
        rstats.layer_granularity,
        rstats.range_embedding_enabled,
        rstats.tiled_vocab_active,
        rstats.vocab_tile_rows,
        rstats.effective_prefetch_depth,
        rstats.total_model_weight_bytes,
        rstats.minimum_feasible_budget_bytes,
        rstats.configured_budget_bytes,
        rstats.peak_explicitly_resident_bytes,
        rstats.permanently_resident_bytes,
        rstats.pinned_layer_count,
        rstats.evictable_cached_bytes,
        rstats.prefetched_bytes,
        rstats.peak_io_buffer_bytes,
        rstats.mapped_virtual_bytes,
        rstats.user_space_bytes_read,
        rstats.cache_hits,
        rstats.cache_misses,
        rstats.evictions,
        rstats.prefetch_hits,
        rstats.prefetch_hit_rate_pct(),
        rstats.foreground_load_ns as f64 / 1e6,
        rstats.prefetch_wait_ns as f64 / 1e6,
        rstats.overlapped_io_ns as f64 / 1e6,
        rstats.open_timings.snapshot_creation.as_secs_f64(),
        rstats.open_timings.validation.as_secs_f64(),
    )?;
    if let Some(mstats) = model.moe_stats() {
        writeln!(
            stderr,
            "[engine] moe: experts={} top_k={} layers_invoked={} tokens_routed={} assignments={} expert_ffns_executed={} unused_experts_skipped={} expert_param_bytes_processed={} shared_weight_bytes={} router_weight_bytes={} total_expert_weight_bytes={} resident_expert_bytes={} peak_resident_expert_bytes={} expert_cache_hits={} expert_cache_misses={} expert_hit_rate={:.1}% expert_byte_hit_rate={:.1}% expert_evictions={} expert_storage_reads={} expert_acq_ms={:.2} expert_prefetch_wait_ms={:.2} router_ms={:.2} topk_ms={:.2} dispatch_ms={:.2} compute_ms={:.2} agg_ms={:.2} peak_routing_buf_bytes={} peak_gather_scatter_bytes={} peak_accum_buf_bytes={}",
            mstats.expert_count,
            mstats.experts_per_token,
            mstats.moe_layer_invocations,
            mstats.tokens_routed,
            mstats.total_expert_assignments,
            mstats.expert_ffns_executed,
            mstats.unused_experts_skipped,
            mstats.expert_param_bytes_processed,
            rstats.shared_model_weight_bytes,
            rstats.router_weight_bytes,
            rstats.total_expert_weight_bytes,
            rstats.currently_resident_expert_bytes,
            rstats.peak_resident_expert_bytes,
            rstats.expert_cache_hits,
            rstats.expert_cache_misses,
            rstats.expert_cache_hit_rate_pct(),
            rstats.expert_byte_hit_rate_pct(),
            rstats.expert_evictions,
            rstats.expert_storage_bytes_read,
            rstats.expert_acquisition_ns as f64 / 1e6,
            rstats.expert_prefetch_wait_ns as f64 / 1e6,
            mstats.router_projection_ns as f64 / 1e6,
            mstats.topk_selection_ns as f64 / 1e6,
            mstats.token_dispatch_ns as f64 / 1e6,
            mstats.expert_compute_ns as f64 / 1e6,
            mstats.expert_aggregation_ns as f64 / 1e6,
            mstats.peak_routing_buffer_bytes,
            mstats.peak_gather_scatter_buffer_bytes,
            mstats.peak_expert_accum_buffer_bytes,
        )?;
    }
    if let Some(stats) = result.kv_cache_stats {
        writeln!(
            stderr,
            "[engine] kv_cache: seq_len={} capacity={} max_capacity={} utilized_bytes={} allocated_bytes={} budget_bytes={}",
            stats.seq_len,
            stats.capacity_tokens,
            stats.max_capacity_tokens,
            stats.utilized_bytes,
            stats.allocated_bytes,
            stats.budget_bytes,
        )?;
    }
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
    writeln!(
        stderr,
        "[engine] timing: load_s={load_s:.4} prepare_s={prep_s:.4} (tokenizer_s={tok_prep_s:.4} weights_s={weight_prep_s:.4}) tokenize_s={:.6} prefill_s={prefill_s:.4} prefill_tok_per_s={prefill_tok_per_s:.2} first_token_s={:.4} decode_s={decode_s:.4} decode_steps={} decode_ms_per_tok={decode_ms_per_tok:.2} decode_tok_per_s={decode_tok_per_s:.2} generate_s={gen_s:.4} tok_per_s={tok_per_s:.2}",
        result.timings.prompt_tokenize.as_secs_f64(),
        result.timings.first_token.map_or(0.0, |d| d.as_secs_f64()),
        result.timings.decode_steps,
    )?;
    Ok(())
}

fn main() -> ExitCode {
    let args = match parse() {
        Ok(Some(args)) => args,
        Ok(None) => {
            println!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        Err(error) => {
            eprintln!("engine: {error}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    let result = match args {
        CommandArgs::Model(m) => run(*m),
        CommandArgs::Devices(opts) => run_devices(opts),
        CommandArgs::GpuInspect(opts) => run_gpu_inspect(opts),
        CommandArgs::GpuSelfTest(opts) => run_gpu_self_test(opts),
        CommandArgs::GpuBenchmark(opts) => run_gpu_benchmark(opts),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("engine: {:?}", error.to_string());
            ExitCode::FAILURE
        }
    }
}
