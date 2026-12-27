//! Portable runtime CPU feature and topology detection with safe scalar fallback.
//!
//! Uses only safe `std::arch::is_*_feature_detected!` runtime queries,
//! compile-time `cfg!(target_feature = ...)` checks, and safe OS topology reads
//! (Linux sysfs / `/proc/cpuinfo` with conservative SMT-aware fallback on
//! platforms without a safe topology file interface), preserving
//! `#![forbid(unsafe_code)]`.

use std::fmt;
use std::sync::OnceLock;

/// Target CPU architecture family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CpuArch {
    X86_64,
    Aarch64,
    Other(&'static str),
}

impl CpuArch {
    pub const fn current() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            Self::X86_64
        }
        #[cfg(target_arch = "aarch64")]
        {
            Self::Aarch64
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Self::Other(std::env::consts::ARCH)
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::X86_64 => "x86_64",
            Self::Aarch64 => "aarch64",
            Self::Other(name) => name,
        }
    }
}

impl fmt::Display for CpuArch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Ordered CPU kernel dispatch tier from universal scalar fallback to
/// architecture-specific SIMD instruction sets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SimdTier {
    /// Portable scalar FP32 reference kernels (always available).
    Scalar,
    /// x86_64 SSE4.2 (128-bit SIMD baseline above x86-64-v1).
    X86Sse42,
    /// x86_64 AVX2 + FMA (256-bit FP32/INT SIMD without hardware F16C).
    X86Avx2Fma,
    /// x86_64 AVX2 + FMA + F16C (Haswell / x86-64-v3 class; hardware f16->f32).
    X86Avx2FmaF16c,
    /// x86_64 AVX-512 (F + BW + VL + DQ; 512-bit SIMD).
    X86Avx512,
    /// x86_64 AVX-512 + VNNI (512-bit SIMD with 8-bit dot-product instructions).
    X86Avx512Vnni,
    /// AArch64 NEON (128-bit ASIMD baseline).
    Aarch64Neon,
    /// AArch64 NEON + FP16 + SDOT/UDOT (`dotprod`).
    Aarch64NeonDotProd,
}

impl SimdTier {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::X86Sse42 => "x86_64-sse4.2",
            Self::X86Avx2Fma => "x86_64-avx2-fma",
            Self::X86Avx2FmaF16c => "x86_64-avx2-fma-f16c",
            Self::X86Avx512 => "x86_64-avx512",
            Self::X86Avx512Vnni => "x86_64-avx512-vnni",
            Self::Aarch64Neon => "aarch64-neon",
            Self::Aarch64NeonDotProd => "aarch64-neon-dotprod",
        }
    }

    /// Logical FP32 SIMD vector width in lanes for this tier.
    pub const fn f32_lanes(self) -> usize {
        match self {
            Self::Scalar => 1,
            Self::X86Sse42 | Self::Aarch64Neon | Self::Aarch64NeonDotProd => 4,
            Self::X86Avx2Fma | Self::X86Avx2FmaF16c => 8,
            Self::X86Avx512 | Self::X86Avx512Vnni => 16,
        }
    }
}

impl fmt::Display for SimdTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Runtime-detected x86_64 ISA feature flags relevant to inference kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct X86Features {
    pub sse2: bool,
    pub sse3: bool,
    pub ssse3: bool,
    pub sse4_1: bool,
    pub sse4_2: bool,
    pub avx: bool,
    pub avx2: bool,
    pub fma: bool,
    pub f16c: bool,
    pub bmi1: bool,
    pub bmi2: bool,
    pub avx512f: bool,
    pub avx512bw: bool,
    pub avx512vl: bool,
    pub avx512dq: bool,
    pub avx512vnni: bool,
}

impl X86Features {
    pub fn detect_runtime() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            Self {
                sse2: std::arch::is_x86_feature_detected!("sse2"),
                sse3: std::arch::is_x86_feature_detected!("sse3"),
                ssse3: std::arch::is_x86_feature_detected!("ssse3"),
                sse4_1: std::arch::is_x86_feature_detected!("sse4.1"),
                sse4_2: std::arch::is_x86_feature_detected!("sse4.2"),
                avx: std::arch::is_x86_feature_detected!("avx"),
                avx2: std::arch::is_x86_feature_detected!("avx2"),
                fma: std::arch::is_x86_feature_detected!("fma"),
                f16c: std::arch::is_x86_feature_detected!("f16c"),
                bmi1: std::arch::is_x86_feature_detected!("bmi1"),
                bmi2: std::arch::is_x86_feature_detected!("bmi2"),
                avx512f: std::arch::is_x86_feature_detected!("avx512f"),
                avx512bw: std::arch::is_x86_feature_detected!("avx512bw"),
                avx512vl: std::arch::is_x86_feature_detected!("avx512vl"),
                avx512dq: std::arch::is_x86_feature_detected!("avx512dq"),
                avx512vnni: std::arch::is_x86_feature_detected!("avx512vnni"),
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            Self::default()
        }
    }

    pub const fn detect_compiled() -> Self {
        Self {
            sse2: cfg!(target_feature = "sse2"),
            sse3: cfg!(target_feature = "sse3"),
            ssse3: cfg!(target_feature = "ssse3"),
            sse4_1: cfg!(target_feature = "sse4.1"),
            sse4_2: cfg!(target_feature = "sse4.2"),
            avx: cfg!(target_feature = "avx"),
            avx2: cfg!(target_feature = "avx2"),
            fma: cfg!(target_feature = "fma"),
            f16c: cfg!(target_feature = "f16c"),
            bmi1: cfg!(target_feature = "bmi1"),
            bmi2: cfg!(target_feature = "bmi2"),
            avx512f: cfg!(target_feature = "avx512f"),
            avx512bw: cfg!(target_feature = "avx512bw"),
            avx512vl: cfg!(target_feature = "avx512vl"),
            avx512dq: cfg!(target_feature = "avx512dq"),
            avx512vnni: cfg!(target_feature = "avx512vnni"),
        }
    }

    /// Return the list of enabled feature names in canonical order.
    pub fn enabled_names(self) -> Vec<&'static str> {
        let mut names = Vec::new();
        let entries = [
            ("sse2", self.sse2),
            ("sse3", self.sse3),
            ("ssse3", self.ssse3),
            ("sse4.1", self.sse4_1),
            ("sse4.2", self.sse4_2),
            ("avx", self.avx),
            ("avx2", self.avx2),
            ("fma", self.fma),
            ("f16c", self.f16c),
            ("bmi1", self.bmi1),
            ("bmi2", self.bmi2),
            ("avx512f", self.avx512f),
            ("avx512bw", self.avx512bw),
            ("avx512vl", self.avx512vl),
            ("avx512dq", self.avx512dq),
            ("avx512vnni", self.avx512vnni),
        ];
        for (name, enabled) in entries {
            if enabled {
                names.push(name);
            }
        }
        names
    }
}

/// Runtime-detected AArch64 ISA feature flags relevant to inference kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Aarch64Features {
    pub neon: bool,
    pub fp16: bool,
    pub dotprod: bool,
    pub i8mm: bool,
    pub sve: bool,
}

impl Aarch64Features {
    pub fn detect_runtime() -> Self {
        #[cfg(target_arch = "aarch64")]
        {
            Self {
                neon: std::arch::is_aarch64_feature_detected!("neon"),
                fp16: std::arch::is_aarch64_feature_detected!("fp16"),
                dotprod: std::arch::is_aarch64_feature_detected!("dotprod"),
                i8mm: std::arch::is_aarch64_feature_detected!("i8mm"),
                sve: std::arch::is_aarch64_feature_detected!("sve"),
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            Self::default()
        }
    }

    pub const fn detect_compiled() -> Self {
        Self {
            neon: cfg!(target_feature = "neon"),
            fp16: cfg!(target_feature = "fp16"),
            dotprod: cfg!(target_feature = "dotprod"),
            i8mm: cfg!(target_feature = "i8mm"),
            sve: cfg!(target_feature = "sve"),
        }
    }

    pub fn enabled_names(self) -> Vec<&'static str> {
        let mut names = Vec::new();
        let entries = [
            ("neon", self.neon),
            ("fp16", self.fp16),
            ("dotprod", self.dotprod),
            ("i8mm", self.i8mm),
            ("sve", self.sve),
        ];
        for (name, enabled) in entries {
            if enabled {
                names.push(name);
            }
        }
        names
    }
}

/// Portable runtime CPU capability snapshot with guaranteed scalar fallback.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CpuCapabilities {
    pub arch: CpuArch,
    pub logical_threads: usize,
    /// Detected (or conservatively estimated) physical CPU core count (`>= 1`).
    pub physical_cores: usize,
    /// `true` when `physical_cores` was read directly from OS hardware topology
    /// (e.g. Linux sysfs / `/proc/cpuinfo`); `false` when conservatively
    /// estimated from `logical_threads` under `#![forbid(unsafe_code)]`.
    pub physical_cores_exact: bool,
    pub x86_runtime: X86Features,
    pub x86_compiled: X86Features,
    pub aarch64_runtime: Aarch64Features,
    pub aarch64_compiled: Aarch64Features,
    /// Best SIMD kernel tier supported by the host hardware at runtime.
    pub best_hardware_tier: SimdTier,
    /// Highest SIMD tier compiled into the binary baseline (`cfg!(target_feature)`).
    pub compiled_baseline_tier: SimdTier,
    /// Active execution tier used by the current backend instance.
    pub active_tier: SimdTier,
}

static DETECTED_CAPABILITIES: OnceLock<CpuCapabilities> = OnceLock::new();

impl CpuCapabilities {
    /// Detect host CPU capabilities once per process and cache the result.
    pub fn detect() -> &'static Self {
        DETECTED_CAPABILITIES.get_or_init(Self::detect_uncached)
    }

    /// Perform fresh runtime CPU feature detection without consulting the cache.
    pub fn detect_uncached() -> Self {
        let arch = CpuArch::current();
        let logical_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let (physical_cores, physical_cores_exact) = detect_physical_cores(arch, logical_threads);
        let x86_runtime = X86Features::detect_runtime();
        let x86_compiled = X86Features::detect_compiled();
        let aarch64_runtime = Aarch64Features::detect_runtime();
        let aarch64_compiled = Aarch64Features::detect_compiled();

        let best_hardware_tier = select_tier(arch, x86_runtime, aarch64_runtime);
        let compiled_baseline_tier = select_tier(arch, x86_compiled, aarch64_compiled);

        Self {
            arch,
            logical_threads,
            physical_cores,
            physical_cores_exact,
            x86_runtime,
            x86_compiled,
            aarch64_runtime,
            aarch64_compiled,
            best_hardware_tier,
            compiled_baseline_tier,
            active_tier: SimdTier::Scalar,
        }
    }

    /// Physical-core-aware default thread count for CPU inference.
    ///
    /// Defaults to physical cores (clamped to `1..=logical_threads`) to avoid
    /// SMT cache thrashing and memory-channel contention during bandwidth-bound
    /// token decoding while capturing full physical-core compute scaling.
    pub const fn recommended_default_threads(&self) -> usize {
        if self.physical_cores == 0 {
            1
        } else if self.physical_cores > self.logical_threads {
            if self.logical_threads == 0 {
                1
            } else {
                self.logical_threads
            }
        } else {
            self.physical_cores
        }
    }

    /// Deterministic scalar-only capability descriptor for reference verification,
    /// cross-platform testing, and explicit `--scalar` fallback mode.
    pub fn scalar_fallback() -> Self {
        let mut caps = Self::detect().clone();
        caps.active_tier = SimdTier::Scalar;
        caps
    }

    /// Check whether `tier` is supported by the runtime hardware features recorded
    /// in this capability snapshot. `SimdTier::Scalar` is always supported.
    pub fn supports_tier(&self, tier: SimdTier) -> bool {
        match tier {
            SimdTier::Scalar => true,
            SimdTier::X86Sse42 => self.arch == CpuArch::X86_64 && self.x86_runtime.sse4_2,
            SimdTier::X86Avx2Fma => {
                self.arch == CpuArch::X86_64 && self.x86_runtime.avx2 && self.x86_runtime.fma
            }
            SimdTier::X86Avx2FmaF16c => {
                self.arch == CpuArch::X86_64
                    && self.x86_runtime.avx2
                    && self.x86_runtime.fma
                    && self.x86_runtime.f16c
            }
            SimdTier::X86Avx512 => {
                self.arch == CpuArch::X86_64
                    && self.x86_runtime.avx512f
                    && self.x86_runtime.avx512bw
                    && self.x86_runtime.avx512vl
                    && self.x86_runtime.avx512dq
            }
            SimdTier::X86Avx512Vnni => {
                self.supports_tier(SimdTier::X86Avx512) && self.x86_runtime.avx512vnni
            }
            SimdTier::Aarch64Neon => self.arch == CpuArch::Aarch64 && self.aarch64_runtime.neon,
            SimdTier::Aarch64NeonDotProd => {
                self.arch == CpuArch::Aarch64
                    && self.aarch64_runtime.neon
                    && self.aarch64_runtime.fp16
                    && self.aarch64_runtime.dotprod
            }
        }
    }

    /// Construct a dispatch plan resolving `requested` against hardware support,
    /// falling back to `SimdTier::Scalar` when unavailable if `allow_fallback` is true.
    pub fn resolve_tier(&self, requested: SimdTier, allow_fallback: bool) -> Option<SimdTier> {
        if self.supports_tier(requested) {
            Some(requested)
        } else if allow_fallback {
            Some(SimdTier::Scalar)
        } else {
            None
        }
    }

    /// Return the runtime-detected ISA feature names for the current architecture.
    pub fn runtime_feature_names(&self) -> Vec<&'static str> {
        match self.arch {
            CpuArch::X86_64 => self.x86_runtime.enabled_names(),
            CpuArch::Aarch64 => self.aarch64_runtime.enabled_names(),
            CpuArch::Other(_) => Vec::new(),
        }
    }

    /// Return the compile-time enabled ISA feature names for the current architecture.
    pub fn compiled_feature_names(&self) -> Vec<&'static str> {
        match self.arch {
            CpuArch::X86_64 => self.x86_compiled.enabled_names(),
            CpuArch::Aarch64 => self.aarch64_compiled.enabled_names(),
            CpuArch::Other(_) => Vec::new(),
        }
    }
}

/// Pure tier selection logic separated for deterministic unit testing across
/// simulated hardware profiles (including non-host architectures).
pub const fn select_tier(arch: CpuArch, x86: X86Features, aarch64: Aarch64Features) -> SimdTier {
    match arch {
        CpuArch::X86_64 => {
            let avx512 = x86.avx512f && x86.avx512bw && x86.avx512vl && x86.avx512dq;
            if avx512 && x86.avx512vnni {
                SimdTier::X86Avx512Vnni
            } else if avx512 {
                SimdTier::X86Avx512
            } else if x86.avx2 && x86.fma && x86.f16c {
                SimdTier::X86Avx2FmaF16c
            } else if x86.avx2 && x86.fma {
                SimdTier::X86Avx2Fma
            } else if x86.sse4_2 {
                SimdTier::X86Sse42
            } else {
                SimdTier::Scalar
            }
        }
        CpuArch::Aarch64 => {
            if aarch64.neon && aarch64.fp16 && aarch64.dotprod {
                SimdTier::Aarch64NeonDotProd
            } else if aarch64.neon {
                SimdTier::Aarch64Neon
            } else {
                SimdTier::Scalar
            }
        }
        CpuArch::Other(_) => SimdTier::Scalar,
    }
}

/// Detect physical core count safely under `#![forbid(unsafe_code)]`.
///
/// Returns `(physical_cores, exact)`. On Linux, reads sysfs CPU topology
/// (`physical_package_id`, `core_id`) with `/proc/cpuinfo` fallback for an
/// exact physical core count. On platforms without a safe topology file
/// interface (such as Windows without FFI), estimates physical cores on
/// SMT-capable `x86_64` hosts as `logical_threads / 2` when
/// `logical_threads >= 4 && logical_threads % 2 == 0` so auto-threading
/// avoids SMT oversubscription.
pub fn detect_physical_cores(arch: CpuArch, logical_threads: usize) -> (usize, bool) {
    let logical = logical_threads.max(1);

    #[cfg(target_os = "linux")]
    {
        if let Some(exact) = detect_linux_sysfs_physical_cores() {
            return (exact.clamp(1, logical), true);
        }
        if let Some(exact) = detect_linux_proc_cpuinfo_physical_cores() {
            return (exact.clamp(1, logical), true);
        }
    }

    (estimate_physical_cores(arch, logical), false)
}

/// Pure conservative physical-core estimator used when exact OS topology is
/// unavailable without `unsafe` FFI.
pub const fn estimate_physical_cores(arch: CpuArch, logical_threads: usize) -> usize {
    if logical_threads <= 1 {
        return 1;
    }
    match arch {
        CpuArch::X86_64 => {
            if logical_threads >= 4 && logical_threads % 2 == 0 {
                logical_threads / 2
            } else {
                logical_threads
            }
        }
        CpuArch::Aarch64 | CpuArch::Other(_) => logical_threads,
    }
}

#[cfg(target_os = "linux")]
fn detect_linux_sysfs_physical_cores() -> Option<usize> {
    use std::collections::BTreeSet;
    use std::fs;
    use std::path::Path;

    let cpu_root = Path::new("/sys/devices/system/cpu");
    let entries = fs::read_dir(cpu_root).ok()?;
    let mut cores = BTreeSet::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        let Some(suffix) = name_str.strip_prefix("cpu") else {
            continue;
        };
        if suffix.is_empty() || !suffix.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let path = entry.path();
        // Skip offline CPUs if an `online` attribute exists and reads "0".
        if let Ok(online) = fs::read_to_string(path.join("online")) {
            if online.trim() == "0" {
                continue;
            }
        }
        let topo = path.join("topology");
        let Ok(core_id) = fs::read_to_string(topo.join("core_id")) else {
            continue;
        };
        let pkg_id = fs::read_to_string(topo.join("physical_package_id"))
            .unwrap_or_else(|_| "0".to_string());
        if let (Ok(pkg), Ok(core)) = (pkg_id.trim().parse::<u32>(), core_id.trim().parse::<u32>()) {
            cores.insert((pkg, core));
        }
    }
    (!cores.is_empty()).then_some(cores.len())
}

#[cfg(target_os = "linux")]
fn detect_linux_proc_cpuinfo_physical_cores() -> Option<usize> {
    let text = std::fs::read_to_string("/proc/cpuinfo").ok()?;
    parse_proc_cpuinfo_physical_cores(&text)
}

#[cfg(any(target_os = "linux", test))]
fn parse_proc_cpuinfo_physical_cores(text: &str) -> Option<usize> {
    use std::collections::BTreeSet;

    let mut pairs = BTreeSet::new();
    let mut cur_pkg: Option<u32> = None;
    let mut cur_core: Option<u32> = None;
    let mut fallback_cpu_cores: Option<usize> = None;

    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            if let (Some(pkg), Some(core)) = (cur_pkg.take(), cur_core.take()) {
                pairs.insert((pkg, core));
            }
            continue;
        }
        let Some((key, val)) = trimmed.split_once(':') else {
            continue;
        };
        let key = key.trim();
        let val = val.trim();
        match key {
            "physical id" => cur_pkg = val.parse::<u32>().ok(),
            "core id" => cur_core = val.parse::<u32>().ok(),
            "cpu cores" if fallback_cpu_cores.is_none() => {
                fallback_cpu_cores = val.parse::<usize>().ok().filter(|&n| n > 0);
            }
            _ => {}
        }
    }
    if let (Some(pkg), Some(core)) = (cur_pkg, cur_core) {
        pairs.insert((pkg, core));
    }
    if !pairs.is_empty() {
        Some(pairs.len())
    } else {
        fallback_cpu_cores
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runtime_detection_always_supports_scalar_and_positive_threads() {
        let caps = CpuCapabilities::detect();
        assert!(caps.logical_threads >= 1);
        assert!(caps.physical_cores >= 1 && caps.physical_cores <= caps.logical_threads);
        assert!(
            caps.recommended_default_threads() >= 1
                && caps.recommended_default_threads() <= caps.logical_threads
        );
        assert!(caps.supports_tier(SimdTier::Scalar));
        assert!(caps.supports_tier(caps.best_hardware_tier));
        assert_eq!(caps.active_tier, SimdTier::Scalar);
        assert_eq!(
            caps.resolve_tier(SimdTier::Scalar, false),
            Some(SimdTier::Scalar)
        );
    }

    #[test]
    fn physical_core_estimator_and_proc_cpuinfo_parser_handle_smt() {
        assert_eq!(estimate_physical_cores(CpuArch::X86_64, 1), 1);
        assert_eq!(estimate_physical_cores(CpuArch::X86_64, 2), 2);
        assert_eq!(estimate_physical_cores(CpuArch::X86_64, 4), 2);
        assert_eq!(estimate_physical_cores(CpuArch::X86_64, 8), 4);
        assert_eq!(estimate_physical_cores(CpuArch::X86_64, 16), 8);
        assert_eq!(estimate_physical_cores(CpuArch::Aarch64, 8), 8);

        let sample = "\
processor\t: 0
physical id\t: 0
core id\t\t: 0
cpu cores\t: 4

processor\t: 1
physical id\t: 0
core id\t\t: 1
cpu cores\t: 4

processor\t: 2
physical id\t: 0
core id\t\t: 0
cpu cores\t: 4

processor\t: 3
physical id\t: 0
core id\t\t: 1
cpu cores\t: 4
";
        assert_eq!(parse_proc_cpuinfo_physical_cores(sample), Some(2));
    }

    #[test]
    fn tier_selection_respects_priority_and_scalar_fallback() {
        let empty_x86 = X86Features::default();
        let empty_arm = Aarch64Features::default();

        assert_eq!(
            select_tier(CpuArch::Other("riscv64"), empty_x86, empty_arm),
            SimdTier::Scalar
        );
        assert_eq!(
            select_tier(CpuArch::X86_64, empty_x86, empty_arm),
            SimdTier::Scalar
        );

        let haswell = X86Features {
            sse2: true,
            sse4_2: true,
            avx: true,
            avx2: true,
            fma: true,
            f16c: true,
            ..empty_x86
        };
        assert_eq!(
            select_tier(CpuArch::X86_64, haswell, empty_arm),
            SimdTier::X86Avx2FmaF16c
        );

        let avx2_no_f16c = X86Features {
            f16c: false,
            ..haswell
        };
        assert_eq!(
            select_tier(CpuArch::X86_64, avx2_no_f16c, empty_arm),
            SimdTier::X86Avx2Fma
        );

        let avx512_vnni = X86Features {
            avx512f: true,
            avx512bw: true,
            avx512vl: true,
            avx512dq: true,
            avx512vnni: true,
            ..haswell
        };
        assert_eq!(
            select_tier(CpuArch::X86_64, avx512_vnni, empty_arm),
            SimdTier::X86Avx512Vnni
        );

        let arm_dot = Aarch64Features {
            neon: true,
            fp16: true,
            dotprod: true,
            ..empty_arm
        };
        assert_eq!(
            select_tier(CpuArch::Aarch64, empty_x86, arm_dot),
            SimdTier::Aarch64NeonDotProd
        );

        // Unsupported tier falls back to Scalar when fallback is enabled, or None when strict.
        let mut caps = CpuCapabilities::scalar_fallback();
        caps.arch = CpuArch::X86_64;
        caps.x86_runtime = haswell;
        assert_eq!(caps.resolve_tier(SimdTier::X86Avx512Vnni, false), None);
        assert_eq!(
            caps.resolve_tier(SimdTier::X86Avx512Vnni, true),
            Some(SimdTier::Scalar)
        );
    }
}
