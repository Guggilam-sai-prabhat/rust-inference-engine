//! Portable runtime CPU feature detection with safe scalar fallback.
//!
//! Runtime Milestone 5A establishes the detection and dispatch-tier selection
//! contract while keeping all execution on the verified scalar reference
//! kernels (`SimdTier::Scalar`). Subsequent milestones (5B–5E) will bind SIMD
//! and multithreaded kernel implementations to the detected tiers.
//!
//! Uses only safe `std::arch::is_*_feature_detected!` runtime queries and
//! compile-time `cfg!(target_feature = ...)` checks, preserving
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
    pub x86_runtime: X86Features,
    pub x86_compiled: X86Features,
    pub aarch64_runtime: Aarch64Features,
    pub aarch64_compiled: Aarch64Features,
    /// Best SIMD kernel tier supported by the host hardware at runtime.
    pub best_hardware_tier: SimdTier,
    /// Highest SIMD tier compiled into the binary baseline (`cfg!(target_feature)`).
    pub compiled_baseline_tier: SimdTier,
    /// Active execution tier used by the current backend instance.
    /// In Runtime 5A, this is always `SimdTier::Scalar` (reference mode).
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
        let x86_runtime = X86Features::detect_runtime();
        let x86_compiled = X86Features::detect_compiled();
        let aarch64_runtime = Aarch64Features::detect_runtime();
        let aarch64_compiled = Aarch64Features::detect_compiled();

        let best_hardware_tier = select_tier(arch, x86_runtime, aarch64_runtime);
        let compiled_baseline_tier = select_tier(arch, x86_compiled, aarch64_compiled);

        Self {
            arch,
            logical_threads,
            x86_runtime,
            x86_compiled,
            aarch64_runtime,
            aarch64_compiled,
            best_hardware_tier,
            compiled_baseline_tier,
            // Runtime 5A does not enable SIMD kernels yet; scalar reference remains active.
            active_tier: SimdTier::Scalar,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runtime_detection_always_supports_scalar_and_positive_threads() {
        let caps = CpuCapabilities::detect();
        assert!(caps.logical_threads >= 1);
        assert!(caps.supports_tier(SimdTier::Scalar));
        assert!(caps.supports_tier(caps.best_hardware_tier));
        assert_eq!(caps.active_tier, SimdTier::Scalar);
        assert_eq!(
            caps.resolve_tier(SimdTier::Scalar, false),
            Some(SimdTier::Scalar)
        );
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
