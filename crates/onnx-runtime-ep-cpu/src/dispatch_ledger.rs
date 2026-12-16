//! Bounded observations of actual native CPU dispatch decisions.
//!
//! Call sites supply the ISA their selected implementation actually uses;
//! the host's maximum capability is not evidence that a particular kernel ran.
//! Recording is disabled unless requested by the environment or [`enable`].
//! [`record_with`] keeps the disabled steady-state path to a relaxed load and
//! branch, without constructing evidence, querying a pool or allocating.

use core::fmt;
use core::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

/// Environment variable enabling actual route recording.
pub const LEDGER_ENV: &str = "NXRT_CPU_DISPATCH_LEDGER";

/// Kernel family whose implementation was selected by a live dispatch site.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum KernelFamily {
    /// Dense f32 `MatMul` / batched `MatMul`.
    MatMulF32,
    /// `Gemm` (alpha/beta/transpose/bias) in f32.
    GemmF32,
    /// Block-quantized `MatMulNBits` (int4 / int8, prefill and decode).
    MatMulNBits,
    /// `QLinearMatMul` / `MatMulInteger` u8×u8 and u8×i8 integer GEMM.
    QLinearMatMul,
    /// Elementwise transcendental activations: SiLU, GELU, Tanh, Sigmoid, Erf.
    Activations,
    /// `Softmax` / `LogSoftmax` row reductions.
    Softmax,
    /// `LayerNormalization` / `RMSNormalization` / `SkipLayerNormalization`.
    Normalization,
    /// Scaled dot-product attention and its transposes (`SDPA`, `GQA`, `MHA`).
    AttentionTranspose,
    /// Quantize / dequantize / requantize element paths.
    Quantization,
    /// Block-quantized mixture-of-experts (`QMoE`).
    MoE,
    /// f32 convolution.
    Convolution,
    /// `MaxPool` / `AveragePool`.
    Pooling,
    /// Dense elementwise binary/unary ops (`Add`, `Mul`, `Clip`, `Relu`, …).
    Elementwise,
}

impl KernelFamily {
    /// Every diagnostic family.
    pub const ALL: &'static [KernelFamily] = &[
        KernelFamily::MatMulF32,
        KernelFamily::GemmF32,
        KernelFamily::MatMulNBits,
        KernelFamily::QLinearMatMul,
        KernelFamily::Activations,
        KernelFamily::Softmax,
        KernelFamily::Normalization,
        KernelFamily::AttentionTranspose,
        KernelFamily::Quantization,
        KernelFamily::MoE,
        KernelFamily::Convolution,
        KernelFamily::Pooling,
        KernelFamily::Elementwise,
    ];

    /// Stable snake_case name, used in ledger dumps and test assertions.
    pub const fn name(self) -> &'static str {
        match self {
            KernelFamily::MatMulF32 => "matmul_f32",
            KernelFamily::GemmF32 => "gemm_f32",
            KernelFamily::MatMulNBits => "matmul_nbits",
            KernelFamily::QLinearMatMul => "qlinear_matmul",
            KernelFamily::Activations => "activations",
            KernelFamily::Softmax => "softmax",
            KernelFamily::Normalization => "normalization",
            KernelFamily::AttentionTranspose => "attention_transpose",
            KernelFamily::Quantization => "quantization",
            KernelFamily::MoE => "moe",
            KernelFamily::Convolution => "convolution",
            KernelFamily::Pooling => "pooling",
            KernelFamily::Elementwise => "elementwise",
        }
    }
}

impl fmt::Display for KernelFamily {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Instruction set a route dispatched to, as observed at run time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum Isa {
    /// An external/platform implementation whose internal ISA was not observed.
    Unknown,
    /// x86-64 with AVX-512F.
    Avx512,
    /// x86-64 with AVX2 and FMA.
    Avx2Fma,
    /// x86-64 without AVX2/FMA (SSE2 baseline).
    SseBaseline,
    /// aarch64 Advanced SIMD.
    Neon,
    /// No SIMD claim: a scalar route, or an architecture we do not probe.
    Scalar,
}

impl Isa {
    /// The best ISA this host offers for f32 kernels.
    pub fn host() -> Isa {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if std::arch::is_x86_feature_detected!("avx512f") {
                Isa::Avx512
            } else if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                Isa::Avx2Fma
            } else {
                Isa::SseBaseline
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            Isa::Neon
        }
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Isa::Scalar
        }
    }

    /// Stable snake_case name.
    pub const fn name(self) -> &'static str {
        match self {
            Isa::Unknown => "unknown",
            Isa::Avx512 => "avx512",
            Isa::Avx2Fma => "avx2_fma",
            Isa::SseBaseline => "sse_baseline",
            Isa::Neon => "neon",
            Isa::Scalar => "scalar",
        }
    }
}

/// One actual route decision, with no inferred or constant backend label.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Observation {
    /// Dispatched kernel family.
    pub family: KernelFamily,
    /// Dominant operand's dtype.
    pub dtype: &'static str,
    /// ISA of the selected implementation, supplied by the dispatch site.
    pub isa: Isa,
    /// Native Rayon pool's available degree, not an actual worker count.
    pub threads: usize,
    /// `(M,N,K)` for GEMM; `(elements,1,1)` for elementwise operations.
    pub shape: (usize, usize, usize),
}

impl Observation {
    /// Record the ISA actually selected for a GEMM-shaped operation.
    pub fn gemm(
        family: KernelFamily,
        dtype: &'static str,
        m: usize,
        n: usize,
        k: usize,
        isa: Isa,
    ) -> Self {
        Self {
            family,
            dtype,
            isa,
            threads: thread_degree(),
            shape: (m, n, k),
        }
    }
    /// Record the ISA actually selected for an elementwise operation.
    pub fn elementwise(
        family: KernelFamily,
        dtype: &'static str,
        elements: usize,
        isa: Isa,
    ) -> Self {
        Self {
            family,
            dtype,
            isa,
            threads: thread_degree(),
            shape: (elements, 1, 1),
        }
    }
}

/// Native pool degree sampled only while constructing an enabled observation.
fn thread_degree() -> usize {
    rayon::current_num_threads()
}

/// Recording state: [`UNINIT`] until the environment has been consulted, then
/// [`OFF`] or [`ON`].
///
/// Tri-state rather than a `bool` behind a `OnceLock` so that the steady-state
/// read on a dispatch path is exactly one relaxed load and a branch. A `OnceLock`
/// guard would add an acquire load and an opaque call to every route decision
/// forever, to answer a question that is settled after the first one.
static RECORDING: AtomicU8 = AtomicU8::new(UNINIT);

const UNINIT: u8 = 0;
const OFF: u8 = 1;
const ON: u8 = 2;

/// Hard upper bound on retained [`Observation`]s.
///
/// The log is a diagnostic, not a trace: what a caller asks it is "did family
/// X reach an observed native ISA", which the first `N` observations answer as well as an
/// unbounded `Vec` does. Without a cap, `NXRT_CPU_DISPATCH_LEDGER=1` on a
/// long-running server grows the log by one `Observation` per route decision
/// for the life of the process, with `reset()` the only thing that shrinks it
/// — a retained allocation whose multiplier (the dispatch count) is unstated,
/// which is the exact shape of four prior defects in this tree. `Observation`
/// is `Copy`-sized, so 64 Ki of them is a bounded few MiB.
pub const MAX_OBSERVATIONS: usize = 65_536;

fn log() -> &'static Mutex<Vec<Observation>> {
    static LOG: OnceLock<Mutex<Vec<Observation>>> = OnceLock::new();
    LOG.get_or_init(|| Mutex::new(Vec::new()))
}

/// Observations dropped because the log was already at [`MAX_OBSERVATIONS`].
///
/// Non-zero means [`snapshot`] is a prefix, not the whole run. Reported rather
/// than silently absorbed, so a test cannot conclude "family X never reached
/// ISA Y" from a truncated log.
static DROPPED: AtomicUsize = AtomicUsize::new(0);

/// Honour `NXRT_CPU_DISPATCH_LEDGER=1` on the first read.
///
/// Off the hot path: reached once per process, or never if [`enable`] or
/// [`disable`] settles the state first. Two threads racing here read the same
/// environment and compute the same answer, and the compare-exchange keeps
/// either of them from overwriting an explicit [`enable`] that landed in
/// between.
#[cold]
#[inline(never)]
fn init_from_env() -> bool {
    let from_env = std::env::var(LEDGER_ENV).as_deref() == Ok("1");
    let settled = if from_env { ON } else { OFF };
    match RECORDING.compare_exchange(UNINIT, settled, Ordering::Relaxed, Ordering::Relaxed) {
        Ok(_) => from_env,
        Err(already) => already == ON,
    }
}

/// Whether live recording is on.
///
/// One relaxed load and a branch once the state has settled, which is what a
/// dispatch site pays for having the ledger available but off.
#[inline]
pub fn is_recording() -> bool {
    match RECORDING.load(Ordering::Relaxed) {
        ON => true,
        OFF => false,
        _ => init_from_env(),
    }
}

/// Turn live recording on. Intended for tests and benchmarks.
///
/// Supersedes the environment, and settles the state if nothing has read it
/// yet, so a later first read cannot revert this.
pub fn enable() {
    RECORDING.store(ON, Ordering::Relaxed);
}

/// Turn live recording off.
pub fn disable() {
    RECORDING.store(OFF, Ordering::Relaxed);
}

/// Drop every recorded observation.
pub fn reset() {
    if let Ok(mut entries) = log().lock() {
        entries.clear();
        // Under the same lock `record` takes, so a concurrent drop cannot be
        // credited to the run that was just cleared.
        DROPPED.store(0, Ordering::Relaxed);
    }
}

/// How many observations were discarded because the log hit
/// [`MAX_OBSERVATIONS`] since the last [`reset`].
pub fn dropped() -> usize {
    DROPPED.load(Ordering::Relaxed)
}

/// Record a routing decision.
///
/// Takes an already-built [`Observation`], so the caller pays for gathering the
/// evidence whether or not it is kept. On a kernel dispatch path use
/// [`record_with`] instead; this form is for tests and for callers that already
/// hold an observation. Call it where the route is *chosen*, not in an inner
/// loop — and note that "call it in the right place" is guidance, whereas
/// [`MAX_OBSERVATIONS`] is the bound.
#[inline]
pub fn record(observation: Observation) {
    if !is_recording() {
        return;
    }
    if let Ok(mut entries) = log().lock() {
        if entries.len() >= MAX_OBSERVATIONS {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            return;
        }
        entries.push(observation);
    }
}

/// Record an observation that is only *built* if recording is on.
///
/// Prefer this at kernel dispatch sites: the closure does not query ISA,
/// thread degree or construct shape evidence when recording is disabled.
#[inline]
pub fn record_with(observation: impl FnOnce() -> Observation) {
    if !is_recording() {
        return;
    }
    record(observation());
}

/// Every observation recorded since the last [`reset`].
pub fn snapshot() -> Vec<Observation> {
    log()
        .lock()
        .map(|entries| entries.clone())
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    static RECORDER_TESTS: Mutex<()> = Mutex::new(());
    fn recorder_guard() -> std::sync::MutexGuard<'static, ()> {
        RECORDER_TESTS.lock().unwrap_or_else(|e| e.into_inner())
    }
    #[test]
    fn record_with_does_not_build_an_observation_while_disabled() {
        let _guard = recorder_guard();
        disable();
        reset();
        let built = std::cell::Cell::new(0);
        let make = || {
            built.set(built.get() + 1);
            Observation::gemm(KernelFamily::GemmF32, "f32", 2, 3, 5, Isa::Scalar)
        };
        for _ in 0..10_000 {
            record_with(make);
        }
        assert_eq!(built.get(), 0);
        assert!(snapshot().is_empty());
        enable();
        record_with(make);
        assert_eq!(built.get(), 1);
        assert!(
            snapshot()
                .iter()
                .any(|o| o.family == KernelFamily::GemmF32 && o.shape == (2, 3, 5))
        );
        disable();
        reset();
    }
    #[test]
    fn recording_is_bounded_and_reset_clears_log_and_drops() {
        let _guard = recorder_guard();
        disable();
        reset();
        let observation = Observation::elementwise(KernelFamily::Softmax, "f32", 4096, Isa::Scalar);
        record(observation);
        assert!(snapshot().is_empty());
        enable();
        record(observation);
        assert!(snapshot().contains(&observation));
        reset();
        for _ in 0..MAX_OBSERVATIONS + 64 {
            record(observation);
        }
        assert_eq!(snapshot().len(), MAX_OBSERVATIONS);
        assert!(dropped() >= 64);
        disable();
        reset();
        assert!(snapshot().is_empty());
        assert_eq!(dropped(), 0);
    }
    #[test]
    fn record_and_record_with_store_the_same_evidence() {
        let _guard = recorder_guard();
        enable();
        reset();
        let direct = Observation::elementwise(KernelFamily::Activations, "f32", 1021, Isa::Scalar);
        record(direct);
        record_with(|| direct);
        assert!(snapshot().iter().filter(|&&o| o == direct).count() >= 2);
        disable();
        reset();
    }
    #[test]
    fn explicit_isa_and_shapes_describe_the_route_not_host_maximum() {
        let gemm = Observation::gemm(KernelFamily::MatMulF32, "f32", 7, 11, 13, Isa::Scalar);
        assert_eq!(gemm.shape, (7, 11, 13));
        assert_eq!(gemm.isa, Isa::Scalar);
        let unary = Observation::elementwise(KernelFamily::Activations, "f32", 512, Isa::Neon);
        assert_eq!(unary.shape, (512, 1, 1));
        assert_eq!(unary.isa, Isa::Neon);
        for o in [gemm, unary] {
            assert!(o.threads >= 1);
            assert_eq!(o.dtype, "f32");
        }
        let mut names = vec![
            Isa::Unknown.name(),
            Isa::Avx512.name(),
            Isa::Avx2Fma.name(),
            Isa::SseBaseline.name(),
            Isa::Neon.name(),
            Isa::Scalar.name(),
        ];
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), 6);
    }
    #[test]
    fn observation_uses_the_active_native_pool_degree() {
        for threads in [1, 3] {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    let observed =
                        Observation::gemm(KernelFamily::MatMulF32, "f32", 1, 2, 3, Isa::Scalar);
                    assert_eq!(observed.threads, threads);
                });
        }
    }
    /// Source-level caller guard complements the runtime disabled-closure test.
    /// It does not freeze a historical count: all current sites must be lazy,
    /// and actual kernel selection must not be inferred from the host maximum.
    #[test]
    fn production_dispatch_sites_record_lazily_without_host_isa_guesses() {
        for (name, source) in [
            ("matmul", include_str!("kernels/matmul.rs")),
            ("activations", include_str!("kernels/simd_activations.rs")),
            ("softmax", include_str!("kernels/softmax.rs")),
        ] {
            assert!(
                source.contains("dispatch_ledger::record_with(||"),
                "{name} lost its lazy live observations"
            );
            for line in source
                .lines()
                .filter(|line| !line.trim_start().starts_with("//"))
            {
                assert!(
                    !line.contains("Isa::host()"),
                    "{name} inferred a selected kernel from host capability: {line}"
                );
                for (index, _) in line.match_indices("record(") {
                    let before = line[..index].chars().next_back();
                    assert!(
                        matches!(before, Some(c) if c.is_alphanumeric() || c=='_'),
                        "{name} eagerly constructs observation evidence: {line}"
                    );
                }
            }
        }
    }

    #[test]
    fn canonical_activation_records_the_length_selected_implementation() {
        let _guard = recorder_guard();
        enable();
        reset();
        // Ordinary activation dispatch keeps its pre-existing diagnostic-free
        // route, even when recording is enabled for the observed families.
        let x = vec![0.25; 1031];
        let mut y = vec![0.; x.len()];
        for apply in [
            crate::kernels::simd_activations::tanh_f32_slice,
            crate::kernels::simd_activations::exp_f32_slice,
            crate::kernels::simd_activations::sqrt_f32_slice,
            crate::kernels::simd_activations::sigmoid_f32_slice,
        ] {
            apply(&x, &mut y);
        }
        assert!(
            !snapshot()
                .iter()
                .any(|o| o.family == KernelFamily::Activations && o.shape == (x.len(), 1, 1))
        );
        for length in [3usize, 1013] {
            let x = vec![0.25; length];
            let mut y = vec![0.; length];
            crate::kernels::simd_activations::erf_f32_slice(&x, &mut y);
            let expected = if length < 32 {
                Isa::Scalar
            } else {
                #[cfg(target_arch = "aarch64")]
                {
                    if std::arch::is_aarch64_feature_detected!("neon") {
                        Isa::Neon
                    } else {
                        Isa::Scalar
                    }
                }
                #[cfg(target_arch = "x86_64")]
                {
                    if crate::kernels::simd_activations::vector_path_available() {
                        Isa::Avx2Fma
                    } else {
                        Isa::Scalar
                    }
                }
                #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
                {
                    Isa::Scalar
                }
            };
            assert!(
                snapshot()
                    .iter()
                    .any(|o| o.family == KernelFamily::Activations
                        && o.shape == (length, 1, 1)
                        && o.isa == expected)
            );
        }
        disable();
        reset();
    }

    #[test]
    fn native_softmax_records_actual_short_and_vector_row_dispatch() {
        let _guard = recorder_guard();
        enable();
        reset();
        for columns in [3usize, 1013] {
            let x = vec![0.25; columns];
            let mut y = vec![0.; columns];
            crate::kernels::softmax::softmax_rows_serial_out_native(&x, &mut y, columns).unwrap();
            let expected = {
                #[cfg(all(target_arch = "aarch64", not(miri)))]
                {
                    if columns >= 8 && std::arch::is_aarch64_feature_detected!("neon") {
                        Isa::Neon
                    } else {
                        Isa::Scalar
                    }
                }
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                {
                    if std::arch::is_x86_feature_detected!("avx2")
                        && std::arch::is_x86_feature_detected!("fma")
                    {
                        Isa::Avx2Fma
                    } else {
                        Isa::Scalar
                    }
                }
                #[cfg(not(any(
                    all(target_arch = "aarch64", not(miri)),
                    target_arch = "x86",
                    target_arch = "x86_64"
                )))]
                {
                    Isa::Scalar
                }
            };
            assert!(snapshot().iter().any(|o| o.family == KernelFamily::Softmax
                && o.shape == (columns, 1, 1)
                && o.isa == expected));
        }
        disable();
        reset();
    }
}
