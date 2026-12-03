//! Native kernel correctness against independent mathematical oracles.
//! Every build runs the checks; no optional comparison can turn a numerical
//! assertion into a successful no-op.

mod probe {
    //! Explicit native kernel entry points for numerical and scheduling probes.
    //! These use the same arithmetic as the CPU provider without process-wide
    //! environment mutation or an alternate linked implementation.
    use crate::backend::CpuBackend;
    use crate::kernels::{matmul, sdpa, simd_activations, softmax};
    use onnx_runtime_ep_api::Result;

    /// Native GEMM implementations available on the current host.
    pub(super) fn gemm_backends() -> Vec<CpuBackend> {
        #[allow(unused_mut)]
        let mut backends = vec![CpuBackend::Generic];
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if crate::backend::has_simd_x86() {
            backends.push(CpuBackend::SimdX86);
        }
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        backends.push(CpuBackend::Accelerate);
        backends
    }
    /// Run row-major `C = A @ B` using an explicitly selected native backend.
    pub(super) fn gemm_f32(
        backend: CpuBackend,
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<()> {
        matmul::gemm_with_backend(backend, a, b, c, m, k, n)
    }
    /// Normalize complete contiguous rows, rejecting malformed geometry before writes.
    pub(super) fn softmax_rows(data: &mut [f32], columns: usize) -> Result<()> {
        softmax::softmax_rows_serial_native(data, columns)
    }
    /// Apply the native Erf kernel to a contiguous FLOAT tensor.
    pub(super) fn erf(input: &[f32], output: &mut [f32]) {
        simd_activations::erf_f32_slice(input, output);
    }
    /// Apply exact Gelu to a contiguous FLOAT tensor.
    pub(super) fn gelu(input: &[f32], output: &mut [f32]) {
        simd_activations::erf_gelu_f32_slice(input, output);
    }

    /// One contiguous BNSH attention problem, including its causal configuration.
    #[derive(Clone, Copy, Debug)]
    pub(super) struct SdpaCase {
        /// Batch size.
        pub(super) batch: usize,
        /// Query head count.
        pub(super) num_heads: usize,
        /// Key/value head count; equal to `num_heads` for plain MHA, smaller for GQA.
        pub(super) num_kv_heads: usize,
        /// Query sequence length; `1` is decode.
        pub(super) q_seq: usize,
        /// Total key/value sequence length.
        pub(super) kv_seq: usize,
        /// Q/K head dimension.
        pub(super) head_size: usize,
        /// V head dimension; may differ from `head_size`.
        pub(super) v_head_size: usize,
        /// Whether the causal (`unidirectional`) mask applies.
        pub(super) causal: bool,
    }

    impl SdpaCase {
        /// Element count of `q`.
        pub(super) const fn q_len(&self) -> usize {
            self.batch * self.num_heads * self.q_seq * self.head_size
        }

        /// Element count of `k`.
        pub(super) const fn k_len(&self) -> usize {
            self.batch * self.num_kv_heads * self.kv_seq * self.head_size
        }

        /// Element count of `v`.
        pub(super) const fn v_len(&self) -> usize {
            self.batch * self.num_kv_heads * self.kv_seq * self.v_head_size
        }

        /// Element count of the context output `y`.
        pub(super) const fn y_len(&self) -> usize {
            self.batch * self.num_heads * self.q_seq * self.v_head_size
        }

        fn config(&self) -> sdpa::SdpaConfig {
            sdpa::SdpaConfig {
                scale: sdpa::ScaleMode::PostDot(1.0 / (self.head_size as f32).sqrt()),
                softcap: None,
                causal: self.causal,
                past_seq: self.kv_seq.saturating_sub(self.q_seq),
                causal_fill: f32::MIN,
            }
        }
    }

    struct ZeroBias;
    impl sdpa::AttnBias for ZeroBias {
        fn at(&self, _b: usize, _head: usize, _i: usize, _j: usize) -> f32 {
            0.0
        }
        fn is_identity(&self) -> bool {
            true
        }
    }

    struct ZeroMask;
    impl sdpa::KeyMask for ZeroMask {
        fn at(&self, _b: usize, _i: usize, _j: usize) -> f32 {
            0.0
        }
        fn is_identity(&self) -> bool {
            true
        }
    }

    /// Scaled dot-product attention, native route — the one a shipped build runs.
    ///
    /// `y` is written in full: every one of [`SdpaCase::y_len`] elements is
    /// assigned, never accumulated into. Callers prefill it with a poison value and
    /// check none survives; see `tests/reference/native_kernel_reference.rs`.
    pub(super) fn sdpa(case: &SdpaCase, q: &[f32], k: &[f32], v: &[f32], y: &mut [f32]) {
        let tensors = sdpa::SdpaTensors {
            q,
            k,
            v,
            batch: case.batch,
            num_heads: case.num_heads,
            num_kv_heads: case.num_kv_heads,
            q_seq: case.q_seq,
            kv_seq: case.kv_seq,
            head_size: case.head_size,
            v_head_size: case.v_head_size,
        };
        sdpa::sdpa_f32_native(&tensors, &case.config(), &ZeroBias, &ZeroMask, y);
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        #[test]
        fn native_gemm_backends_are_available_and_distinct() {
            let backends = gemm_backends();
            assert!(!backends.is_empty());
            assert_eq!(backends[0], CpuBackend::Generic);
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            assert!(backends.contains(&CpuBackend::Accelerate));
            for (index, backend) in backends.iter().enumerate() {
                assert!(!backends[..index].contains(backend));
            }
        }
        #[test]
        fn malformed_softmax_geometry_never_changes_input() {
            let mut input = [1.; 10];
            for columns in [0, 8] {
                assert!(softmax_rows(&mut input, columns).is_err());
                assert_eq!(input, [1.; 10]);
            }
            for columns in [0, 8, usize::MAX] {
                softmax_rows(&mut [], columns).unwrap();
            }
        }
    }
}

/// Deterministic pseudo-random values in `[-1, 1)`, so a failure reproduces.
fn values(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) as f32 / (1u64 << 31) as f32) - 1.0
        })
        .collect()
}

/// Reference f32 GEMM: the plainest possible triple loop, independent of every
/// backend under test. The native implementations are compared to it,
/// so a shared bug in "our two fast paths" cannot hide.
fn reference_gemm(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for i in 0..m {
        for p in 0..k {
            let av = a[i * k + p];
            for j in 0..n {
                c[i * n + j] += av * b[p * n + j];
            }
        }
    }
    c
}

/// f32 GEMM accumulates in a different order per backend, so bit-identity is
/// not available. Compare against the magnitude the sum can actually reach.
fn assert_close(label: &str, got: &[f32], want: &[f32], k: usize, tolerance_scale: f32) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    // Worst-case fp32 accumulation error over k terms bounded by |x|<=1.
    let tolerance = tolerance_scale * f32::EPSILON * (k as f32).max(1.0);
    for (index, (g, w)) in got.iter().zip(want).enumerate() {
        let diff = (g - w).abs();
        assert!(
            diff <= tolerance,
            "{label}: element {index} differs by {diff:e} (> {tolerance:e}); got {g}, want {w}"
        );
    }
}

/// The shapes that matter: decode (`m == 1`), small prefill, non-multiples of
/// every tile width, and a `k` long enough that accumulation order shows.
const GEMM_SHAPES: &[(usize, usize, usize)] = &[
    (1, 1, 1),
    (1, 64, 128),
    (1, 257, 129),
    (2, 3, 5),
    (4, 4, 4),
    (7, 13, 31),
    (16, 64, 64),
    (33, 65, 97),
    (64, 128, 256),
    (128, 32, 512),
];

/// Every native f32 GEMM backend agrees with the independent triple-loop oracle.
#[test]
fn f32_gemm_backends_agree_with_the_reference() {
    let backends = probe::gemm_backends();
    assert!(
        !backends.is_empty(),
        "no f32 GEMM backend is reachable in this build"
    );

    for &(m, k, n) in GEMM_SHAPES {
        let a = values(m * k, 0x51ed_2701 ^ (m * k) as u64);
        let b = values(k * n, 0x9e37_79b9 ^ (k * n) as u64);
        let want = reference_gemm(&a, &b, m, k, n);

        for backend in &backends {
            let mut got = vec![f32::NAN; m * n];
            probe::gemm_f32(*backend, &a, &b, &mut got, m, k, n)
                .expect("gemm_f32 must not fail on well-formed dense inputs");
            assert_close(
                &format!("{backend:?} m={m} k={k} n={n}"),
                &got,
                &want,
                k,
                8.0,
            );
        }
    }
}

/// Complete rows agree with an independent f64 softmax, including ragged widths.
#[test]
fn softmax_rows_match_independent_reference() {
    for &(n, d) in &[(1, 1), (1, 32), (4, 7), (8, 129), (3, 1024)] {
        let base = values(n * d, 0xdead_beef ^ (n * d) as u64);
        let mut native = base.clone();
        probe::softmax_rows(&mut native, d).unwrap();
        for (row, source) in native.chunks(d).zip(base.chunks(d)) {
            let max = source.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let terms: Vec<_> = source.iter().map(|&v| (v as f64 - max).exp()).collect();
            let sum: f64 = terms.iter().sum();
            assert!((row.iter().sum::<f32>() - 1.).abs() < 1e-5);
            for (&got, term) in row.iter().zip(terms) {
                assert!(
                    (got as f64 - term / sum).abs() <= 4e-7,
                    "softmax n={n} d={d}: got {got}, expected {}",
                    term / sum
                );
            }
        }
    }
}
#[test]
fn softmax_stays_normalized_on_extreme_rows() {
    let mut native: Vec<f32> = (0..64).map(|i| i as f32 * 50. - 1000.).collect();
    probe::softmax_rows(&mut native, 64).unwrap();
    assert!(native.iter().all(|v| v.is_finite()));
    assert!((native.iter().sum::<f32>() - 1.).abs() < 1e-5);
}

// ─── Scaled dot-product attention ───────────────────────────────────────────

/// Attention geometry for native execution and its independent invariants.
///
/// The grid is chosen for *routes*, not for coverage percentage:
///
/// * `issue_1685` is the exact shape whose output grew an eight-row hole in
///   #1685 — 12 tiles of `128x64`, enough `(b, head)` tiles to fan out and
///   enough rows to partition the work across the execution pool.
/// * `decode_*` is `q_seq == 1`, the shape a generation step actually runs and
///   the one the standing MHA benchmark grid never contained.
/// * `gqa_*` has `kv_heads < heads`, so the KV-head folding in the native kernel is
///   exercised rather than assumed.
/// * `ragged` has no dimension that is a multiple of any tile width.
struct SdpaShape {
    label: &'static str,
    batch: usize,
    heads: usize,
    kv_heads: usize,
    q_seq: usize,
    kv_seq: usize,
    head_size: usize,
    v_head_size: usize,
}

/// Shorthand so the grid below stays a readable table.
#[allow(clippy::too_many_arguments)] // one positional per shape dimension; a builder would obscure the grid
const fn shape(
    label: &'static str,
    batch: usize,
    heads: usize,
    kv_heads: usize,
    q_seq: usize,
    kv_seq: usize,
    head_size: usize,
    v_head_size: usize,
) -> SdpaShape {
    SdpaShape {
        label,
        batch,
        heads,
        kv_heads,
        q_seq,
        kv_seq,
        head_size,
        v_head_size,
    }
}

const SDPA_SHAPES: &[SdpaShape] = &[
    shape("issue_1685", 1, 12, 4, 128, 128, 64, 64),
    shape("decode_llama_kv1024", 1, 32, 8, 1, 1024, 128, 128),
    shape("decode_short", 2, 8, 8, 1, 129, 80, 80),
    shape("prefill_bert", 1, 12, 12, 128, 128, 64, 64),
    shape("gqa_prefill", 1, 16, 4, 64, 192, 128, 128),
    shape("cross_attention", 1, 8, 8, 48, 300, 64, 64),
    shape("ragged", 3, 6, 3, 7, 71, 33, 17),
    shape("wide_v", 1, 4, 2, 5, 37, 64, 96),
];

fn sdpa_case(shape: &SdpaShape, causal: bool) -> probe::SdpaCase {
    probe::SdpaCase {
        batch: shape.batch,
        num_heads: shape.heads,
        num_kv_heads: shape.kv_heads,
        q_seq: shape.q_seq,
        kv_seq: shape.kv_seq,
        head_size: shape.head_size,
        v_head_size: shape.v_head_size,
        causal,
    }
}

/// Softmax attention is a convex combination of the `V` rows, so every output
/// element must lie inside that head's per-column range of `V`. This is an
/// independent mathematical invariant in every build.
fn assert_context_is_a_convex_combination(
    label: &str,
    case: &probe::SdpaCase,
    v: &[f32],
    y: &[f32],
) {
    let heads_per_kv = case.num_heads / case.num_kv_heads;
    for b in 0..case.batch {
        for head in 0..case.num_heads {
            let kv_head = head / heads_per_kv;
            let v_off = ((b * case.num_kv_heads + kv_head) * case.kv_seq) * case.v_head_size;
            for d in 0..case.v_head_size {
                let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
                for j in 0..case.kv_seq {
                    let value = v[v_off + j * case.v_head_size + d];
                    lo = lo.min(value);
                    hi = hi.max(value);
                }
                let y_off = ((b * case.num_heads + head) * case.q_seq) * case.v_head_size;
                for i in 0..case.q_seq {
                    let got = y[y_off + i * case.v_head_size + d];
                    // Slack for fp32 rounding of the weighted sum.
                    let slack = 1e-4 + (hi - lo).abs() * 1e-4;
                    assert!(
                        got >= lo - slack && got <= hi + slack,
                        "{label}: context[b{b} h{head} i{i} d{d}] = {got} escapes the V range \
                         [{lo}, {hi}] — attention output must be a convex combination of V"
                    );
                }
            }
        }
    }
}

/// **Fail loud on lost work.** SDPA writes the whole context tensor
/// with overwrite semantics, so an element the kernel never touched is a defect, not a
/// number.
///
/// This is the guard #1685 asked for. That defect surfaced as an eight-row
/// contiguous run of exact `0.0` inside one `(batch, head)` tile, produced by a
/// GEMM partition that never ran. It was only visible because a *different*
/// test happened to compare two runs; against a zero-filled output buffer a
/// dropped write is indistinguishable from a legitimate zero, and against a
/// single run it is invisible entirely. Poisoning the buffer with `NaN` makes
/// lost work unambiguous and independent of the values involved.
#[test]
fn sdpa_routes_write_every_output_element() {
    assert!(
        !SDPA_SHAPES.is_empty(),
        "empty shape grid would pass vacuously"
    );
    for shape in SDPA_SHAPES {
        for causal in [false, true] {
            let case = sdpa_case(shape, causal);
            let q = values(case.q_len(), 0x5DAA_0001);
            let k = values(case.k_len(), 0x5DAA_0002);
            let v = values(case.v_len(), 0x5DAA_0003);

            let mut native = vec![f32::NAN; case.y_len()];
            probe::sdpa(&case, &q, &k, &v, &mut native);
            assert_no_unwritten(
                &format!("{} causal={causal} native", shape.label),
                &case,
                &native,
            );
            assert_context_is_a_convex_combination(
                &format!("{} causal={causal} native", shape.label),
                &case,
                &v,
                &native,
            );
        }
    }
}

/// Report an unwritten region the way the defect actually presents: the count,
/// the first index, and the `(head, row)` it decodes to — because "8 rows of
/// one head's tile" is the fingerprint of a dropped GEMM partition, and a bare
/// index is not.
fn assert_no_unwritten(label: &str, case: &probe::SdpaCase, y: &[f32]) {
    let unwritten: Vec<usize> = y
        .iter()
        .enumerate()
        .filter(|(_, value)| value.is_nan())
        .map(|(index, _)| index)
        .collect();
    if unwritten.is_empty() {
        return;
    }
    let tile = case.q_seq * case.v_head_size;
    let first = unwritten[0];
    panic!(
        "{label}: {} of {} output elements were never written (first index {first} = \
         batch-head tile {}, row {}, column {}). A `beta = 0` GEMM must overwrite all of C; \
         a contiguous run of whole rows is a dropped work partition, not a numerical error.",
        unwritten.len(),
        y.len(),
        first / tile,
        (first % tile) / case.v_head_size,
        first % case.v_head_size,
    );
}

/// Independent concurrent sessions must fully overwrite each output, including
/// when their native worker-pool dispatches overlap.
#[test]
fn concurrent_sdpa_sessions_lose_no_work() {
    let case = probe::SdpaCase {
        batch: 1,
        num_heads: 12,
        num_kv_heads: 4,
        q_seq: 128,
        kv_seq: 128,
        head_size: 64,
        v_head_size: 64,
        causal: true,
    };
    let q = values(case.q_len(), 0x5DAA_0021);
    let k = values(case.k_len(), 0x5DAA_0022);
    let v = values(case.v_len(), 0x5DAA_0023);

    let sessions = 4usize;
    let rounds = 24usize;
    let run = move || {
        std::thread::scope(|scope| {
            for session in 0..sessions {
                let (case, q, k, v) = (case, &q, &k, &v);
                scope.spawn(move || {
                    for round in 0..rounds {
                        let label = format!("session {session} round {round}");
                        let mut native = vec![f32::NAN; case.y_len()];
                        probe::sdpa(&case, q, k, v, &mut native);
                        assert_no_unwritten(&format!("{label} native"), &case, &native);
                    }
                });
            }
        });
    };

    // Run on a watchdog thread. The failure this guards has two forms: lost
    // work, which the NaN scan above catches, and a pool that never returns at
    // all, which would otherwise hang the suite until CI's own timeout killed
    // it with no diagnosis attached.
    let (done, finished) = std::sync::mpsc::channel();
    std::thread::Builder::new()
        .name("sdpa-concurrency-watchdog".into())
        .spawn(move || {
            let verdict = std::panic::catch_unwind(std::panic::AssertUnwindSafe(run));
            let _ = done.send(verdict.is_ok());
        })
        .expect("watchdog thread must start");

    match finished.recv_timeout(std::time::Duration::from_secs(120)) {
        Ok(true) => {}
        // The inner panic has already printed its own message and location.
        Ok(false) => panic!("a concurrent SDPA session failed; see the panic above"),
        Err(_) => panic!(
            "concurrent SDPA sessions never finished: the shared pool stopped making \
             progress, which is what happens when a straggler from a retired epoch \
             decrements the next job's completion counter past zero (#1685)"
        ),
    }
}

/// Native transcendental kernels agree with independent f64 mathematics.
#[test]
fn transcendental_kernels_match_independent_reference() {
    let input: Vec<f32> = (0..4096).map(|i| (i as f32 - 2048.) / 256.).collect();
    let mut erf = vec![f32::NAN; input.len()];
    let mut gelu = vec![f32::NAN; input.len()];
    probe::erf(&input, &mut erf);
    probe::gelu(&input, &mut gelu);
    for (index, &x) in input.iter().enumerate() {
        let expected_erf = libm::erf(x as f64) as f32;
        let expected_gelu =
            (0.5 * x as f64 * (1. + libm::erf(x as f64 * std::f64::consts::FRAC_1_SQRT_2))) as f32;
        assert!((-1.0..=1.0).contains(&erf[index]));
        assert!(
            (erf[index] - expected_erf).abs() <= 2e-6,
            "erf({x}): {} vs {expected_erf}",
            erf[index]
        );
        assert!(
            (gelu[index] - expected_gelu).abs() <= 2e-6 * expected_gelu.abs().max(1.),
            "gelu({x}): {} vs {expected_gelu}",
            gelu[index]
        );
    }
}
/// Infinite limits and signed zeros cannot be hidden by an optional reference.
#[test]
fn transcendental_kernels_keep_special_values() {
    let mut input = vec![
        0.,
        -0.,
        f32::INFINITY,
        f32::NEG_INFINITY,
        1e30,
        -1e30,
        20.,
        -20.,
    ];
    input.extend((0..120).map(|i| (i as f32 - 60.) / 8.));
    let mut native = vec![f32::NAN; input.len()];
    probe::gelu(&input, &mut native);
    assert_eq!(native[2], f32::INFINITY, "gelu(+inf)");
    assert_eq!(native[3], 0., "gelu(-inf)");
    assert!(native.iter().all(|v| !v.is_nan()));
    let mut erf = vec![f32::NAN; input.len()];
    probe::erf(&input, &mut erf);
    assert_eq!(erf[2], 1.);
    assert_eq!(erf[3], -1.);
    assert!(erf.iter().all(|v| !v.is_nan()));
}
