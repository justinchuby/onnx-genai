# Authored Softmax-first projection placement — 2026-12-08

Based on #3171 (`9ae976382f2205663eca464e0eab64166f39ce8c`).

Cached CPU expert preparation expands a proved private SoftmaxFirstRoutedMoE
into one TopK, two original encoded grouped projections, the complete occurrence
activation and ordered weighted reduction. The input router already contains
probabilities; expansion adds no Softmax. Ordinary CPU, StaticEligible and
EstimatedCosts preparation retain their existing behavior. Unsupported metadata
or a standard-domain import other than 29 retains the Native private kernel.

The transformation is shared optimizer code. Both existing projection exporters
must prove source geometry before mutation. Source bank payloads are reused by
ValueId; only small shape/scalar initializers are added. Original output/root
identity, name/doc and lexical uses survive. Generated nodes use explicit
versions without upgrading unrelated source operations. Exp remains one
[T,k,I] operation; zero and NaN weights are not masked.

## Validation

All execution tests ran with
`ONNX_GENAI_ORT_LIB=/tmp/nxrt-intentionally-missing-ort/libonnxruntime.dylib`
pointing to an absent file. Commands used the shared Darwin lock, two Cargo
jobs, incremental off, dev/test debug information off, an isolated target and
offline Cargo.

- `cargo test -p onnx-runtime-optimizer --lib softmax_first_expand:: --offline -- --test-threads=1`:
  3 passed. Covers affine/packed/mixed banks with static, zero and symbolic rows,
  exact source/output identity, lexical capture, unsupported geometry/imports
  without mutation, and ONNX encode/load-IR roundtrips.
- `cargo test -p onnx-runtime-ep-cpu --lib partition_preparation --offline -- --test-threads=1`:
  4 passed, including Cached-only expansion before grouped preparation and
  unchanged ordinary pass ordering.
- `cargo test -p onnx-runtime-session --lib cache_selection:: --offline -- --include-ignored --test-threads=1`:
  37 passed, none ignored, including 6 actual MLX tests. New authored source
  cases cover warm target execution and CPU misses, dynamic/zero/large rows,
  NaN/zero probabilities, failure/retry, and Q4/Q4, Q4/affine, affine/Q4 and
  Q4/Q8 arithmetic against original unfused graphs. The private source fixture
  is first produced by actual ordinary Native preparation; placement then
  uses its automatic provider passes, not a test-side expansion.
- Strict Clippy for optimizer, CPU EP and session libraries/tests passed:
  `cargo clippy -p onnx-runtime-optimizer -p onnx-runtime-ep-cpu -p onnx-runtime-session --lib --tests --offline -- -D warnings`.
  This also fixed a test-only `manual_is_multiple_of` warning left by #3171;
  the parity predicate is unchanged.
- Rustfmt and `git diff --check` passed.

Hardware: Apple M1 Max, 32 GiB, macOS 27.0.1. Explicit MLX plugin:
`/private/tmp/nxrt-qwen4-regional-mlx-target/release/libonnxruntime_mlx_ep.dylib`.
SHA256: `db9a42e3483f7bc1440ef556d24e739d151ca7d781e592f671a4232e0f1c321a`.
Real plugin cases select provider/device `mlx` through
`NXRT_HYBRID_MOE_TEST_PLUGIN`, `NXRT_HYBRID_MOE_TEST_PROVIDER` and `NXRT_HYBRID_MOE_TEST_DEVICE`. No CUDA hardware was tested.

These tests establish correctness, preparation and actual target execution.
Expansion changes ordinary intermediate liveness and the timing of errors
between projections; no peak-memory or latency equivalence is claimed. The two
projection caches remain independent, with per-specialization capacity. This
is not persistent GPU residency, selective paging, asynchronous overlap or a
whole-layer workspace loan. Hosted CI is not awaited.
