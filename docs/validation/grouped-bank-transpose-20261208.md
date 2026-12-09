# Grouped bank transpose preparation — 2026-12-08

Base: `82bce8896a9ca58eb4600498356bdab22674ed2c` (#3170).

The provider automatically folds proved matrix-only bank transposes before
quantized and Softmax-first preparation. No test manually runs the optimizer
in place of provider preparation. Native session tests set
`ONNX_GENAI_ORT_LIB=/tmp/nxrt-intentionally-missing-ort/libonnxruntime.dylib`
to an absent path.

Validation uses the shared Darwin lock, two Cargo build jobs, incremental off,
dev/test debug information off, and an isolated target directory. Commands run
offline, serially:

- `cargo test -p onnx-runtime-optimizer --lib grouped_matmul:: --offline -- --test-threads=1`:
  7 passed, including cycle-bounded standalone diagnostics, known historical
  Transpose revisions, nonzero transB, chain parity, exact symbolic geometry,
  shared consumers, graph outputs and lexical captures.
- `cargo test -p onnx-runtime-ep-cpu --lib partition_preparation --offline -- --test-threads=1`:
  4 passed. The compiled provider unit binary with `provider::partition_tests`
  selected 5 passing tests; overlap means 6 distinct tests across these runs.
- `cargo test -p onnx-runtime-session --test affine_moe --offline -- --test-threads=1`:
  27 passed. Transposed affine, packed and mixed source banks still fuse and
  match unfused Native arithmetic; existing control-flow coverage remains.
- `cargo test -p onnx-runtime-session --lib cache_selection:: --offline -- --include-ignored --test-threads=1`:
  34 passed, none ignored, including 5 real MLX tests. Both orientations, bias,
  observed transpose outputs, warm target calls and CPU cache misses are checked
  against the source oracle. Expert-axis permutations still reject placement
  before target calls and remain executable with ordinary Native CPU.
- Strict library Clippy for optimizer, CPU EP and session, plus session
  `--test affine_moe`: `--offline -- -D warnings`; both passed.

Hardware: Apple M1 Max, 32 GiB, macOS 27.0.1. MLX plugin:
`/private/tmp/nxrt-qwen4-regional-mlx-target/release/libonnxruntime_mlx_ep.dylib`,
SHA256 `db9a42e3483f7bc1440ef556d24e739d151ca7d781e592f671a4232e0f1c321a`.
Cache hardware runs select provider/device `mlx` through the explicit
`NXRT_HYBRID_MOE_TEST_PLUGIN`, `NXRT_HYBRID_MOE_TEST_PROVIDER` and `NXRT_HYBRID_MOE_TEST_DEVICE` configuration. No CUDA device was tested.

These are correctness, automatic preparation, ownership and actual target-call
checks. No latency, GPU RSS, persistent payload residency, selective paging or
asynchronous-overlap claim follows from them. Hosted CI is not awaited.
