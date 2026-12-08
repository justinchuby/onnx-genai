# Affine grouped expert placement validation

Source base: `42a56f8381ef316d45db20448dddb32ddb190171`.

The independent grouped-projection placement driver now accepts original affine
UINT4 codes, FLOAT scales and optional packed zero points, using the same route
snapshot, encoded operand cache, operation workspace and target claim/compiler
as packed projections. The original whole-graph routing and activation operations
remain outside each complete MatMulNBits projection body.

## Verified behavior

- Nine IR expert-body tests passed, including three new affine tests and all
  existing SelectedLogits/packed source-program checks.
- Seventeen non-hardware Session cache tests passed. Four new affine tests use
  an independent scalar decoder and verify optional zeros, odd three-block rows,
  duplicate routes, cache hit/CPU miss execution, target failure and healthy retry,
  and invalid scales even for empty row/selection batches.
- Strict library Clippy passed for `onnx-runtime-ir`, `onnx-runtime-ep-cpu` and
  `onnx-runtime-session` with `-D warnings`.
- Changed Rust files pass rustfmt; `git diff --check` passes.

The initial full-path Session filter selected zero tests. This was not counted
as validation: the binary's `--list` identified its actual module path, and the
corrected `cache_selection::` filter selected twenty tests (seventeen passed,
three explicitly hardware-only and ignored).

## Actual MLX device validation

The new hardware test passed on Apple M1 Max, 32 GiB, macOS 27.0.1, Rust 1.98.0.
The final source also passed all three `cache_selection::` hardware tests with
the same plugin: affine projections, packed Q4_K projections and complete MoE
bodies (three passed, none ignored). The affine-only command is:

```sh
NXRT_HYBRID_MOE_TEST_PLUGIN=/path/to/libonnxruntime_mlx_ep.dylib \
NXRT_HYBRID_MOE_TEST_PROVIDER=mlx NXRT_HYBRID_MOE_TEST_DEVICE=mlx \
cargo test -p onnx-runtime-session --lib \
  affine_hybrid_cache_gpu_uses_original_codes_scales_and_optional_zeros \
  -- --ignored --test-threads=1
```

Plugin SHA256: `db9a42e3483f7bc1440ef556d24e739d151ca7d781e592f671a4232e0f1c321a`.
The loaded-model test exercises certified mapped sources and strict target
claims. Each of the two optional-zero cases changes routes four times, asserts
six real target body calls, three total compilations, and compares every nonzero
result with independent source arithmetic. CPU computes full-cache misses.
This proves numerical mixed execution and reuse on this device. It does not
establish persistent GPU weight residency, allocator coverage, asynchronous
overlap or a latency improvement. No CUDA execution was attempted.

Builds use two jobs, disabled incremental compilation and stripped development
debug info in a separate target directory. Executions hold the existing shared
Darwin flock inode; the Linux-only hostlock script is not used to make Darwin
liveness claims. No whole-model checkpoint was loaded for these bounded tests.
