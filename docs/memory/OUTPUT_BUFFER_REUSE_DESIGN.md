# CPU MatMul output-buffer reuse

Pass validated contiguous f32 output storage directly to native GEMM and keep
workspace ownership outside the hot execution loop. Cover full output overwrite,
aliasing, numerical correctness, and non-f32 conversion paths when changing this
code. Benchmark the current native routes with matched shapes and worker counts.

```sh
cargo test --locked -p onnx-runtime-ep-cpu --test kernel_numeric_regression
cargo test --locked -p onnx-runtime-ep-cpu --test gemm_nn_workspace
cargo test --locked -p onnx-runtime-ep-cpu --lib native_kernel_reference::
cargo bench -p onnx-runtime-ep-cpu --bench kernels -- 'matmul/(medium|large)/generic/f32'
```

The [pre-removal design and measurements](2026-12-03-OUTPUT_BUFFER_REUSE_DESIGN.md) retain the original MLAS
full-execute and isolated-GEMM probes, including their commands and numerical
results. These historical measurements are not current native baselines; the
isolated MLAS probe no longer exists in the active tree.
