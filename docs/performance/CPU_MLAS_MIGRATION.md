# CPU EP native validation

The CPU EP is native-only. The `mlas` feature, `mlas-sys`, vendored integration,
and reference-only APIs and benchmarks have been removed. This does not establish
performance parity with historical MLAS measurements. MLAS attribution and license
notices remain for derived implementation work.

Independent mathematical oracles cover GEMM, Softmax, SDPA, activations, and Conv.
Native dispatch and governed workspace tests exercise actual execution routes.

```sh
cargo test --locked -p onnx-runtime-ep-cpu --lib native_kernel_reference::
cargo test --locked -p onnx-runtime-ep-cpu --test conv_native_reference
cargo test --locked -p onnx-runtime-ep-cpu --test native_dispatch_observation
cargo test --locked -p onnx-runtime-ep-cpu --all-features
cargo test --locked -p onnx-runtime-ep-cpu-plugin --test artifacts_are_mlas_free
```

The [pre-removal roadmap and measurements](2026-12-03-CPU_MLAS_MIGRATION.md) are historical. Their feature
commands, route names, and source references describe the earlier tree.
