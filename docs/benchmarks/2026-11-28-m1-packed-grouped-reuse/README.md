# Packed grouped expert reuse on Apple M1 Max

Measured on Apple M1 Max (10 logical CPUs, 32 GiB), macOS arm64. Rayon was configured to 4; the measured packed grouped kernel executes serially. Native CPU backend, release profile, CPU codegen-units=1, MLAS disabled. No GPU result is implied.

The same benchmark source was linked against parent and candidate CPU code. Four complete processes ran in before/after/after/before order under the shared host lock. Each process warms both graph arms and alternates their five timed samples; each sample averages three session runs. The table combines ten packed/fused samples per revision. All runs check fused placement and numerical agreement before timing. CPU time for each full test process is recorded separately from compilation in `results.json`.

| Workload | Format | Before ms | After ms | Before / after |
|---|---|---:|---:|---:|
| MatMul(64) | gguf:q8_0 | 9.161 | 9.111 | 1.005 |
| MatMul(64) | gguf:q4_k | 12.085 | 12.063 | 1.002 |
| Grouped { repeated: false } | gguf:q8_0 | 15.405 | 15.397 | 1.001 |
| Grouped { repeated: false } | gguf:q4_k | 39.635 | 39.568 | 1.002 |
| Grouped { repeated: true } | gguf:q8_0 | 15.751 | 6.118 | 2.574 |
| Grouped { repeated: true } | gguf:q4_k | 39.369 | 16.608 | 2.370 |

Repeated routes share two experts across four activation rows. Expert groups reuse one canonical decoded block while each occurrence keeps its original accumulation order and output slot. Unique routes retain the original traversal after route classification; strided/unaligned activation rows retain the existing per-token snapshot path. The supported-format tests compare exact output bits, including duplicate selections and nonfinite activations.

The repeated-route effect (2.57x Q8_0, 2.37x Q4_K here) exceeds both same-arm spread and movement in the untouched MatMul(64) controls (under 0.6%). Unique-route distributions overlap. This is a workload- and CPU-specific result. Whole-model token throughput and whole fused routed-MoE batching remain separate measurements.

The operation still uses one admitted workspace lane. This fixture adds 64 bytes for an occurrence permutation; the normalized route vector and staging already existed. The existing 1 KiB decoded-block stack remains bounded, and no dense expert bank is materialized. Multi-route strided/unaligned calls currently reserve and initialize the same additional permutation even when they use the original traversal; unique routes incur classification/sorting before that traversal. The 4096-call governed-workspace test retains its zero warm issuer-callback assertion.

## Reproduction

Use the benchmark source in this change for both revisions; the parent version did not include repeated-route input data. Runtime source and executable SHA-256 hashes, the shared benchmark hash, raw samples, and CPU-time observations are in [results.json](results.json).

```sh
RAYON_NUM_THREADS=4 cargo test --release -p onnx-runtime-session \
  --test packed_fusion_perf packed_fusion_cpu_release_ab \
  -- --exact --ignored --nocapture --test-threads=1
```

Acquire the same host scheduling lock used by other sessions before building or timing. Build each executable once, retain the two binaries, and run them in ABBA order without recompiling between samples. The benchmark is synthetic and needs no model download.
