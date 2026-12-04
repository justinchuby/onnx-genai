# Complete expert cost calibration

The optional `expert-cost-calibration` Session feature enables Full-trace selection and synchronous fragment events for independently placed affine GroupedMatMul expert bodies. It does not install measured coefficients or change default placement. Ordinary builds compile out the new instrumentation.

`cpu.expert.selection` records the complete group's global expert ID, task count, actual nonempty token-tile fragments and chosen target. `cpu.expert.fragment` spans native CPU activation/down projection or foreign gather/preparation/body/contribution copy, ending before the shared weighted fold. Only successful fragments from a successful complete Run may be interpreted. Same-thread child instrumentation uses the active parent's trace context, including Session-local collectors; the global worker context is not a fallback.

## Build and run

Build and run under the machine's established shared measurement lock, holding it for the complete interleaved sweep. On this Mac the recorded protocol uses the existing Darwin flock path and inode, rather than the Linux-only `scripts/hostlock.sh`.

```sh
cargo build --release -p onnx-runtime-session \
  --features expert-cost-calibration --bench expert_cost_calibration \
  --message-format=json
```

Use the executable named by the actual Cargo compiler-artifact row. Verify its source/manifest, `fresh=false`, optimization level 3, frozen `harness=false` configuration and executable hash. Cargo may report `profile.test=true` for this custom bench purpose; that field alone does not identify a libtest harness.

```sh
/path/to/verified/expert_cost_calibration \
  --arm cpu --plugin /path/to/production-mlx.dylib \
  --rows 64 --hidden 1024 --intermediate 1024 \
  --arena-mib 128 --iterations 3 --warmup 3 \
  --owner same --route clustered \
  --output /fresh/cpu.json --trace /fresh/cpu-root-trace.json
```

Both arms require the same real target plugin and compiled expert eligibility. Explicit forcing coefficients choose the native CPU branch or MLX body of the same routed implementation. These coefficients are controls, not measurements. Weights are six real external files admitted through the production mapping path. The fixture has three experts; it is not a large-model throughput benchmark.

The main timing pass has tracing disabled. Independent unfused numerical checks run outside each measured interval, reject nonfinite or insignificant reference signals, and prevent zero output from passing. A fresh Session then performs separate Full qualification with Run markers and batch histograms. Qualification timing is not a pure observer-overhead experiment because it uses a different Session.

## Interpretation

- `first_current_session_run` follows oracle execution and process setup. It is neither disk-cold nor GPU-cold.
- Warm A→B→A changes activations and clustered/sparse routes while keeping the selected expert task count fixed. Establish differing fragments from the actual trace, not the task count.
- New owner means new actual external files and mappings. OS caches are not purged; source import and physical device residency are different facts.
- Session wall time includes routing and other experts. Process CPU time describes host work, including in an MLX arm. Complete-fragment wall spans measure synchronous completion, not GPU-only kernel time.
- Fit row and fragment coefficients only when those inputs vary independently, with independent repetitions and held-out geometries. Inspect fragment batch histograms and residuals; the two-coefficient model can be insufficient.
- Preserve interleaved A/A controls, every raw sample, artifact/source/configuration hashes and lock provenance. A single MLX process cannot establish a reusable cost profile or a speedup.

## Recorded pilot

One CPU→MLX→CPU cohort ran on Apple M1 Max, 32 GiB, macOS 27.0.1, with one-thread controls, hidden/intermediate widths 1024, 64 token rows and 128 MiB per native arena class. The release build used Rust 1.98.0, optimization level 3 and the repository's single-codegen-unit CPU override. The resource-enabled [MLX EP #177](https://github.com/onnxruntime/onnxruntime-ep-mlx/pull/177) candidate and its owner-aware MLX SDK were pinned by the hashes in the evidence archive. The same selected expert received 16 rows in both route layouts. Actual Full events proved one batch of 16 versus four batches of 4. Every Run passed an independent unfused numerical oracle; the pinned production plugin loaded without core ORT.

The following are **sums of synchronous complete-fragment wall durations from separate Full qualification**, for expert 1. They are not GPU-only timing or whole-model speedup. There is only one MLX process; the six A and three B warm samples are within-process observations.

| Arm | Layout | Actual fragments | Warm n | Median ms | Range ms |
|---|---|---|---:|---:|---|
| cpu-before | clustered | 1 × 16 | 6 | 47.806 | 46.214–49.691 |
| cpu-before | sparse | 4 × 4 | 3 | 47.036 | 46.622–47.585 |
| mlx | clustered | 1 × 16 | 6 | 2.364 | 2.223–2.451 |
| mlx | sparse | 4 × 4 | 3 | 9.310 | 8.591–9.531 |
| cpu-after | clustered | 1 × 16 | 6 | 47.233 | 46.242–48.221 |
| cpu-after | sparse | 4 × 4 | 3 | 47.166 | 46.608–47.198 |

This pilot supports counting actual fragments rather than routed rows alone for this execution path. It does not establish reusable coefficients: further row counts, independent process cohorts, batch-size analysis and holdouts are needed. No fitted parameters are installed by this change.

Trace-off CPU controls before and after differed by 0.294 ms in the A median and 0.212 ms in B, within their recorded ranges. Qualification-minus-off differences varied in both directions, so they cannot be interpreted as pure tracing overhead. First Session runs and warmup are retained separately.

[Raw evidence archive](pilot-raw.tar.gz) contains every result, Full trace, process log, producer receipt, protocol, hardware metadata and independent analysis. [Evidence index](evidence-index.json) records each original path, length and SHA256. The original analysis verified the live executable before interpreting the data; its large executable and SDK binaries are not embedded in this archive. Historical absolute paths in raw receipts describe that run, rather than portable paths to files in a new checkout.
