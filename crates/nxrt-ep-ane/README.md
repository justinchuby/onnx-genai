# Apple Neural Engine execution provider

This opt-in macOS arm64 plugin lowers a closed nxrt graph to MIL with
[ane](https://github.com/computer-graphics-tools/ane/tree/ff3dfdb0af57d5d6624fc48ba94f9773b2ea547e).
It requires private AppleNeuralEngine APIs and permission to allocate IOSurfaces.
Recheck hardware execution after OS updates.

## Build and verify

Run from the workspace root on Apple Silicon.

```sh
cargo build --locked --release -p nxrt-ep-ane
cargo test --locked --release -p nxrt-ep-ane --lib
NXRT_ANE_PLUGIN="$PWD/target/release/libnxrt_ep_ane.dylib" \
  cargo test --locked --release -p nxrt-ep-ane --test transformer -- \
  strict_transformer --exact --ignored --nocapture
```

Register the dylib with `NativePluginSpec::host`, registration, provider and
device label `ane`, and `HostPluginPlacement::Exclusive`. The
[Native session test](tests/transformer.rs) shows the full call sequence.
The CPU provider supplies host resources and runs a separate reference session.
The test requires exactly one fused plugin node. `NXRT_ANE_PLUGIN` is a test
variable pointing to trusted native code.

## Admission and execution

- One computed output, statically shaped FP16 tensors of rank 1–4 with
  positive dimensions, standard ONNX opsets 13–25.
- MatMul with rank at least two, Add, Mul, Relu, Softmax, Transpose and
  single-output LayerNormalization (opset 17+, last axis, vector scale and
  optional vector bias). The compiler makes the final hardware feasibility
  check. Compilation errors propagate to the caller.
- Host tensors cross the plugin boundary. The kernel stages inputs and outputs
  through reusable IOSurfaces and waits for completion on every call. Inline
  immutable weights become constants. Session-certified immutable boundary
  inputs upload once per compiled kernel. Runtime inputs refresh on every call.
- The provider currently requires the whole submitted graph to qualify. It
  has no packed quantization, dynamic KV cache, token generation loop or
  per-engine scheduling. The session test builds IR directly.

## Binding comparison

On Apple M5 Ultra, 96 GiB, macOS 27.2.1 build 26B131, the same FP16 MIL
and weights ran through the direct binding and
[mil_infer's Espresso interface](https://github.com/savageAZfck/mil_spec/blob/main/crates/mil_infer/src/e5rt.rs)
with the ANE mask. The workload was a single pre-norm encoder block with
one attention head, ReLU, two residuals and a 4× hidden expansion. Final outputs
matched bit for bit. Times below are microseconds, median of six round
medians, alternating route order, 10 warmups and 101 samples per measurement.

| Sequence × width | Route | Synchronous run | Host I/O alone | I/O + run |
|---|---|---:|---:|---:|
| 64 × 128 | ane | 143.5 | 1.50 | 137.1 |
| 64 × 128 | e5rt | 154.5 | 0.42 | 149.7 |
| 256 × 256 | ane | 175.4 | 5.00 | 147.4 |
| 256 × 256 | e5rt | 159.5 | 3.21 | 153.5 |

Each column measures a separate loop. Scheduling variation can exceed copy
costs. The timed compile/load calls took 40/85 ms for ane and 127/129 ms
for Espresso in that run. System compiler caches were left intact. The direct
binding provides explicit IOSurface reuse and avoids maintaining a second
private FFI layer. Neither route showed a consistent latency advantage.

The session test measures the full Native `run` call separately, including
plugin dispatch and host staging. It uses deterministic synthetic weights
and checks both the original and sign-flipped inputs against the CPU EP.

On the same M5 Ultra, five independent release test processes each ran 10
warmups and 101 measured calls per EP. The table reports the median and range
of the five p50 latencies in microseconds. Session construction is excluded.

| Sequence × width | CPU EP | ANE EP | Maximum absolute difference |
|---|---:|---:|---:|
| 64 × 128 | 129 (121–133) | 198 (182–228) | 0.00293 |
| 256 × 256 | 1,237 (1,218–1,299) | 274 (255–291) | 0.00488 |

The CPU EP won on the smaller graph. The larger graph ran about 4.5× faster
on ANE. These numbers apply only to this synthetic encoder on this machine.

## Host-staged GGUF inference

The in-process `prefill::MixedPrecisionProvider` accepts a session's host
provider and an explicit throughput profile. It reuses the host optimizer,
allocator and KV state. For each concrete activation shape it compares the
host compute estimate with ANE dispatch, activation staging and compute time.
The per-program cap covers FP16 weights only. Budget separately for transient
conversion, IOSurfaces and every cached shape specialization.

Eligible regions are complete, bias-free `BlockQuantizedSwiGLU` operations
with three immutable banks and F32 boundaries. First execution decodes the
banks and compiles one ANE program per selected region. Internal FP16 rounding
can change the greedy token. Small batches and unsupported regions continue
through the host provider. An admitted device failure propagates to the caller.

The optional packed target compares estimated single-row weight read time on
the host and device, including dispatch and F32 boundary transfers. It compiles
a single `PackedMatMul` through the trusted plugin ABI. Only the activation
and packed matrix enter this region. The model's dynamic cache stays outside.

```sh
cargo build --release --locked -p nxrt-engine --no-default-features \
  --features native-backend --example native_checkpoint_probe
cargo build --release --locked -p nxrt-ep-drift-plugin
# Set MODEL to the GGUF and NXRT_ML_DRIFT_BACKEND_LIBRARY to the Metal backend.
target/release/examples/native_checkpoint_probe --ane-prefill-fp16 \
  --drift-projection "$PWD/target/release/libnxrt_ep_drift_plugin.dylib" \
  --benchmark 1 3 24 --prompt-len 256 --last-logits \
  "$MODEL" /tmp/mixed 8589934592 512 100 200 300
```

Use a fresh output prefix for each run. Omit `--drift-projection` and its
path for ANE with host decode. Replace both accelerator options with
`--host-reference` for the CPU baseline. The probe records all forward
timings, saves F32 logits and reports completed accelerator calls. Benchmark
mode requires nonzero calls on each requested accelerator. Use
`--prompt-text TEXT --greedy-feedback` in place of `--prompt-len 256` and
omit the trailing IDs for autoregressive generation with the model tokenizer.

### Qwen2.5-0.5B-Instruct Q4_0 on M5 Ultra

The checkpoint was [Qwen's Q4_0 GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/blob/main/qwen2.5-0.5b-instruct-q4_0.gguf)
with SHA256 `7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed`.
Release builds used `RAYON_NUM_THREADS=8`, F32 KV, a 512-token context,
one warmup and three measured runs. The probe's rates are experimental
estimates for this machine. The table uses median prefill time, 24 divided by
median total decode seconds, median summed forward time, and process peak RSS.
It excludes model opening, tokenization, sampling and writing logits.

| 256 prompt tokens, teacher forcing | Prefill ms | Decode tokens/s | 25 forwards ms | Peak RSS GB |
|---|---:|---:|---:|---:|
| Host reference | 610 | 47.4 | 1117 | 0.94 |
| ANE SwiGLU, host projection | 109 | 68.1 | 461 | 2.22 |
| ANE SwiGLU, Drift projection | 112 | 63.6 | 490 | 2.24 |

For these ANE rows replace `--ane-prefill-fp16` with `--ane-fp16` to include
single-row SwiGLU when the estimated cost permits it. Both ANE runs used
48 programs, 24 per shape. Across all four iterations they executed 2400
SwiGLU calls. All 25 greedy choices matched the host for that repeated input.
On a separate 84-token natural-language prompt, greedy generation diverged at
prediction five with single-row FP16 enabled. Prefill-only ANE with Drift
matched all 25 choices on that prompt. Evaluate quality on the intended traffic.

First-use compilation matters. The mixed run's first prefill and first decode
took 1112 and 852 ms with system caches intact. Host-only execution can win
on short-lived sessions. A separate run with `NXRT_DRIFT_METAL_TIMING=1`
reported one mapped weight, zero weight upload, zero repack and 607744 direct
output bytes on each of 100 projections. ANE reads packed weights from the
retained mapping, converts to FP16 with tiled F32 scratch, and reuses its
IOSurfaces. Host activations still cross the surface boundary in both
directions. The probe counts their logical bytes in `ane_staged_bytes`.
