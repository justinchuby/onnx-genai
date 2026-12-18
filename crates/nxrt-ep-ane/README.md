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
conversion, IOSurfaces and the complete set of distinct weight banks.

Eligible regions are complete, bias-free `BlockQuantizedSwiGLU` operations
with three immutable banks and F32 boundaries. First execution decodes the
banks and compiles one ANE model per distinct set of weights and geometry.
One multi-function model shares constants between a fixed prefill tile and
single-row decode. The probe uses 128 rows per tile. The host writes directly
into reusable IOSurfaces, clears the unused tail and publishes only valid rows.
The cache retains the original byte owners for the provider lifetime and
serializes access to the same bank. Use a separate provider per loaded model.
Internal FP16 rounding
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
| Host reference | 593 | 49.8 | 1074 | 0.93 |
| ANE SwiGLU, host projection | 115 | 66.3 | 478 | 1.58 |
| ANE SwiGLU, Drift projection | 111 | 66.7 | 473 | 1.60 |
| ANE prefill only, Drift projection | 113 | 45.4 | 639 | 1.59 |

For both-phase execution replace `--ane-prefill-fp16` with `--ane-fp16`.
Each both-phase run compiled 24 shared programs. Across all four iterations
the 256-token workload executed 2496 ANE calls, including two tiles per
prefill block. All 25 predictions matched the host on this repeated input
and on a separate 84-token prompt with greedy feedback. A test of lengths
127, 128, 129, 255, 256, 257, 130 and 1 with two decode steps each gave a
minimum cosine similarity of 0.99987 and 24/24 matching argmax values for
ANE with Drift against the host. The tanh form of SiLU reduced average
relative L2 error against the host on these inputs from 3.34% to 0.73%
with ANE and host projection. Rounding can still affect other prompts.

First prefill took 1.11–2.72 s with the system compiler cache left intact
across both-phase runs. First decode took 16–18 ms. A traced Drift run
reported one mapped weight, zero weight upload, zero repack and 607744 direct
output bytes on each of 100 projections. ANE reads packed weights from the
retained mapping, converts to FP16 with tiled F32 scratch, and reuses its
IOSurfaces. Host activations still cross the surface boundary in both
directions. The probe counts their logical bytes in `ane_staged_bytes`.

### Reusing one session across request lengths

```sh
RAYON_NUM_THREADS=8 target/release/examples/native_checkpoint_probe \
  --ane-fp16 --benchmark 0 2 4 --prompt-lens 64,84,256,257,64 --last-logits \
  "$MODEL" /tmp/lengths 8589934592 512 100 200 300
cargo test --release --locked -p nxrt-ep-ane --lib -- \
  prefill::tests::shared_swiglu_handles_partial_tiles_and_decode --exact --ignored
```

Each length resets the KV state and uses a separate output prefix. On the
same machine this sweep reduced ANE compilations from 144 to 24 and peak RSS
from 4.62 to 1.98 GB compared with exact-shape compilation. The first forward
after returning to length 64 took 39 ms, down from 931 ms. The dedicated
hardware test checks nonzero offsets, guard values, uneven final tiles and
single-token reuse against a scalar reference.
