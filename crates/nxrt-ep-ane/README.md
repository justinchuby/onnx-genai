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
