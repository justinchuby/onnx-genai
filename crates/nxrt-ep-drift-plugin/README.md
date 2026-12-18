# ML Drift execution provider

ML Drift runs ONNX graphs on a GPU through the nxrt Session plugin. Rust owns
[operator implementations](src/operators), graph rewrites, and shader generation.
The [native bridge](native) exposes ML Drift primitives through
[`mldrift.h`](../nxrt-mldrift-sys/include/mldrift.h).

## Build on macOS

Use the ML Drift revision pinned in the [build workflow](../../.github/workflows/drift-ep.yml).
Build and deploy the backend and plugin from the same nxrt revision.

```sh
crates/nxrt-ep-drift-plugin/native/build-backend.sh \
  /path/to/ml-drift metal "$PWD/libnxrt_drift_metal.dylib"
cargo build --locked --release -p nxrt-ep-drift-plugin --lib
```

The build workflow also covers OpenCL, OpenGL ES, and WebGPU.

## Load the plugin

Set `NXRT_ML_DRIFT_BACKEND_LIBRARY` to the backend library and register the
Rust plugin as `ml_drift:metal` through `PluginExecutionProvider`.
For native GenAI applications using environment configuration, set:

```sh
export NXRT_ML_DRIFT_BACKEND_LIBRARY="$PWD/libnxrt_drift_metal.dylib"
export ONNX_GENAI_EP="plugin:$PWD/target/release/libnxrt_ep_drift_plugin.dylib|name=ml_drift:metal|device=GPU"
export ONNX_GENAI_ORT_SESSION_OPTIONS='session.disable_cpu_ep_fallback=1'
```

Use `HostPluginPlacement::Exclusive` in `NativePluginSpec::host` for the same strict
placement policy in Rust.

Whole-graph Drift can fuse `GroupedMatMul` with a supported `DequantizePacked`
producer or an equivalent verified model-local call. The decoded bank must
stay inside the fused region. The packed bank's byte length must be divisible
by four and at most `i32::MAX - 3` for signed shader indexing. The route table
must be nonempty whenever the partition has an output to compute. Projections
with the `-1` skip contract, dense banks, or decoded banks with outside uses
go through ordinary partitioning instead. Whole-graph constant `Pad` requires
an immutable FP32 fill scalar (or no fill), known axes, and provably nonnegative
extents. Cropping and unproved parameters use ordinary partitioning.
Whole-graph `TopK` selects the last axis with a positive constant `K`; other
axes or runtime `K` use the standalone operator.

## Verify on Metal

Run the [strict Session integration test](tests/strict_session.rs) with CPU
fallback disabled.

```sh
NXRT_ML_DRIFT_BACKEND_LIBRARY="$PWD/libnxrt_drift_metal.dylib" \
  NXRT_ML_DRIFT_TEST_PLUGIN="$PWD/target/release/libnxrt_ep_drift_plugin.dylib" \
  NXRT_ML_DRIFT_TEST_DEVICE=metal \
  cargo test --locked --release -p nxrt-ep-drift-plugin \
    --test strict_session -- strict_session --exact --ignored --nocapture
```
