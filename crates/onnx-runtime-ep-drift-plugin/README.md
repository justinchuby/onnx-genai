# ML Drift execution provider

The plugin uses the nxrt Session plugin bridge. Set
`NXRT_ML_DRIFT_BACKEND_LIBRARY` to a backend library exposing the ABI in
[`drift_backend.h`](native/drift_backend.h). The bridge uses host
allocations at the boundary. The backend manages GPU allocations, dispatch,
and completion. Current operator coverage includes static FP32 elementwise operations, including broadcasting for rank at most four, FP32 MatMul with equal batch prefixes or a shared right matrix,
and row-wise Gather from an FP32 matrix with integer indices.

To exercise the physical GPU through the Session on macOS, first build the
Metal backend using the pinned ML Drift checkout, then build the nxrt plugin
and strict example.

```sh
crates/onnx-runtime-ep-drift-plugin/native/run-backend-probe.sh /path/to/ml-drift metal /absolute/path/libnxrt_drift_metal.dylib
cargo build -p onnx-runtime-ep-drift-plugin --lib --example strict_session
NXRT_ML_DRIFT_BACKEND_LIBRARY=/absolute/path/libnxrt_drift_metal.dylib \
  target/debug/examples/strict_session \
  target/debug/libonnx_runtime_ep_drift_plugin.dylib metal
```

The example requires `PluginExecutionProvider::without_cpu_fallback()`.
It checks that each Add → Mul graph is covered by one nxrt plugin partition,
compares six runs to a host calculation, and checks that an unsupported Sub
causes Session construction to fail. Plugin Compute currently dispatches one
Drift graph per supported node within the nxrt partition.

The plugin builds as a separate library, so building nxrt's default Session
does not require Bazel, a GPU SDK, or an ML Drift checkout.
