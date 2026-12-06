# ML Drift execution provider

The backend adapters build against ML Drift commit
`a575efa02cd528d9e3bbe7f6e1d2d865fcd6cb3a`. Use Bazel 8.0.0 or a Bazel
launcher that honors the upstream version pin.

```sh
BAZEL=/path/to/bazel-8.0.0 tools/ml-drift/run-backend-probe.sh /path/to/ml-drift metal
```

The probe compiles an FP32 Add → Mul graph with ML Drift and executes the
requested backend. It exposes both node outputs and compares their logical
values with a host calculation. Each shape
uses three input sets with one compiled context. The five-channel case checks
the logical boundary of a tensor with channel padding. The runner stages the
probe in a temporary Bazel package in the upstream checkout and removes that
package on exit.

## Backend interface

`drift_backend.h` defines the C boundary used by the probe. A compiled graph
owns its backend context and can be reused across requests. The shared graph layer
serializes calls on each compiled graph. Its lowering covers same-shape dense
FP32 Add and Mul. Host staging is explicit.

| Probe argument | Shared library Bazel target | Backend dependency |
| --- | --- | --- |
| `metal` | `libnxrt_drift_metal.dylib` | Xcode and a Metal GPU |
| `opencl` | `nxrt_drift_opencl_backend` | A GPU OpenCL driver discoverable by ML Drift |
| `opengl_es` | `nxrt_drift_opengl_es_backend` | EGL and OpenGL ES 3.1 libraries |
| `webgpu` | `nxrt_drift_webgpu_backend` | Native Dawn registered as `@dawn` using the pinned checkout’s WebGPU setup |

The three portable targets receive their library prefix and extension from
Bazel. The WebGPU adapter uses native Dawn's synchronous readback. Current Dawn
headers use C++20. For direct Bazel invocations against these headers, pass
`--cxxopt=-std=c++20` with Clang or GCC and `--cxxopt=/std:c++20` with MSVC.
Browser WebGPU requires an async host integration and a browser-compatible
nxrt build.

## Cross-platform acceptance

Keep ONNX validation and lowering semantics shared across the upstream Metal,
OpenCL, OpenGL ES, and WebGPU backends. Select a backend explicitly, and report
device discovery and capability failures before claiming a partition. Validate
each backend on a system that exposes it, including Android for OpenCL and
OpenGL ES, Apple targets for Metal, and Dawn native and browser configurations
for WebGPU. A platform-independent C interface still needs an appropriate
deployment path on each target, including static integration on targets where
native shared-library loading is unavailable. Backend source coverage does
not imply a given operating system or driver has passed the probe.

## Integration and acceptance

1. Export an ORT-style EP plugin and load it through nxrt's
   `PluginExecutionPlan` and `PluginFusionPass`. The existing compile path can
   deliver a fused claim as one subgraph. Use its declared inputs, outputs,
   and initializer access to build the Drift model at Compile time.
2. Start with static FP32 elementwise operators and a host tensor boundary.
   Check standard domain, opset, rank, shape, dtype, and broadcasting before
   claiming a node. Keep one shared claim/lowering support definition.
   Check declared output descriptors and serialize access to a mutable
   inference context until per-run bindings and workspace ownership support
   concurrent encoding. Surface upstream compile and Metal command errors.
3. Run a two-node ONNX graph through nxrt with fallback disabled and confirm
   one compiled plugin artifact and physically completed Metal work. Compare
   against nxrt CPU across aligned and padded shapes. Also exercise a graph
   with an unsupported op and verify both explicit fallback and rejection.
4. Add a static projection subgraph and measure compile time, host staging,
   GPU execution, and end-to-end latency. Verify buffer layout before using
   Metal shared buffers. Rebinding, alignment, offset, allocator ownership,
   command completion, and host-memory accounting all need explicit tests.
5. Validate on a representative ONNX decoder. Report prefill and decode
   separately, including KV state placement, fallback nodes, transfers,
   throughput, and peak memory. Other Drift backends can reuse graph lowering
   when their tensor layout and ownership contracts have been verified.

The probe covers the upstream Metal compile and execution prerequisite.
Run steps 3–5 to establish nxrt execution, correctness, and performance.
