# Build features

The CLI and server use the native backend by default. The default build
includes native CPU execution. For GPU execution, build or install the
provider the selected backend will use.

## Choose a CUDA path

| Path | How to enable it | Who executes the graph? |
| --- | --- | --- |
| Native CUDA built into the CLI or server | Build with `native-cuda` and select a CUDA device with `--device cuda`. | nxrt's `nxrt-ep-cuda`. |
| Native CUDA plugin | Load the `nxrt-ep-cuda-plugin` library through a supported native host interface. See the [plugin guide](architecture/EP_PLUGIN_ABI.md). | The same nxrt CUDA provider, delivered as a separate library. |
| ONNX Runtime CUDA reference | Use a build with `ort-cuda`, install the GPU ONNX Runtime, and select the ORT backend and a CUDA device. | ONNX Runtime's CUDA execution provider. |

On the CLI, `native-cuda` enables the native backend, the built-in
CUDA EP, and the reference `ort-cuda` feature. That build can run either backend;
the run configuration still decides which one executes. Native CUDA loads the
driver and device libraries at runtime and uses NVRTC for kernels that need
runtime compilation.

The `ort-cuda` package extra installs the reference runtime dependencies; it
does not install the nxrt CUDA EP. The Windows and Linux server wheels include
the reference CUDA feature for explicit ORT use. Native CPU inference does not
require ORT.

## Check what is running

Use `cargo tree -p nxrt-cli --features native-cuda -i nxrt-ep-cuda` to check the
built-in provider's dependency path. A dynamically loaded plugin does not appear
there. At runtime, check the selected backend, device, and placement or fallback
report. Ask for the same backend and precision when comparing two builds.

## Crate-specific features

`nxrt-cli`, `nxrt-engine`, and `nxrt-bench` expose `native-cuda`
and `ort-cuda`. For Python, the `cuda` feature does not link the native CUDA EP;
see the [Python runtime guide](../crates/nxrt-python/README.md) for its explicit
native plugin interface and optional reference backends.

The `cuda-12060`, `cuda-12080`, `cuda-12090`, and `cuda-13000` features select the
CUDA API binding set separately from the inference backend. The default CLI
build uses `cuda-13000`. To select another version, use
`--no-default-features`, add exactly one CUDA version, and restore the backend
and other features needed by the application.

`nxrt-server` and `nxrt-serving` have no CUDA feature selectors. The CLI
selects provider features on `nxrt-engine` directly. For a custom binary,
select them on the engine dependency or on the Cargo command line. For
example, build the standalone HTTP binary with
`cargo build -p nxrt-server --features nxrt-engine/native-cuda,nxrt-engine/cuda-13000`.

The HTTP metrics endpoint formats the engine's public provider snapshots.
A scrape observes the built-in provider or the CUDA plugin already retained
by the EP API. It never loads a plugin. Missing telemetry omits that family
of metrics. The existing `onnx_genai_cuda_weight_offload_*` names are preserved.

## Examples

```sh
# Built-in CUDA EP, with native CPU and reference backends available.
cargo build --locked --release -p nxrt-cli --features native-cuda --bin nxrt

# Native CPU and optional ORT CUDA, without the built-in nxrt CUDA EP.
cargo build --locked --release -p nxrt-cli --no-default-features \
  --features native-backend,cuda-13000,ort-cuda,nxrt-server/metrics --bin nxrt
```

See [Native CUDA decode](execution/NATIVE_CUDA_DECODE.md) for an example of
selecting the native device when running a model.
