# Build features

The Native and ONNX Runtime backends use different CUDA providers. Cargo features
enable the host routes. Native CUDA loads its kernels from a separate plugin
image; select the backend explicitly when comparing execution paths.

## The two CUDA paths

| Feature | Execution provider | Needs a CUDA toolkit to build? | Ships in |
| --- | --- | --- | --- |
| `ort-cuda` | ONNX Runtime's built-in `CUDAExecutionProvider` | No. GPU ONNX Runtime arrives at runtime from the `onnxruntime-gpu` wheel. | The Python wheels |
| `native-cuda` | `nxrt-ep-cuda-plugin` loaded at runtime | No. Build or install the CUDA-enabled plugin separately. | Native hosts |

`native-cuda` is a **strict superset** of `ort-cuda`: it enables everything
`ort-cuda` does and adds `native-backend` and the Native plugin selection path.

They are deliberately **not merged into one `cuda` feature**. The CUDA wheels are
built from the same crates with `--features ort-cuda` precisely so that no CUDA
code is bundled and no CUDA toolkit is required on the wheel builders
(`.github/workflows/wheels.yml`, `.github/workflows/publish.yml`).

## Checking what you actually built

The concrete CUDA EP must not be a normal or build dependency of a production host:

```bash
cargo tree --locked --edges normal,build -p nxrt-cli --features native-cuda
```

The tree does not contain `nxrt-ep-cuda`. Direct CUDA kernel references in test
targets are development dependencies and use the default CUDA 13.0 test baseline.

## Which crates offer a choice

A crate that offers a choice must name the choice. A crate with only one CUDA
path keeps the plain `cuda` name, because there is nothing there to confuse it
with.

| Crate | CUDA features |
| --- | --- |
| `nxrt-cli` | `ort-cuda`, `native-cuda` |
| `nxrt-server` | `ort-cuda`, `native-cuda` |
| `nxrt-engine` | `ort-cuda`, `native-cuda` |
| `nxrt-bench` | `ort-cuda`, `native-cuda` |
| `nxrt-genai-capi` | `ort-cuda` only — the C ABI has no native path |
| `nxrt` (Rust) | `cuda` — ONNX Runtime reference support |
| `nxrt-python` (`nxrt.genai`) | Default `genai` uses Native CPU; `cuda` enables Native CUDA, `ort-cuda` enables explicit ORT CUDA reference support |
| `nxrt-ort` | `cuda` — it *is* the ONNX Runtime binding |
| `nxrt-session`, `nxrt-ep-cuda`, `nxrt-python` | `cuda` — native only, no alternative |

## `native-cuda` implies `native-backend`

`native-cuda` enables the Native session that selects the plugin. Install the
matching plugin image beside the host or set `ONNX_GENAI_CUDA_EP_LIB` to its
absolute path. A requested CUDA session does not fall back to CPU if it cannot
load the plugin or compile a complete Device plan.

`native-backend` on its own (without `native-cuda`) remains valid and means the
native CPU backend.

## CUDA API version

Orthogonal to the above, and unambiguous. Exactly one of `cuda-12060`,
`cuda-12080`, `cuda-12090`, `cuda-13000` selects the driver API binding set;
`cuda-13000` is the default. Use `--no-default-features` when overriding. These
never build-depend on a toolkit — the driver is `dlopen`ed at runtime.

## Common invocations

```bash
# Build the Native CUDA host and its plugin (Linux).
cargo build --locked --release -p nxrt-cli --features native-cuda --bin nxrt
cargo build --locked --release -p nxrt-ep-cuda-plugin --features cuda
export ONNX_GENAI_CUDA_EP_LIB="$PWD/target/release/libnxrt_ep_cuda_plugin.so"

# The wheel-compatible path.
cargo build --release -p nxrt-cli --no-default-features \
  --features cuda-13000,ort-cuda,nxrt-server/metrics --bin nxrt

# A/B the two providers in one bench binary.
cargo build --release -p nxrt-bench --features native-cuda,ort-cuda \
  --bin profile_native
```

Default Native CUDA generation requires authored decoder I/O metadata and
device-resident weights. It currently processes prompt tokens through the
single-token Device plan; weight offload, batched prefill and speculative
decoding are not supported by this route. The Session API separately exposes
fixed-state aliasing and graph capture for complete eligible Device plans.
