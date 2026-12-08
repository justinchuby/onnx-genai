# Browser WebGPU integration test

This test launches a production native Drift backend with a browser-owned WebGPU
device. It executes an FP32 Add through the backend ABI and checks its exact
output, queue submission, and asynchronous GPU readback. Use a browser with an
available hardware WebGPU adapter. The backend rejects fallback adapters.

Activate Emscripten SDK 7.0.3. This SDK's Emdawnwebgpu port verifies the pinned
port download. CMake, Ninja, Python, a native C++ compiler for the host FlatBuffers
compiler, and Git are required. Use the following commands from the repository root.

```sh
git clone https://github.com/google-ai-edge/ml-drift.git /tmp/ml-drift-browser
git -C /tmp/ml-drift-browser checkout a575efa02cd528d9e3bbe7f6e1d2d865fcd6cb3a
mkdir -p /tmp/nxrt-drift-browser-test
crates/onnx-runtime-ep-drift-plugin/native/build-browser-backend.sh \
  /tmp/ml-drift-browser /tmp/nxrt-drift-browser-test/nxrt_drift_browser_backend.wasm \
  /tmp/nxrt-drift-browser-test
python3 -m http.server 39753 --bind 127.0.0.1 --directory /tmp/nxrt-drift-browser-test
```

Open `http://127.0.0.1:39753/` in the browser and wait for `RESULT PASS`.
The test module links Emdawnwebgpu and uses Asyncify because the browser GPU
readback is asynchronous. It reports adapter identity and both WebGPU counters.

The same build emits `nxrt_drift_browser_backend.wasm` as an Emscripten side
module. The Rust Drift provider can also be compiled separately. Use the same
Emscripten SDK sysroot when generating its C ABI bindings.

```sh
BINDGEN_EXTRA_CLANG_ARGS_wasm32_unknown_emscripten="--sysroot=\"$(em-config CACHE)/sysroot\"" \
CXXFLAGS_wasm32_unknown_emscripten=-fPIC \
CARGO_PROFILE_RELEASE_OPT_LEVEL=s cargo build --locked --release --target wasm32-unknown-emscripten \
  -p onnx-runtime-ep-drift-plugin --lib
```

## Strict Session integration

The Drift EP workflow publishes the browser Session host and both provider
modules as the `drift-browser-webgpu` artifact. The packaging job verifies
that the Wasm plugin exports its C ABI and leaves `InferenceSession` method
symbols in the host module.

Chrome with hardware WebGPU and WebAssembly JS Promise Integration (JSPI) can
exercise the full synchronous Rust Session API through a promising Wasm export.
Install the Emscripten target for the pinned Rust toolchain, activate SDK 7.0.3,
and use this fixture from the repository root.

```sh
rustup +1.98.0 target add wasm32-unknown-emscripten
crates/onnx-runtime-ep-drift-plugin/tests/browser/build-session.sh \
  /tmp/ml-drift-browser /tmp/nxrt-drift-browser-session
python3 -m http.server 39753 --bind 127.0.0.1 --directory /tmp/nxrt-drift-browser-session
```

Open `http://127.0.0.1:39753/session.html` and wait for `RESULT PASS`. This test
builds a separate Emscripten main module, Rust EP side module, and native Drift
side module. The main module adopts the browser GPU device. It asynchronously
opens both exact paths in Emscripten's virtual filesystem before calling
Session and retains the handles with `RTLD_NODELETE` for its lifetime. The
synchronous Session and plugin library opens can then resolve the loaded
handles without suspension through JavaScript loader frames. JSPI handles
suspension for the GPU output copy while preserving Wasm exception handling.

The strict test requires the Session to compile one Drift partition per graph
with CPU fallback disabled. It checks exact Add output and runs QMoE three
times with immutable packed expert banks, changing router logits, and a
signed-zero tie. It runs GroupedMatMul twice with different INT64 routes and
checks the exact output order. It loads a serialized ONNX model with a
canonical SumToShape function and verifies the retained GPU partition. It
checks value gradients of real exported ONNX attention models, including
NaN propagation through the causal additive mask and dynamic BOOL masks.
It verifies packed BF16 and exact UINT64 TopK values and tie order, exact
fixed-width Trilu bits for odd shapes and dynamic diagonals, and checks a
subnormal FP16 LogSoftmax output and NaN propagation. It checks FP16 and BF16
binary arithmetic with odd-sized outputs, scalar broadcasting and subnormal
rounding. It also checks FP16 ReduceMean with odd-sized tensors and bit-exact
no-op behavior, FP16 Sqrt special values, and FP16 RMSNormalization with a BF16
scale and BF16 output. It verifies bit-preserving FP16, BF16, UINT8 and UINT64
ConstantOfShape fills with odd element counts, FP16 and Complex128 Expand,
bit-preserving FP16 Concat across partial words, and FP16 MatMul with a static
output.
It decodes PPM and CMYK JPEG 2000 and checks the runtime HWC shapes and exact
RGB pixels. The GPU graphs submit hardware WebGPU work and map output buffers
asynchronously.

Application hosts can link `native/emscripten/preload.c`, export
`_nxrt_drift_browser_open_library` and the `ccall` and `FS` runtime methods,
and use `preloadDriftLibraries` from `native/emscripten/preload.mjs`. Supply
each library URL and its virtual path in dependency order after the main
module initializes. Keep the paths used by Session and the Drift backend
configuration identical to those given to the loader. The loader retains
successful handles until the host module is destroyed.

## Real decoder regression

The packaged Session host includes an optional test using the FP32
SmolLM2-135M-Instruct ONNX export with `input_ids`, `attention_mask`, `position_ids`, and
`past_key_values.*` / `present.*` ports. Externalize its initializer data
without changing the graph or weights using Python's `onnx` package. Run
the shared decoder preparation script first to add inferred intermediate
value information.

```sh
python3 crates/onnx-runtime-ep-drift-plugin/native/decoder_prepare.py \
  /path/to/model.onnx /path/to/model-inferred.onnx
python3 - /path/to/model-inferred.onnx /tmp/nxrt-smollm2-external <<'PY'
from pathlib import Path
import sys
import onnx

destination = Path(sys.argv[2])
destination.mkdir(parents=True, exist_ok=True)
model = onnx.load(sys.argv[1])
onnx.save_model(
    model, destination / "smollm2.onnx", save_as_external_data=True,
    all_tensors_to_one_file=True, location="weights.data", size_threshold=4096,
)
PY
crates/onnx-runtime-ep-drift-plugin/tests/browser/build-session.sh \
  /tmp/ml-drift-browser /tmp/nxrt-drift-browser-decoder /tmp/nxrt-smollm2-external
python3 -m http.server 39753 --bind 127.0.0.1 --directory /tmp/nxrt-drift-browser-decoder
```

Open `http://127.0.0.1:39753/session.html?decoder=1`. The host allows Wasm
memory growth up to 4 GiB for this fixture. It uses explicit Session port
dimension overrides for an eight-token prefill and two one-token decode
profiles. It requires one Drift partition at each step, disables CPU
fallback, and reuses the previous KV outputs as the next Session's inputs.
It checks the three expected greedy tokens and WebGPU dispatch and readback
counters. This Session binding path stages KV values via host memory.

Append `&cpu=1` to compare the complete final-position logit row at each step
against an independent CPU Session using the same prompt and generated
tokens. The fixture checks the greedy token and a maximum absolute logit
error below 0.005, matching the native decoder regression.
