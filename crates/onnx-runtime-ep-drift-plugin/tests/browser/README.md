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
module. The Rust Drift provider can also be compiled as a side module using
`CXXFLAGS_wasm32_unknown_emscripten=-fPIC` and the following command.

```sh
CARGO_PROFILE_RELEASE_OPT_LEVEL=s cargo rustc --release --target wasm32-unknown-emscripten \
  -p onnx-runtime-ep-drift-plugin --lib -- -C link-arg=-sSIDE_MODULE=1
```

## Strict Session integration

Chrome with hardware WebGPU and WebAssembly JS Promise Integration (JSPI) can
exercise the full synchronous Rust Session API through a promising Wasm export.
Install the Emscripten target for the pinned Rust toolchain, activate SDK 7.0.3,
and use this fixture from the repository root.

```sh
rustup target add wasm32-unknown-emscripten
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

The strict test requires the Session to compile a single Drift partition with
CPU fallback disabled, produce the exact Add output, submit hardware WebGPU
work, and map an output buffer asynchronously.

Application hosts can link `native/emscripten/preload.c`, export
`_nxrt_drift_browser_open_library` and the `ccall` and `FS` runtime methods,
and use `preloadDriftLibraries` from `native/emscripten/preload.mjs`. Supply
each library URL and its virtual path in dependency order after the main
module initializes. Keep the paths used by Session and the Drift backend
configuration identical to those given to the loader. The loader retains
successful handles until the host module is destroyed.
