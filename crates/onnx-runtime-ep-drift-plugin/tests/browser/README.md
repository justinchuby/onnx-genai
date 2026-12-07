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

The build also emits `nxrt_drift_browser_backend.wasm` with the native Drift
ABI exports as an Emscripten side module. This test links the same backend
sources into its host. Full dynamic loading and execution through a browser
Session remain pending.
