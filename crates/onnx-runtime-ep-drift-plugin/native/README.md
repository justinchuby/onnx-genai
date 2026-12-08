# ML Drift execution provider

The backend adapters build against ML Drift commit
`a575efa02cd528d9e3bbe7f6e1d2d865fcd6cb3a`. Use Bazel 8.0.0 or a Bazel
launcher that honors the upstream version pin.

```sh
BAZEL=/path/to/bazel-8.0.0 crates/onnx-runtime-ep-drift-plugin/native/build-backend.sh /path/to/ml-drift metal /absolute/path/libnxrt_drift_metal.dylib
```

The builder stages a temporary Bazel package in the pinned upstream checkout
and writes a shared library for the nxrt plugin to load. The
[`strict_session` integration test](../tests/strict_session.rs) exercises the
library through nxrt Session with CPU fallback disabled.

## Backend interface

`drift_backend.h` defines the C boundary loaded by the nxrt plugin. A compiled graph
owns its backend context and can be reused across requests. The shared graph layer
serializes calls on each compiled graph. Its lowering covers dense FP32 elementwise operations, FP32 Transpose, last-axis
Softmax and ReduceMean, and FP32 MatMul with matching batches or a shared right matrix, and row-wise FP32
matrix Gather with integer indices. Narrow-element Gather preserves raw values
across partial words and stages unaligned host buffers. Host staging is explicit.

Fused-region FP32 Add validation and lowering run in Rust during compilation
through borrowed native builder handles. Other region lowerings remain native;
the plugin and backend must come from matching builds.

| Backend argument | Shared library Bazel target | Backend dependency |
| --- | --- | --- |
| `metal` | `libnxrt_drift_metal.dylib` | Xcode and a Metal GPU |
| `opencl` | `nxrt_drift_opencl_backend` | A GPU OpenCL driver discoverable by ML Drift |
| `opengl_es` | `nxrt_drift_opengl_es_backend` | EGL and OpenGL ES 3.1 libraries |
| `webgpu` | `nxrt_drift_webgpu_backend` | Native Dawn registered as `@dawn` using the pinned checkout’s WebGPU setup |

The three portable targets receive their library prefix and extension from
Bazel. The WebGPU adapter uses native Dawn's synchronous readback. Current Dawn
headers use C++20. For direct Bazel invocations against these headers, pass
`--cxxopt=-std=c++20` with Clang or GCC and `--cxxopt=/std:c++20` with MSVC.
The browser backend builds separately with Emscripten, using an imported
WebGPU device and asynchronous GPU readback. The [browser integration
test](../tests/browser/README.md) documents how to build the deployable
backend and verify a strict Session in Chrome. A browser host uses the
Emscripten loader to preload both side modules before creating a Session,
then uses JSPI to await GPU readback.

## Session integration

The [nxrt plugin](../README.md) loads the
selected backend library. To package a backend, pass an output-library path
as the third argument. Additional Bazel flags may follow `--`, for example
`-- --config=android_arm64` with the upstream Android toolchain configured.
Target-specific GPU SDKs and drivers are supplied by the deployment
environment.

The strict Session integration test checks partition coverage with CPU fallback
disabled. The [decoder validation](decoder-validation.md) compares ONNX
prefill and cached decode logits and KV outputs against nxrt CPU, with
an option to require every runtime node to execute through the EP.

For Metal shared KV, select a strict plugin device and set
`EngineConfig::native_shared_kv_axes` to the model's varying ONNX port axes.
Package load resolves the decoder ABI from workflow port and state roles.
An already-loaded Engine can also use `Engine::configure_plugin_shared_kv`
with an explicit decoder ABI. The Engine
discovers the allocator through the selected plugin's
[`nxrt_shared_tensor.h`](../../onnx-runtime-ep-api/include/nxrt_shared_tensor.h)
ABI. Subsequent `Engine::generate` and streaming calls get an empty prefix and
reuse the admitted model and weights. Set
`EngineConfig::native_shared_kv_profile_cache` to retain a bounded number of
idle shape executors for subsequent requests. Each cached executor retains
provider allocations. The cache is disabled by default. Prefixes and KV
buffers are request-owned and are released when each request ends.

On Metal 3 devices with Tier 2 argument buffers, shared tensor transfers
with similar copy sizes can pack or unpack several independent GPU
buffers in a single compute dispatch. The original ordered transfer path
handles overlapping destinations, smaller groups, and older devices.
`NXRT_DRIFT_METAL_TIMING=1` reports the actual dispatch count and logical
transfer count per direction. Set `NXRT_DRIFT_METAL_SERIAL_SHARED_COPY=1`
for a serial reference run using the same backend library.

Callers supplying their own compatible allocator can use
`Engine::configure_external_kv` or, for a single request,
`Engine::generate_with_external_kv`. The Engine's decoder must use the same
file-backed ONNX artifact. For other backends, use `NativeDecodeSession` with
the selected plugin and explicit shape overrides.

With `NXRT_ML_DRIFT_TEST_PLUGIN` and `NXRT_ML_DRIFT_BACKEND_LIBRARY` set,
run the end-to-end Engine test on Metal:

```sh
cargo test -p onnx-genai-engine --lib engine_external_kv_runs_declared_workflow_and_releases_scheduler -- --ignored --nocapture
```

The test uses a local fixture, streams three tokens through the package
workflow, and checks that an allocation failure releases the scheduler slot
before a second request succeeds.

The native GenAI decoder has an opt-in SmolLM2 hardware test. Run it
with an ONNX export and the matching plugin and backend libraries:

```sh
NXRT_ML_DRIFT_TEST_DECODER=/absolute/path/model-inferred.onnx \
  NXRT_ML_DRIFT_TEST_PLUGIN=/absolute/path/libonnx_runtime_ep_drift_plugin.dylib \
  NXRT_ML_DRIFT_BACKEND_LIBRARY=/absolute/path/libnxrt_drift_metal.dylib \
  NXRT_ML_DRIFT_TEST_DEVICE=metal \
  cargo test -p onnx-genai-engine --lib drift_native_decoder_runs_prefill_and_cached_decode -- --ignored --nocapture
```

For the fixed-shape decoder check on another backend, select `opencl`,
`opengl_es`, or `webgpu` and use the matching backend library. On Metal, set
`NXRT_ML_DRIFT_TEST_TOKENIZER` to the matching SmolLM2 tokenizer JSON along
with `NXRT_ML_DRIFT_TEST_SHARED_KV=1` to also run the standard Engine entry
point. The test authors a temporary package workflow from the ONNX port
contracts, enables shared KV at package load, and compares the emitted tokens
against the native CPU decoder from the same test run. Use the tokenizer from
the [pinned ONNX export revision](https://huggingface.co/onnx-community/SmolLM2-135M-Instruct-ONNX/blob/b8a5c0f183b78c55955a5364f610c36668b5e681/tokenizer.json).

Each phase must compile into one Drift partition. The test transfers
host KV snapshots between fixed-shape executors and compares prefill
and both cached decode steps against the native CPU decoder. Set
`NXRT_ML_DRIFT_TEST_SHARED_KV=1` with Metal to exercise the production
`NativeExternalKvDecoder` cursor. Supply the decoder ABI, the port axes
that vary with query and prefix length, and a shared allocator. The cursor
binds each present output to a fresh shared allocation and passes it to
the next executor as the corresponding past input. A failed forward
keeps the last committed prefix and its compiled shape profile. Changing
shapes recompiles the executor from the same admitted model and original
weight store. Report profile compilation separately from GPU execution timing.

## Platform evidence

The shared libraries used below were built with `build-backend.sh`. The
Session checks disable CPU fallback. The SmolLM2 test requires one Drift
partition in each phase and compares greedy tokens and logits against the
native CPU reference for prefill and two cached decode steps. The
[`b6f87ca7c` CI run](https://github.com/justinchuby/onnx-genai/actions/runs/47820415578)
published deployment artifacts for all six platform jobs. The downloaded
iOS artifact targets iOS 17 on arm64, Android targets AArch64, and Windows
and Linux target x86-64.

The desktop counts below include verified exported attention gradients,
including dynamic masks and implicit scale. They also include the narrow
normalization, exact integer and FP64 TopK, fixed-width Transpose, and direct
broadcast regressions. The local desktop counts use revision `577200948` and also cover narrow
Softmax, LogSoftmax and RMSNormalization, private INT64 view casts, and
private FP32 Pow fusion.
One additional mixed Session case checks explicit CPU fallback for FP64
`CDist` and `Inverse` while an independent FP32 region runs on Drift. The
same case verifies that strict placement rejects the FP64 nodes.

| Execution configuration | Evidence |
| --- | --- |
| macOS arm64, Metal | The M1 Max passed 410 Session checks. SmolLM2 passed with 60 shared KV outputs per step and zero host binding transfers. The macOS workflow also publishes both arm64 libraries, and the downloaded pair passed strict SmolLM2 prefill and cached decoding. |
| macOS arm64, OpenCL | The M1 Max passed 408 Session checks and the SmolLM2 fixed-shape decoder test. |
| macOS arm64, OpenGL ES | ANGLE SwiftShader passed 408 Session checks and the SmolLM2 fixed-shape decoder test. The local ANGLE Metal driver failed GLES 3.1 context creation. |
| macOS arm64, WebGPU | Native Dawn v20261204.172925 on the M1 Max passed 408 Session checks and the SmolLM2 fixed-shape decoder test. |
| iOS 17 target, arm64 | The iPhone 17 simulator passed 410 strict Session checks at `577200948`, including packed RMSNormalization and both typed CastView fusions. The Rust plugin and Metal backend also build for the iOS 17 arm64 device target. Signed physical-device execution remains pending. |
| Android ARM64 | The Android NDK r27c cross-build and artifact upload passed on GitHub Actions for the nxrt plugin, both GPU backends, and the strict Session executable. Physical-device execution remains pending. |
| Linux | The [Drift EP workflow](https://github.com/justinchuby/onnx-genai/actions/runs/47820415578/job/146633181953) built the native libraries and passed 396 Session checks on Mesa software OpenGL ES at `b6f87ca7c`. The job also passed the FP64 CPU fallback tests and compiled the native GenAI Engine. Physical GPU validation remains pending. |
| Windows x86-64 | The Windows 2025 runner built the OpenCL backend and nxrt plugin, checked the DLL exports, and uploaded the artifacts. Physical GPU validation remains pending. |
| Browser | The Emscripten 7.0.3 JSPI host and both side modules passed strict Session in Chrome on the Apple GPU. The local package passed Add, QMoE, routed GroupedMatMul, canonical SumToShape, exported attention value gradients with dynamic BOOL masks, BF16 and exact UINT64 TopK, FP16 LogSoftmax subnormal and invalid-row outputs, and exact HWC decoding for PPM and CMYK JPEG 2000. The browser decoder passed [SmolLM2 prefill and two cached decode steps against nxrt CPU](decoder-validation.md#browser-webgpu-decoder). |

Metal shared-buffer interop also needs verification of layout, alignment,
offset, allocator ownership, and command completion before bypassing host
staging. An nxrt partition may currently contain multiple Drift submissions.

## Desktop artifact installation and device qualification

The Drift workflow records `BUILD-METADATA.txt` and `SHA256SUMS` in each
platform artifact. Desktop artifacts also package `installation`,
`strict_session`, and `ml_drift_decoder` executables with the plugin and backend. Fresh-host jobs
verify the checksums and exercise
missing-plugin, missing-backend, and incompatible-backend Session errors.
The Linux fresh-host job also runs the packaged strict Session with Mesa
software OpenGL ES. Hosted-runner or Windows ARM64 emulation results are not
physical-GPU qualification.

These are CI artifacts, not versioned releases. They include the principal
project licenses and existing notices; a complete transitive dependency notice
inventory is still required before publishing a release.

For the decoder commands below, prepare the pinned FP32 SmolLM2 model as
described in [decoder validation](decoder-validation.md#trained-smollm2).
The decoder checks one strict EP partition, CPU logit and KV parity, and two
cached decode steps.

On a physical macOS Metal device, unpack the `drift-macos-15` artifact and run:

```sh
cd /path/to/drift-macos-15
shasum -a 256 -c SHA256SUMS
chmod +x installation strict_session ml_drift_decoder
export NXRT_ML_DRIFT_TEST_PLUGIN="$PWD/libonnx_runtime_ep_drift_plugin.dylib"
export NXRT_ML_DRIFT_BACKEND_LIBRARY="$PWD/libnxrt_drift_metal.dylib"
export NXRT_ML_DRIFT_TEST_DEVICE=metal
./installation --exact packaged_installation --ignored --nocapture
./strict_session strict_session --exact --ignored --nocapture
NXRT_DECODER_REQUIRE_FULL_EP=1 NXRT_DRIFT_SHARED_KV=1 NXRT_DRIFT_DECODE_STEPS=2 \
  ./ml_drift_decoder /path/to/model-inferred.onnx "$NXRT_ML_DRIFT_TEST_PLUGIN" \
  1,42,314,209,15,7,91,12 1 metal
```

On a physical Linux GPU with an installed OpenCL driver, unpack
`drift-ubuntu-24.04` and run:

```sh
cd /path/to/drift-ubuntu-24.04
sha256sum -c SHA256SUMS
chmod +x installation strict_session ml_drift_decoder
export NXRT_ML_DRIFT_TEST_PLUGIN="$PWD/libonnx_runtime_ep_drift_plugin.so"
export NXRT_ML_DRIFT_BACKEND_LIBRARY="$PWD/libnxrt_drift_opencl.so"
export NXRT_ML_DRIFT_TEST_DEVICE=opencl
./installation --exact packaged_installation --ignored --nocapture
./strict_session strict_session --exact --ignored --nocapture
NXRT_DECODER_REQUIRE_FULL_EP=1 NXRT_DRIFT_DECODE_STEPS=2 \
  ./ml_drift_decoder /path/to/model-inferred.onnx "$NXRT_ML_DRIFT_TEST_PLUGIN" \
  1,42,314,209,15,7,91,12 1 opencl
```

For Linux OpenGL ES, repeat with `NXRT_ML_DRIFT_TEST_DEVICE=opengl_es`,
`NXRT_ML_DRIFT_BACKEND_LIBRARY` set to the packaged
`libnxrt_drift_opengl_es.so`, and `opengl_es` as the decoder's final argument.
Configure EGL for the device's display or headless environment.

On a physical Windows GPU with an installed OpenCL driver, unpack
`drift-windows-2025` and run in PowerShell:

```powershell
cd C:\path\to\drift-windows-2025
Get-Content SHA256SUMS | ForEach-Object {
  $expected, $name = $_ -split '  ', 2
  if ((Get-FileHash -Algorithm SHA256 $name).Hash -ine $expected) {
    throw "SHA-256 mismatch for $name"
  }
}
$env:NXRT_ML_DRIFT_TEST_PLUGIN = Join-Path $PWD 'onnx_runtime_ep_drift_plugin.dll'
$env:NXRT_ML_DRIFT_BACKEND_LIBRARY = Join-Path $PWD 'nxrt_drift_opencl.dll'
$env:NXRT_ML_DRIFT_TEST_DEVICE = 'opencl'
.\installation.exe --exact packaged_installation --ignored --nocapture
.\strict_session.exe strict_session --exact --ignored --nocapture
$env:NXRT_DECODER_REQUIRE_FULL_EP = '1'
$env:NXRT_DRIFT_DECODE_STEPS = '2'
.\ml_drift_decoder.exe C:\path\to\model-inferred.onnx $env:NXRT_ML_DRIFT_TEST_PLUGIN `
  '1,42,314,209,15,7,91,12' 1 opencl
```

Each test executable must select exactly one test and report `1 passed; 0
failed`. The decoder must report one executed EP partition, zero host nodes,
and matching CPU outputs for all three phases. These checks do not replace
the recovery or performance work needed for qualification.

## iOS cross-build

The Drift EP workflow builds the device-target Metal library, Rust plugin,
strict Session and decoder executables for the `drift-ios-arm64` artifact.
The artifact includes `device.py` to stage each executable as an app and sign
it with a device provisioning profile. Staging and ad-hoc signature checks are
not physical-device qualification.

With the Xcode iOS SDK and the Rust `aarch64-apple-ios` target installed:

```sh
crates/onnx-runtime-ep-drift-plugin/native/build-backend.sh /path/to/ml-drift metal /absolute/path/libnxrt_drift_metal_ios.dylib -- \
  --platforms=@build_bazel_apple_support//platforms:ios_arm64 \
  --apple_platform_type=ios --ios_minimum_os=17.0
BINDGEN_EXTRA_CLANG_ARGS_aarch64_apple_ios="-isysroot $(xcrun --sdk iphoneos --show-sdk-path)" \
  IPHONEOS_DEPLOYMENT_TARGET=17.0 \
  cargo build --locked --target aarch64-apple-ios -p onnx-runtime-ep-drift-plugin \
    --lib
BINDGEN_EXTRA_CLANG_ARGS_aarch64_apple_ios="-isysroot $(xcrun --sdk iphoneos --show-sdk-path)" \
  IPHONEOS_DEPLOYMENT_TARGET=17.0 \
  cargo test --locked --target aarch64-apple-ios -p onnx-runtime-ep-drift-plugin \
    --test strict_session --no-run
BINDGEN_EXTRA_CLANG_ARGS_aarch64_apple_ios="-isysroot $(xcrun --sdk iphoneos --show-sdk-path)" \
  IPHONEOS_DEPLOYMENT_TARGET=17.0 \
  cargo build --locked --release --target aarch64-apple-ios -p onnx-runtime-session \
    --bench ml_drift_decoder
```

For a physical iOS device, unpack the `drift-ios-arm64` artifact on a Mac
with Xcode, prepare the pinned FP32 SmolLM2 model as described in
[decoder validation](decoder-validation.md#trained-smollm2), and use distinct
bundle identifiers covered by your provisioning profiles. The helper requires
Python 3.11 or newer. It rejects a decoder fixture whose SHA-256 differs from
the pinned model. Verify the artifact and stage both apps:

```sh
cd /path/to/drift-ios-arm64
shasum -a 256 -c SHA256SUMS
python3 device.py stage --kind session --artifact-dir "$PWD" \
  --bundle-id com.example.nxrt-session --output /path/to/NxrtSession.app
python3 device.py stage --kind decoder --artifact-dir "$PWD" \
  --bundle-id com.example.nxrt-decoder --output /path/to/NxrtDecoder.app \
  --model /path/to/model-inferred.onnx
```

For each app, provide a matching development profile, entitlements and signing
identity. The install phase prints the device's installed app path; use that
absolute `.app` path for the run phase. For example:

```sh
python3 device.py install --app /path/to/NxrtSession.app --device DEVICE_ID \
  --profile /path/to/session.mobileprovision --entitlements /path/to/session.entitlements \
  --identity "Apple Development: NAME (TEAM_ID)"
python3 device.py run --kind session --device DEVICE_ID --bundle-id com.example.nxrt-session \
  --remote-bundle /absolute/device/path/NxrtSession.app --log session-ios.log
python3 device.py install --app /path/to/NxrtDecoder.app --device DEVICE_ID \
  --profile /path/to/decoder.mobileprovision --entitlements /path/to/decoder.entitlements \
  --identity "Apple Development: NAME (TEAM_ID)"
python3 device.py run --kind decoder --device DEVICE_ID --bundle-id com.example.nxrt-decoder \
  --remote-bundle /absolute/device/path/NxrtDecoder.app --log decoder-ios.log
```

The Session command requires its exact test to pass once. The decoder requires
one executed Drift partition and zero host nodes for prefill and both cached
decode steps; the executable also checks CPU token and output parity. Keep the
logs, artifact checksums, device and driver details together. Signing,
installation and execution on a physical iOS device remain unverified.

For simulator validation, use Apple platform `ios_sim_arm64`, Rust target
`aarch64-apple-ios-sim`, and `xcrun --sdk iphonesimulator --show-sdk-path`.
The native Metal shared library and Rust plugin must both use the simulator
SDK. With an available, booted simulator, use the integration test executable
path printed by Cargo after building the test with `--no-run`:

```sh
SIMCTL_CHILD_NXRT_ML_DRIFT_BACKEND_LIBRARY=/absolute/path/libnxrt_drift_metal_sim.dylib \
  SIMCTL_CHILD_NXRT_ML_DRIFT_TEST_PLUGIN=/absolute/path/libonnx_runtime_ep_drift_plugin.dylib \
  SIMCTL_CHILD_NXRT_ML_DRIFT_TEST_DEVICE=metal \
  xcrun simctl spawn booted /absolute/path/strict_session-test-executable \
  --ignored --nocapture
```

## Android strict Session deployment

The Drift EP workflow's `drift-android-arm64` artifact contains both native
backends, the nxrt plugin, the strict Session and decoder executables, and the NDK C++
runtime required by the plugin. Use the backend supported by the device's
driver. The command below selects OpenCL. For OpenGL ES 3.1+, set the test
device to `opengl_es` and use `libnxrt_drift_opengl_es.so`.

```sh
adb shell mkdir -p /data/local/tmp/nxrt-drift
adb push /path/to/drift-android-arm64/. /data/local/tmp/nxrt-drift/
adb push /path/to/model-inferred.onnx /data/local/tmp/nxrt-drift/model-inferred.onnx
adb shell 'cd /data/local/tmp/nxrt-drift && chmod +x strict_session && \
  LD_LIBRARY_PATH="$PWD" \
  NXRT_ML_DRIFT_BACKEND_LIBRARY="$PWD/libnxrt_drift_opencl.so" \
  NXRT_ML_DRIFT_TEST_PLUGIN="$PWD/libonnx_runtime_ep_drift_plugin.so" \
  NXRT_ML_DRIFT_TEST_DEVICE=opencl \
  ./strict_session strict_session --exact --ignored --nocapture'
adb shell 'cd /data/local/tmp/nxrt-drift && chmod +x ml_drift_decoder && \
  LD_LIBRARY_PATH="$PWD" \
  NXRT_ML_DRIFT_BACKEND_LIBRARY="$PWD/libnxrt_drift_opencl.so" \
  NXRT_DECODER_REQUIRE_FULL_EP=1 NXRT_DRIFT_DECODE_STEPS=2 \
  ./ml_drift_decoder "$PWD/model-inferred.onnx" \
  "$PWD/libonnx_runtime_ep_drift_plugin.so" 1,42,314,209,15,7,91,12 1 opencl'
```
