#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  printf 'Usage: %s /path/to/ml-drift-checkout /path/to/browser-test-dir\n' "$0" >&2
  exit 2
fi

test_dir=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$test_dir/../../../.." && pwd)
mkdir -p "$2"
output=$(cd "$2" && pwd)
cd "$repo"

NXRT_DRIFT_BROWSER_JSPI=ON "$test_dir/../../native/build-browser-backend.sh" \
  "$1" "$output/nxrt_drift_browser_backend.wasm"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$repo/target}"
export CARGO_PROFILE_RELEASE_OPT_LEVEL=s
export CARGO_PROFILE_RELEASE_DEBUG=0
export CARGO_PROFILE_RELEASE_STRIP=debuginfo
export CXXFLAGS_wasm32_unknown_emscripten="${CXXFLAGS_wasm32_unknown_emscripten:-} -fPIC"
export CARGO_TARGET_WASM32_UNKNOWN_EMSCRIPTEN_RUSTFLAGS="-C link-arg=-sSIDE_MODULE=1"
target=wasm32-unknown-emscripten
build="${CARGO_TARGET_DIR}/$target/release"
scratch=$(mktemp -d "${TMPDIR:-/tmp}/nxrt-drift-session.XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
cargo build --locked --release --target "$target" --message-format=json-render-diagnostics \
  -p onnx-runtime-session -p onnx-runtime-ep-drift-plugin --lib > "$scratch/artifacts.jsonl"
python3 - "$scratch/artifacts.jsonl" > "$scratch/externs" <<'PY'
import json
import sys

names = {
    "onnx_runtime_ep_cpu",
    "onnx_runtime_ir",
    "onnx_runtime_loader",
    "onnx_runtime_session",
}
with open(sys.argv[1], encoding="utf-8") as artifacts:
    for line in artifacts:
        event = json.loads(line)
        if event["reason"] != "compiler-artifact":
            continue
        name = event["target"]["name"]
        if name in names:
            for path in event["filenames"]:
                if path.endswith(".rlib"):
                    print(f"{name}={path}")
                    names.remove(name)
if names:
    raise SystemExit("missing Cargo artifacts: " + ", ".join(sorted(names)))
PY
rust_externs=()
while IFS= read -r crate; do
  rust_externs+=(--extern "$crate")
done < "$scratch/externs"

rustc --edition=2024 --target "$target" --crate-type staticlib -C opt-level=s \
  -L "dependency=$build/deps" -L "dependency=$CARGO_TARGET_DIR/release/deps" \
  "${rust_externs[@]}" "$test_dir/session_smoke.rs" -o "$scratch/session.a"
cp "$build/onnx_runtime_ep_drift_plugin.wasm" "$output/"
emcc -fPIC -O2 -c "$test_dir/../../native/emscripten/preload.c" -o "$scratch/preload.o"
em++ --no-entry -fwasm-exceptions --use-port=emdawnwebgpu -O2 \
  -sMAIN_MODULE=2 -sJSPI -sALLOW_MEMORY_GROWTH=1 -sSTACK_SIZE=8388608 \
  "-sJSPI_IMPORTS=['__asyncjs__ReadBufferDataJs','_dlopen_js']" \
  "-sJSPI_EXPORTS=['nxrt_browser_session_smoke']" \
  "-sEXPORTED_FUNCTIONS=['_nxrt_browser_session_smoke','_nxrt_drift_browser_open_library']" \
  "-sEXPORTED_RUNTIME_METHODS=['ccall','FS']" \
  "$scratch/session.a" "$scratch/preload.o" \
  "$output/nxrt_drift_browser_backend.wasm" "$output/onnx_runtime_ep_drift_plugin.wasm" \
  -o "$output/nxrt_browser_session.js"
cp "$test_dir/session.html" "$output/session.html"
cp "$test_dir/../../native/emscripten/preload.mjs" "$output/preload.mjs"
