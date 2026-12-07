#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
  printf 'Usage: %s /path/to/ml-drift-checkout /path/to/browser-test-dir [external-decoder-dir]\n' "$0" >&2
  exit 2
fi

test_dir=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$test_dir/../../../.." && pwd)
mkdir -p "$2"
output=$(cd "$2" && pwd)
session_source="$test_dir/session_smoke.rs"
maximum_memory=2147483648
if [[ $# -eq 3 ]]; then
  model_dir=$(cd "$3" && pwd)
  for asset in smollm2.onnx weights.data; do
    if [[ ! -f "$model_dir/$asset" ]]; then
      printf 'Expected external SmolLM2 asset %s\n' "$model_dir/$asset" >&2
      exit 2
    fi
    if [[ $model_dir != "$output" ]]; then
      cp "$model_dir/$asset" "$output/$asset"
    fi
  done
  session_source="$test_dir/decoder_smoke.rs"
  maximum_memory=4294967296
fi
cd "$repo"

NXRT_DRIFT_BROWSER_JSPI=ON "$test_dir/../../native/build-browser-backend.sh" \
  "$1" "$output/nxrt_drift_browser_backend.wasm"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$repo/target}"
export CARGO_PROFILE_RELEASE_OPT_LEVEL=s
export CARGO_PROFILE_RELEASE_DEBUG=0
export CARGO_PROFILE_RELEASE_STRIP=debuginfo
export CXXFLAGS_wasm32_unknown_emscripten="${CXXFLAGS_wasm32_unknown_emscripten:-} -fPIC"
if [[ -z ${BINDGEN_EXTRA_CLANG_ARGS_wasm32_unknown_emscripten:-} ]]; then
  emscripten_cache=$(em-config CACHE)
  export BINDGEN_EXTRA_CLANG_ARGS_wasm32_unknown_emscripten="--sysroot=\"$emscripten_cache/sysroot\""
fi
target=wasm32-unknown-emscripten
build="${CARGO_TARGET_DIR}/$target/release"
scratch=$(mktemp -d "${TMPDIR:-/tmp}/nxrt-drift-session.XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
cargo build --locked --release --target "$target" --message-format=json-render-diagnostics \
  -p onnx-runtime-session -p onnx-runtime-ep-drift-plugin --lib > "$scratch/artifacts.jsonl"
python3 - "$scratch/artifacts.jsonl" "$build" > "$scratch/externs" <<'PY'
import json
import sys
from pathlib import Path

target = Path(sys.argv[2]).resolve()
names = {
    "onnx_runtime_ep_cpu",
    "onnx_runtime_ir",
    "onnx_runtime_loader",
    "onnx_runtime_session",
    "prost",
}
with open(sys.argv[1], encoding="utf-8") as artifacts:
    for line in artifacts:
        event = json.loads(line)
        if event["reason"] != "compiler-artifact":
            continue
        name = event["target"]["name"]
        if name in names:
            for path in event["filenames"]:
                if path.endswith(".rlib") and Path(path).resolve().is_relative_to(target):
                    print(f"{name}={path}")
                    names.remove(name)
if names:
    raise SystemExit("missing Cargo artifacts: " + ", ".join(sorted(names)))
PY
rust_externs=()
while IFS= read -r crate; do
  rust_externs+=(--extern "$crate")
done < "$scratch/externs"

"${RUSTC:-rustc}" --edition=2024 --target "$target" --crate-type staticlib -C opt-level=s \
  -L "dependency=$build/deps" -L "dependency=$CARGO_TARGET_DIR/release/deps" \
  "${rust_externs[@]}" "$session_source" -o "$scratch/session.a"
cp "$build/onnx_runtime_ep_drift_plugin.wasm" "$output/"
emcc -fPIC -O2 -c "$test_dir/../../native/emscripten/preload.c" -o "$scratch/preload.o"
em++ --no-entry -fwasm-exceptions --use-port=emdawnwebgpu -O2 \
  -sMAIN_MODULE=2 -sJSPI -sALLOW_MEMORY_GROWTH=1 -sSTACK_SIZE=8388608 "-sMAXIMUM_MEMORY=$maximum_memory" \
  "-sJSPI_IMPORTS=['__asyncjs__ReadBufferDataJs','_dlopen_js']" \
  "-sJSPI_EXPORTS=['nxrt_browser_session_smoke']" \
  "-sEXPORTED_FUNCTIONS=['_nxrt_browser_session_smoke','_nxrt_drift_browser_open_library']" \
  "-sEXPORTED_RUNTIME_METHODS=['ccall','FS']" \
  "$scratch/session.a" "$scratch/preload.o" \
  "$output/nxrt_drift_browser_backend.wasm" "$output/onnx_runtime_ep_drift_plugin.wasm" \
  -o "$output/nxrt_browser_session.js"
cp "$test_dir/session.html" "$output/session.html"
cp "$test_dir/../../native/emscripten/preload.mjs" "$output/preload.mjs"
