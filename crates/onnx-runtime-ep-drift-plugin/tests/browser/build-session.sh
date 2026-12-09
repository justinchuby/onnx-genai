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
maximum_memory=4294967296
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
fi
cd "$repo"

NXRT_DRIFT_BROWSER_JSPI=ON "$test_dir/../../native/build-browser-backend.sh" \
  "$1" "$output/nxrt_drift_browser_backend.wasm"
node --input-type=module - "$output/nxrt_drift_browser_backend.wasm" <<'JS'
import {readFileSync} from 'node:fs';

const module = new WebAssembly.Module(readFileSync(process.argv[2]));
const exports = new Set(WebAssembly.Module.exports(module).map(({name}) => name));
if (!exports.has('nxrt_drift_api_v2')) {
  throw new Error('Drift Wasm backend is missing nxrt_drift_api_v2');
}
for (const symbol of ['nxrt_drift_api_v1', 'nxrt_drift_builder_api_v8',
  'nxrt_drift_builder_subgroup_shader_v1', 'nxrt_drift_builder_multi_output_shader_v1',
  'nxrt_drift_builder_cast_float16_words_v1']) {
  if (exports.has(symbol)) throw new Error(`Drift Wasm backend exports retired ${symbol}`);
}
JS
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
python3 "$repo/.github/scripts/drift_cargo_artifacts.py" rustc-args \
  "$scratch/artifacts.jsonl" "$build" \
  onnx_runtime_ep_cpu onnx_runtime_ir onnx_runtime_loader onnx_runtime_session prost \
  > "$scratch/rustc-args"
rust_args=()
while IFS= read -r -d '' argument; do
  rust_args+=("$argument")
done < "$scratch/rustc-args"

"${RUSTC:-rustc}" --edition=2024 --target "$target" --crate-type staticlib -C opt-level=s \
  "${rust_args[@]}" "$session_source" -o "$scratch/session.a"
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
