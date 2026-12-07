#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
  printf 'Usage: %s /path/to/ml-drift-checkout /path/to/output.wasm [browser-test-dir]\n' "$0" >&2
  exit 2
fi
if ! command -v emcmake >/dev/null || ! command -v ninja >/dev/null; then
  printf '%s\n' 'Activate Emscripten SDK 7.0.3 and install Ninja before building the browser backend.' >&2
  exit 2
fi

native_dir=$(cd "$(dirname "$0")" && pwd)
upstream_dir=$(cd "$1" && pwd)
output_name=$(basename "$2")
if [[ $output_name != *.wasm || -d $2 ]]; then
  printf 'Expected an output .wasm file, got %s\n' "$2" >&2
  exit 2
fi
output_dir=$(cd "$(dirname "$2")" && pwd)
upstream_revision=a575efa02cd528d9e3bbe7f6e1d2d865fcd6cb3a
if [[ $(git -C "$upstream_dir" rev-parse HEAD) != "$upstream_revision" ]]; then
  printf 'Check out ML Drift %s before building the browser backend.\n' "$upstream_revision" >&2
  exit 2
fi

test_dir=""
if [[ $# -eq 3 ]]; then
  mkdir -p "$3"
  test_dir=$(cd "$3" && pwd)
fi

build_dir=$(mktemp -d "${TMPDIR:-/tmp}/nxrt-drift-browser.XXXXXX")
trap 'rm -rf -- "$build_dir"' EXIT
mkdir -p "$build_dir/source"
git -C "$upstream_dir" archive "$upstream_revision" | tar -xf - -C "$build_dir/source"
patch -d "$build_dir/source" -p1 < "$native_dir/emscripten/upstream.patch"
emcmake cmake -G Ninja -S "$build_dir/source/ml_drift" -B "$build_dir/build" \
  -DML_DRIFT_API=wgpu -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DCMAKE_CXX_FLAGS=-fwasm-exceptions \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DCMAKE_POLICY_DEFAULT_CMP0169=OLD \
  "-DNXRT_DRIFT_BROWSER_JSPI=${NXRT_DRIFT_BROWSER_JSPI:-OFF}" \
  "-DNXRT_DRIFT_BROWSER_TEST_DIR=$test_dir" \
  "-DNXRT_DRIFT_BROWSER_TARGET_FILE=$native_dir/emscripten/backend.cmake"
cmake --build "$build_dir/build" --target nxrt_drift_browser_backend
cp "$build_dir/build/nxrt_drift_browser_backend.wasm" "$output_dir/$output_name"
printf '%s\n' "$output_dir/$output_name"
if [[ -n $test_dir ]]; then
  cmake --build "$build_dir/build" --target nxrt_drift_browser_smoke
  cp "$native_dir/../tests/browser/index.html" "$test_dir/index.html"
fi
