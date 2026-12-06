#!/usr/bin/env bash
set -euo pipefail

usage() {
  printf 'Usage: %s /path/to/ml-drift-checkout {metal|opencl|opengl_es|webgpu} [output-library] [-- bazel-flags...]\n' "$0" >&2
  exit 2
}
if [[ $# -lt 2 ]]; then usage; fi

backend=$2
case "$backend" in
  metal) library_target=libnxrt_drift_metal.dylib ;;
  opencl|opengl_es|webgpu) library_target=nxrt_drift_${backend}_backend ;;
  *) printf 'Unsupported ML Drift probe backend: %s\n' "$backend" >&2; exit 2 ;;
esac

source_dir=$(cd "$(dirname "$0")" && pwd)
drift_dir=$(cd "$1" && pwd)
shift 2
output_library=
if [[ $# -gt 0 && $1 != -- ]]; then
  output_library=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
  shift
fi
if [[ $# -gt 0 ]]; then
  if [[ $1 != -- ]]; then usage; fi
  shift
fi
revision=a575efa02cd528d9e3bbe7f6e1d2d865fcd6cb3a
if [[ $(git -C "$drift_dir" rev-parse HEAD) != "$revision" ]]; then
  printf 'Check out ML Drift %s before running the probe.\n' "$revision" >&2
  exit 2
fi

probe_dir=$(mktemp -d "$drift_dir/nxrt_drift_probe.XXXXXX")
probe_files=(BUILD backend_internal.h backend_probe.cc drift_backend.cc drift_backend.h
             gl_backend.cc metal_backend.mm opencl_backend.cc webgpu_backend.cc)
cleanup() {
  for file in "${probe_files[@]}"; do rm -f "$probe_dir/$file"; done
  rmdir "$probe_dir"
}
trap cleanup EXIT
for file in "${probe_files[@]}"; do cp "$source_dir/$file" "$probe_dir/"; done
cd "$drift_dir"
bazel_flags=(-c opt)
platform=$(uname -s)
if [[ $platform == Darwin ]]; then bazel_flags+=(--config=macos); fi
if [[ $backend == webgpu ]]; then
  case "$platform" in
    MINGW*|MSYS*|CYGWIN*) bazel_flags+=(--cxxopt=/std:c++20) ;;
    *) bazel_flags+=(--cxxopt=-std=c++20) ;;
  esac
fi
bazel_flags+=("$@")
package="//${probe_dir##*/}"
if [[ -z "$output_library" ]]; then
  "${BAZEL:-bazel}" run "${bazel_flags[@]}" "$package:${backend}_probe"
else
  "${BAZEL:-bazel}" build "${bazel_flags[@]}" "$package:$library_target"
  library=$("${BAZEL:-bazel}" cquery "${bazel_flags[@]}" --output=files "$package:$library_target")
  if [[ ! -f "$library" ]]; then
    printf 'Expected one shared library for %s, got %s\n' "$library_target" "$library" >&2
    exit 1
  fi
  cp "$library" "$output_library"
  printf '%s\n' "$output_library"
fi
