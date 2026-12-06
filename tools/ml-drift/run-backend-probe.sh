#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 2 ]]; then
  printf 'Usage: %s /path/to/ml-drift-checkout {metal|opencl|opengl_es|webgpu}\n' "$0" >&2
  exit 2
fi

backend=$2
case "$backend" in
  metal|opencl|opengl_es|webgpu) ;;
  *) printf 'Unsupported ML Drift probe backend: %s\n' "$backend" >&2; exit 2 ;;
esac

source_dir=$(cd "$(dirname "$0")" && pwd)
drift_dir=$(cd "$1" && pwd)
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
if [[ $(uname -s) == Darwin ]]; then bazel_flags+=(--config=macos); fi
"${BAZEL:-bazel}" run "${bazel_flags[@]}" "//${probe_dir##*/}:${backend}_probe"
