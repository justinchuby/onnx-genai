#!/usr/bin/env bash
set -euo pipefail

usage() {
  printf 'Usage: %s /path/to/ml-drift-checkout {metal|opencl|opengl_es|webgpu} output-library [-- bazel-flags...]\n' "$0" >&2
  exit 2
}
if [[ $# -lt 3 || $3 == -- ]]; then usage; fi

backend=$2
case "$backend" in
  metal) library_target=libnxrt_drift_metal.dylib ;;
  opencl|opengl_es|webgpu) library_target=nxrt_drift_${backend}_backend ;;
  *) printf 'Unsupported ML Drift backend: %s\n' "$backend" >&2; exit 2 ;;
esac

source_dir=$(cd "$(dirname "$0")" && pwd)
drift_dir=$(cd "$1" && pwd)
output_dir=$(dirname "$3")
if [[ ! -d "$output_dir" || -d "$3" ]]; then
  printf 'Expected an output library file in an existing directory, got %s\n' "$3" >&2
  exit 2
fi
output_library=$(cd "$output_dir" && pwd)/$(basename "$3")
shift 3
if [[ $# -gt 0 ]]; then
  if [[ $1 != -- ]]; then usage; fi
  shift
fi
revision=a575efa02cd528d9e3bbe7f6e1d2d865fcd6cb3a
if [[ $(git -C "$drift_dir" rev-parse HEAD) != "$revision" ]]; then
  printf 'Check out ML Drift %s before building the backend.\n' "$revision" >&2
  exit 2
fi

package_dir=$(mktemp -d "$drift_dir/nxrt_drift_backend.XXXXXX")
backend_files=(BUILD backend_internal.h drift_backend.cc drift_backend.h
             gl_backend.cc metal_backend.mm opencl_backend.cc webgpu_backend.cc)
staged_library=
cleanup() {
  if [[ -n $staged_library ]]; then rm -f "$staged_library"; fi
  for file in "${backend_files[@]}"; do rm -f "$package_dir/$file"; done
  rmdir "$package_dir"
}
trap cleanup EXIT
for file in "${backend_files[@]}"; do cp "$source_dir/$file" "$package_dir/"; done
cd "$drift_dir"
bazel_flags=(-c opt)
platform=$(uname -s)
if [[ $platform == Darwin ]]; then bazel_flags+=(--config=macos); fi
# Keep the bridge and ML Drift dependencies in the same C++ dialect for all
# devices, including Dawn, whose headers require C++20.
case "$platform" in
  MINGW*|MSYS*|CYGWIN*)
    bazel_flags+=(--cxxopt=/std:c++20)
    # Preserve the MSVC option and Bazel package labels in Git Bash.
    export MSYS2_ARG_CONV_EXCL="${MSYS2_ARG_CONV_EXCL:+$MSYS2_ARG_CONV_EXCL;}--cxxopt=/;//"
    ;;
  *) bazel_flags+=(--cxxopt=-std=c++20) ;;
esac
bazel_flags+=("$@")
package="//${package_dir##*/}"
"${BAZEL:-bazel}" build "${bazel_flags[@]}" "$package:$library_target"
library=$("${BAZEL:-bazel}" cquery "${bazel_flags[@]}" --output=files "$package:$library_target")
if [[ ! -f "$library" ]]; then
  printf 'Expected one shared library for %s, got %s\n' "$library_target" "$library" >&2
  exit 1
fi
# Bazel's library can be read-only. Stage the new file in the destination
# directory and replace the old library only after copying succeeds.
staged_library=$(mktemp "$(dirname "$output_library")/.nxrt-drift.XXXXXX")
install -m 0755 "$library" "$staged_library"
mv -f "$staged_library" "$output_library"
staged_library=
printf '%s\n' "$output_library"
