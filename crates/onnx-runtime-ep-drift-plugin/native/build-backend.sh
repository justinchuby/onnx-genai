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
backend_files=(BUILD backend_internal.h drift_backend.cc
             drift_ffi.cc drift_ffi_internal.h drift_ffi_builder.cc drift_ffi_resources.cc
             gl_backend.cc metal_backend.mm opencl_backend.cc webgpu_backend.cc)
staged_library=
header_dir=
metal_overlay=
cleanup() {
  if [[ -n $staged_library ]]; then rm -f "$staged_library"; fi
  rm -f "$package_dir/mldrift.h"
  for file in "${backend_files[@]}"; do rm -f "$package_dir/$file"; done
  if [[ -n $header_dir ]]; then rm -rf "$header_dir"; fi
  if [[ -n $metal_overlay ]]; then rm -rf "$metal_overlay"; fi
  rmdir "$package_dir"
}
trap cleanup EXIT
for file in "${backend_files[@]}"; do cp "$source_dir/$file" "$package_dir/"; done
cp "$source_dir/../../onnx-runtime-mldrift-sys/include/mldrift.h" "$package_dir/"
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
if [[ $backend == metal ]]; then
  # Keep the pinned ML Drift checkout intact. Bazel resolves this one package
  # from the overlay and all remaining packages from the original workspace.
  metal_overlay=$(mktemp -d)
  mkdir -p "$metal_overlay/ml_drift"
  cp -R "$drift_dir/ml_drift/metal" "$metal_overlay/ml_drift/metal"
  (cd "$metal_overlay" && patch -s -p1 < "$source_dir/metal-pipeline-cache.patch")
  bazel_flags+=("--package_path=$metal_overlay:%workspace%")
fi
if [[ $backend == opengl_es ]]; then
  # Resolve the pinned Khronos headers without relying on GitHub's archive
  # redirect. Keep overrides outside the upstream checkout.
  header_dir=$(mktemp -d)
  stage_headers() {
    local repository=$1 registry=$2 revision=$3 checksum=$4
    local source="$header_dir/$repository.tar.gz" output="$header_dir/$repository"
    curl --fail --location --silent --show-error --retry 3 \
      "https://codeload.github.com/KhronosGroup/$registry/tar.gz/$revision" -o "$source"
    local digest
    if command -v sha256sum >/dev/null; then
      digest=$(sha256sum "$source")
    else
      digest=$(shasum -a 256 "$source")
    fi
    if [[ ${digest%% *} != "$checksum" ]]; then
      printf 'Unexpected SHA-256 for %s at %s; check the archive source before building.\n' \
        "$registry" "$revision" >&2
      return 1
    fi
    mkdir "$output"
    tar -xzf "$source" --strip-components=2 -C "$output" "$registry-$revision/api"
    cp "$drift_dir/third_party/$repository/$repository.BUILD" "$output/BUILD.bazel"
    touch "$output/REPO.bazel"
    bazel_flags+=("--override_repository=$repository=$output")
  }
  stage_headers egl_headers EGL-Registry db3425b8246136faccb5e2782b5694960bd6edf1 \
    3d6b42b23da8030f5b29ade07d7384c5f885e713f17f04650f6cd4b8329b88e8
  stage_headers opengl_headers OpenGL-Registry 1cdd228e34966dd6b95bd203e9f84faba0f371a1 \
    d8ac2e70b4a8173d4e30ceb726eb8b3137883d459e4666983eb1d2444483c62c
fi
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
