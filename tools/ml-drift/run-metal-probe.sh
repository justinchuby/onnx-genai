#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 1 ]]; then
  printf 'Usage: %s /path/to/ml-drift-checkout\n' "$0" >&2
  exit 2
fi

source_dir=$(cd "$(dirname "$0")" && pwd)
drift_dir=$(cd "$1" && pwd)
revision=a575efa02cd528d9e3bbe7f6e1d2d865fcd6cb3a
if [[ $(git -C "$drift_dir" rev-parse HEAD) != "$revision" ]]; then
  printf 'Check out ML Drift %s before running the probe.\n' "$revision" >&2
  exit 2
fi

probe_dir=$(mktemp -d "$drift_dir/nxrt_metal_probe.XXXXXX")
probe_files=(BUILD drift_backend.h metal_backend.mm metal_probe.mm)
cleanup() {
  for file in "${probe_files[@]}"; do rm -f "$probe_dir/$file"; done
  rmdir "$probe_dir"
}
trap cleanup EXIT
for file in "${probe_files[@]}"; do cp "$source_dir/$file" "$probe_dir/"; done
cd "$drift_dir"
"${BAZEL:-bazel}" run -c opt --config=macos "//${probe_dir##*/}:metal_probe"
