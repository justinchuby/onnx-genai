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
trap 'rm -f "$probe_dir/BUILD" "$probe_dir/metal_probe.mm"; rmdir "$probe_dir"' EXIT
cp "$source_dir/BUILD" "$source_dir/metal_probe.mm" "$probe_dir/"
cd "$drift_dir"
"${BAZEL:-bazel}" run -c opt --config=macos "//${probe_dir##*/}:metal_probe"
