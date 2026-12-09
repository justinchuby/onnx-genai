#!/usr/bin/env bash
set -euo pipefail

crate_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
bindgen_bin=${BINDGEN:-bindgen}

if [[ $("$bindgen_bin" --version) != "bindgen 0.72.1" ]]; then
    printf '%s\n' "Regenerating ML Drift bindings requires bindgen-cli 0.72.1." >&2
    exit 1
fi

"$bindgen_bin" "$crate_dir/include/mldrift.h" \
    --allowlist-type 'NxrtDrift.*' \
    --allowlist-var 'NXRT_DRIFT_FFI_.*' \
    --allowlist-function 'nxrt_drift_api_v1' \
    --no-layout-tests --output "$crate_dir/src/v1.rs"

"$bindgen_bin" "$crate_dir/../onnx-runtime-ep-drift-plugin/native/drift_backend.h" \
    --allowlist-type 'NxrtDriftBuilderApiV8|NxrtDriftAddSubgroupShader|NxrtDriftAddMultiOutputShader' \
    --allowlist-function 'nxrt_drift_builder_api_v8|nxrt_drift_builder_cast_float16_words_v1' \
    --no-layout-tests --output "$crate_dir/src/builder_v8.rs"
