#!/usr/bin/env bash
set -euo pipefail

crate_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
bindgen_bin=${BINDGEN:-bindgen}

if [[ $("$bindgen_bin" --version) != "bindgen 0.72.1" ]]; then
    printf '%s\n' "Regenerating QAIRT/QNN bindings requires bindgen-cli 0.72.1." >&2
    exit 1
fi

qnn_include_dir=${1:-${QAIRT_INCLUDE_DIR:-${QNN_SDK_ROOT:+${QNN_SDK_ROOT}/include/QNN}}}
if [[ -z "${qnn_include_dir}" || ! -f "${qnn_include_dir}/QnnInterface.h" ]]; then
    printf '%s\n' \
        "Usage: $0 <path-to-QAIRT-include/QNN>" \
        "  or set QAIRT_INCLUDE_DIR=<path-to-QAIRT-include/QNN>" \
        "  or set QNN_SDK_ROOT=<path-to-QAIRT-SDK>" >&2
    exit 1
fi

"$bindgen_bin" "$crate_dir/wrapper.h" \
    --allowlist-type 'Qnn.*' \
    --allowlist-var 'QNN_.*' \
    --allowlist-function 'Qnn(Interface|SystemInterface)_getProviders' \
    --blocklist-type '(__builtin_)?va_list' \
    --raw-line 'use crate::va_list;' \
    --no-prepend-enum-name \
    --no-doc-comments \
    --no-layout-tests \
    --output "$crate_dir/src/bindings.rs" \
    -- -std=c11 -I"$qnn_include_dir"
