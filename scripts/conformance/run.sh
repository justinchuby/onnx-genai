#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export RUST_MIN_STACK=${RUST_MIN_STACK:-16777216}
export ORT_DYLIB_PATH=/nonexistent/nxrt-no-ort
unset ONNX_GENAI_ORT_LIB
lib="${CARGO_TARGET_DIR:-target}/debug"
prefix=lib
python=python3
case $(uname) in
  Linux) ext=so ;;
  Darwin) ext=dylib ;;
  MINGW*|MSYS*) ext=dll; prefix=; python=python ;;
  *) echo "Unsupported conformance host" >&2; exit 1 ;;
esac

lifecycle() {
    cargo build --locked -p nxrt-genai-capi
    bash scripts/conformance/foreign.sh "$lib"
    "$python" scripts/conformance/lifecycle.py "$lib/${prefix}nxrt_genai_capi.$ext"
    cargo test --locked -p nxrt-genai-capi --lib
    cargo test --locked -p nxrt-serving --test runtime
    cargo test --locked -p nxrt-serving --lib -- worker::tests:: health::tests::
    cargo test --locked -p nxrt-memory-api --test deferred_release
    cargo test --locked -p nxrt-memory-governor --test process_memory_manager
}

ep() {
    cargo test --locked -p nxrt-ep-plugin --test trait_cabi_parity
    if [[ -z ${NXRT_CONFORMANCE_EP_LIB+x} ]]; then
        cargo build --locked -p nxrt-ep-plugin --example conformance_host
        example_dir=$(cd "$lib/examples" && pwd)
        if [[ $ext == dll ]]; then
            example_dir=$(cygpath -m "$example_dir")
        fi
        export NXRT_CONFORMANCE_EP_LIB="$example_dir/${prefix}conformance_host.$ext"
        export NXRT_CONFORMANCE_EP_NAME=cpu
    fi
    : "${NXRT_CONFORMANCE_EP_NAME:?Specify the selected host EP name}"
    test -f "$NXRT_CONFORMANCE_EP_LIB"
    cargo test --locked -p nxrt-session --test ep_conformance -- --include-ignored
}

case ${1:-all} in
    lifecycle) lifecycle ;;
    ep) ep ;;
    all) lifecycle; ep ;;
    cuda)
        [[ $(uname -sm) == "Linux x86_64" ]] || exit 2
        command -v compute-sanitizer
        CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER="compute-sanitizer --tool memcheck --error-exitcode 99" \
        cargo test --locked -p nxrt-session --target x86_64-unknown-linux-gnu --features cuda,gpu-tests --test hetero_cuda_gpu -- --test-threads=1 ;;
    metal) [[ $(uname) == Darwin ]] || exit 2; export MTL_DEBUG_LAYER=1; : "${NXRT_CONFORMANCE_EP_LIB:?Set a Metal host EP library}"; ep ;;
    *) echo "Expected lifecycle, ep, all, cuda or metal" >&2; exit 2 ;;
esac
