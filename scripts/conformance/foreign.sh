#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
lib=$(cd "${1:-target/debug}" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
flags=(-Wall -Wextra -Werror -g -fno-omit-frame-pointer -pthread -Icrates/nxrt-genai-capi/include)
if [[ -n ${SANITIZER:-} ]]; then
    flags+=("-fsanitize=$SANITIZER" -fno-sanitize-recover=all)
fi
for lang in c c++; do
    compiler=${CC:-cc}
    standard=c11
    if [[ $lang == c++ ]]; then
        compiler=${CXX:-c++}
        standard=c++17
    fi
    echo "Lifecycle conformance ($lang)"
    "$compiler" -x "$lang" -std="$standard" "${flags[@]}" scripts/conformance/lifecycle.c \
        -L"$lib" -lnxrt_genai_capi -Wl,-rpath,"$lib" -o "$work/driver"
    "$work/driver" tests/fixtures/tiny-llm
done
