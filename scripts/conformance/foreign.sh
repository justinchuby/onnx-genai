#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
lib=$(cd "${1:-target/debug}" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
flags=(-Wall -Wextra -Werror -g -fno-omit-frame-pointer -Icrates/nxrt-genai-capi/include)
driver="$work/driver"
case $(uname) in
    MINGW*|MSYS*)
        CC=${CC:-clang}
        CXX=${CXX:-clang++}
        driver="$work/driver.exe"
        export PATH="$lib:$PATH"
        # Give the native caller room for debug-mode Rust frames. Link the
        # DLL import library explicitly, never the similarly named static lib.
        link=(-x none "$lib/nxrt_genai_capi.dll.lib" -Wl,-stack:16777216)
        ;;
    *)
        flags+=(-pthread)
        link=(-L"$lib" -lnxrt_genai_capi -Wl,-rpath,"$lib")
        ;;
esac
if [[ -n ${SANITIZER:-} ]]; then
    flags+=("-fsanitize=$SANITIZER" -fno-sanitize-recover=all)
fi
for lang in c c++; do
    compiler=${CC:-cc}
    standard=c11
    if [[ $lang == c++ ]]; then
        compiler=${CXX:-c++}
        standard=c++20
    fi
    echo "Lifecycle conformance ($lang)"
    "$compiler" -x "$lang" -std="$standard" "${flags[@]}" scripts/conformance/lifecycle.c \
        "${link[@]}" -o "$driver"
    "$driver" tests/fixtures/tiny-llm
done
