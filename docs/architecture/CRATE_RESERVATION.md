# Reserving the `onnx-runtime-*` Crates

All twelve crates use version `0.1.0-dev.0`. Their internal dependencies are
exact-pinned to that version, so they must be published in dependency order:

1. `onnx-runtime-ir`
2. `onnx-runtime-cpuinfo`
3. `onnx-runtime-tracer`
4. `onnx-runtime-shape-inference`
5. `onnx-runtime-loader`
6. `onnx-runtime-optimizer`
7. `onnx-runtime-ep-api`
8. `onnx-runtime-ep-cpu`
9. `onnx-runtime-ep-cuda`
10. `onnx-runtime-eager`
11. `onnx-runtime-session`
12. `onnx-runtime-capi`

`onnx-runtime-cpuinfo` and `onnx-runtime-tracer` are **foundational** crates
like `onnx-runtime-ir`: they have **no internal (`onnx-runtime-*`)
dependencies**, so they can be published early, before anything depends on
them.

Authenticate with either `cargo login <token>` or by setting
`CARGO_REGISTRY_TOKEN`. Then run:

```sh
cargo publish -p onnx-runtime-ir
cargo publish -p onnx-runtime-cpuinfo
cargo publish -p onnx-runtime-tracer
cargo publish -p onnx-runtime-shape-inference
cargo publish -p onnx-runtime-loader
cargo publish -p onnx-runtime-optimizer
cargo publish -p onnx-runtime-ep-api
cargo publish -p onnx-runtime-ep-cpu
cargo publish -p onnx-runtime-ep-cuda
cargo publish -p onnx-runtime-eager
cargo publish -p onnx-runtime-session
cargo publish -p onnx-runtime-capi
```

Wait for each version to appear in the crates.io index before publishing the
next crate that depends on it; propagation can take a short time.

> **`onnx-runtime-python`** is intentionally **not** in this list. It is a
> `cdylib` PyO3 extension (`publish = false`) distributed as the `nxrt` **wheel
> on PyPI** via `maturin`, not as a crate on crates.io — see
> `crates/onnx-runtime-python/README.md`.

`onnx-runtime-shape-inference` has a test-only dependency on
`onnx-runtime-loader` that is intentionally path-only, with no version. Cargo
omits that dev-dependency from the published manifest, breaking the otherwise
cyclic publish requirement while preserving local tests. This is why shape
inference can be published before the loader in the order above.

## `onnx-runtime-ep-cuda` — publish & build considerations

`onnx-runtime-ep-cuda` (the CUDA execution provider, `docs/architecture/ORT2.md` §15) only
depends on `onnx-runtime-ir` and `onnx-runtime-ep-api` among the internal
crates, so it publishes any time after `onnx-runtime-ep-api` (it is placed right
after `onnx-runtime-ep-cpu` above, mirroring the CPU EP). Its one notable
external dependency is **`cudarc`** (pinned to the `0.19` line), used with
`default-features = false` and the features
`["std", "driver", "cublaslt", "f16", "dynamic-loading"]` plus exactly one
crate feature selecting the CUDA binding version:

- **`dynamic-loading`** means the crate **builds with no CUDA toolkit present** —
  the CUDA driver and cuBLASLt are `dlopen`'d at *runtime*, not linked at build
  time. `cargo publish`/`cargo build` therefore work on a plain host (e.g.
  docs.rs, CI without a GPU). Consumers only need the CUDA runtime libraries
  (`libcuda`, `libcublasLt`) on the loader path (`LD_LIBRARY_PATH`) to actually
  execute on a GPU; without them the crate still compiles and its GPU tests
  self-skip.
- **CUDA version selector:** `cuda-13000` is the default, matching CUDA 13.0
  target hosts, but consumers can compile against `cuda-12060`, `cuda-12080`, or
  `cuda-12090` by disabling default features and enabling exactly one selector.
  Do **not** switch to `cuda-version-from-build-system`, which would reintroduce
  a build-time CUDA dependency.
- There is **no `build.rs` and no `nvcc` step** in this crate. Custom CUDA
  kernels are compiled at runtime with NVRTC, so the build host does not need
  a CUDA toolkit.

## `onnx-runtime-ep-cpu` — publish considerations

`onnx-runtime-ep-cpu` publishes as a **pure-Rust, offline** crate by default: its
default GEMM backend is the Generic blocked/register-tiled, rayon-parallelized
kernel (`docs/architecture/ORT2.md` §25.2), so `cargo publish`/`cargo build` need no external
library, C++ toolchain, or network beyond crates.io.

The former oneDNN feature, its submodule, and its CMake/bindgen build path were
removed. The built-in `SimdX86` backend is the x86 fast path, while Generic
remains the portable fallback; both keep published builds offline.

For a real release, replace each crate's explicit `0.1.0-dev.0` version with
the chosen stable version, update all twelve workspace dependency pins to the
same exact version, rebuild, and publish again in this order. Published
prerelease versions are immutable and remain on crates.io.

## Maintained GenAI compiler dependency

`onnx-genai-llguidance` is a workspace-owned maintained compiler package derived
from the audited MIT-licensed llguidance archive. It uses the workspace version
and is published before `onnx-genai-engine`; the engine exact-pins that package.
Its canonical Rust import is `onnx_genai_llguidance`, with no legacy import alias
or registry/path fallback. The source remains one tree in `vendor/llguidance`.
See [compiler provenance and registry artifact verification](../GRAMMAR_COMPILER.md).

## Maintained GenAI Matroska reader

`onnx-genai-symphonia-mkv` is the workspace-owned MPL-2.0 format-only reader
maintained from the exact Symphonia 0.6.1 archive. Publish it before
`onnx-genai-preprocess`, which exact-pins the normal package identity; there is no
legacy import alias or registry/path fallback. It retains unchanged published
`symphonia-core` and `symphonia-common` types. The package includes the upstream
archive, copied-file hashes, notices and modified source. Registry-only package
and consumer verification are required before a release; no crate publication is
part of adding this source to the repository.

`onnx-genai-symphonia-ogg` is the separate workspace-owned MPL-2.0 Ogg reader
maintained from Symphonia 0.6.1, with declared Opus initial-granule semantics
and six-bit packet timing. Publish it before `onnx-genai-preprocess`. Like the
Matroska reader it keeps exact published core/common types and distributes
corresponding source, original archive, notices and provenance in crates and
GenAI wheels. There is no registry/path fallback or legacy alias.

## Maintained canonical decoder matcher packages

The contextual decoder foundation uses four workspace-owned packages, pinned to
the workspace version, in this publication order:

1. `onnx-genai-regex-automata` (maintained regex-automata 0.4.16).
2. `onnx-genai-fancy-regex` (maintained fancy-regex 0.17.0).
3. `onnx-genai-tokenizers` (maintained tokenizers 0.23.2).
4. `onnx-genai-toktrie-hf-tokenizers` (maintained adapter 1.9.1).

Publish these before `onnx-genai-llguidance` and `onnx-genai-engine`. Production
Cargo aliases resolve one private tokenizer/matcher type source, including the
llguidance adapter; there is no global registry patch or fallback. Unchanged
registry tokenizers/fancy-regex remain independent development oracles.
Each maintained tree includes its original archive, exact provenance, licenses,
modified-source ledger and artifact verifier. Both GenAI wheels/sdists carry
the corresponding source; original Unicode permission notices remain intact.
No crate/wheel publication is authorized by adding these packages. Scoped
verification and outstanding compiler/runtime boundaries are recorded in
[the foundation evidence](../validation/2026-11-29-contextual-regex-foundation/README.md).

## Canonical Python surface

`onnx-runtime-python` owns the single `nxrt` distribution: inference sessions,
eager operations and generation under `nxrt.genai`. The high-level binding uses
the same Rust engine and retains its dedicated owner-thread boundary. There is
no second Python Engine distribution or legacy import alias.
`onnx-genai-cli` separately owns the `onnx-genai-server` wheel and command-line
entry point; it is not a second binding for the Python generation API.
