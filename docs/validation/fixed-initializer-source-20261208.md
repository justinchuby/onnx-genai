# Fixed mapped plugin initializer source — 2026-12-08

Base: #3175 (`b2ce0c8b407989626c58c5e8969a8cac8f925541`).

The complete tensor-body bridge retains mapped numeric constants as internal
plugin Compile/Compute slots while its public caller boundary remains unchanged.
Fixed OrtValues borrow the same immutable byte owner; view metadata is resolved
on demand from cold bindings. Ordinary caller descriptors and the original
caller-only OrtValue Vec are retained. No woven descriptor array, per-fixed-input
Host value, new container, quota request, dependency or C ABI is introduced.
Inline/shape/string constants keep their existing Compile-only path and sharing.
Runtime-rebound and overridable weights remain caller inputs.

ExternalMmapRegion has one canonical IR definition. TensorByteStorage may expose
an exact-array provenance hint; ordinary bytes default to none. Mapped expert
slices derive their absolute range from the actual retained SourceLease, applying
slice offsets once. A hint is not funding or ownership proof: existing same-domain
source lookup still validates actual bytes, pointer, bounds and original admission.
Read-only access, complete whole-body claim and state/info owner release remain
required. Legal padded and empty tensors retain their existing extent rules.

## Checks

Commands ran offline with the shared Darwin lock, two Cargo jobs, incremental
off, dev/test debug information off and an isolated target directory. Native
execution tests set `ONNX_GENAI_ORT_LIB` to an absent dylib.

- IR `cargo test -p onnx-runtime-ir --lib tensor_byte_provenance --offline -- --test-threads=1`:
  1 passed (default none, clone provenance and actual storage-owner lifetime).
- EP API `cargo test -p onnx-runtime-ep-api --lib --offline -- --test-threads=1`:
  237 passed, 3 environment-dependent tests ignored. Includes immutable access,
  mutable override, source funding/domain checks, failure cleanup and fixed/caller
  Compile ordering. The mapped fixed-slot test also passed with both ordinary
  and kernel-sized-output constructors after the final test strengthening.
- CPU `cargo test -p onnx-runtime-ep-cpu --lib routed_moe::cache::tests:: --offline -- --test-threads=1`:
  3 passed. Real admitted mmap test composes source base offset 7, view offset 3
  and expert offset 8 into absolute offset 18 without a new mapping grant, then
  proves the original owner survives catalogue/store release.
- Session `cache_selection:: --include-ignored --test-threads=1`:
  38 passed, none ignored, including 6 actual MLX cases for dense, affine,
  packed/mixed and Softmax-first placement, warm/CPU misses and failed retries.
- Actual MLX `mlx_fixed_mapped_initializer_import_retains_original_owner_across_retraces --ignored`:
  1 passed. Only x is caller-supplied; fixed w is a real 128-byte FLOAT slice at
  absolute offset 32 in a 64-KiB admitted source. Drop graph after Compile and
  store/catalogue after first Compute. Later shapes still execute correctly,
  earlier Step arenas retire, and the original mapping releases with the kernel.
- Actual MLX `mlx_shared_initializer_reuses_scope_without_crossing_funding_domains --ignored`:
  1 passed. Existing inline constants still share one Weights scope without
  crossing funding domains. Together these runs cover 8 actual MLX tests.
- Strict IR/EP API/CPU/session library/test Clippy passed:
  `cargo clippy -p onnx-runtime-ir -p onnx-runtime-ep-api -p onnx-runtime-ep-cpu -p onnx-runtime-session --lib --tests --offline -- -D warnings`.
  Final test-only strengthening also passed EP API library/test Clippy.
- Rustfmt and `git diff --check` passed.

## Actual source-import trace

The fixed source test sets `NXRT_MLX_PLUGIN_PATH` and a fresh
`ONNXRUNTIME_EP_MLX_TRACE` path. It verifies exactly one `mlx.immutable_import`
with this run's original mapping identity, `view_offset=32`, `bytes=128` and
shape `[32]`. Actual general execution states were MISS, RETRACE, RETRACE, HIT.
The exact source identity is process-local and is compared to the mapping
created by the test, not hardcoded.

Trace SHA256: `c9d8bc529e42644be1e46095f427efa9042139c6609a46e215f167c2e0683ca9`.

Hardware: Apple M1 Max, 32 GiB, macOS 27.0.1. Plugin:
`/private/tmp/nxrt-qwen4-regional-mlx-target/release/libonnxruntime_mlx_ep.dylib`.
SHA256: `db9a42e3483f7bc1440ef556d24e739d151ca7d781e592f671a4232e0f1c321a`.
The existing binary was used; no MLX plugin source or external dirty checkout
was modified. No CUDA hardware was tested. Hosted CI is not awaited.

This proves original source import and lifetime for the exercised route, not a
universal no-copy or GPU-residency guarantee. Backend window restrictions may
still select their existing scoped copy, and transformed/repacked device storage
has its own real arena cost. No latency or total RSS claim is made. Global
device residency, selective paging and asynchronous overlap remain separate work.
