# Direct expert-program cache index — 2026-12-08

Base behavior: #3173 (`19dac537650d3c6120cab699cb02baa944c2474a`).

Resident program membership now uses the source's validated dense expert ID.
Promotion updates fixed previous/next links instead of finding and removing a
middle VecDeque entry. Warm lookup/promotion is O(1); selection remains O(E+G)
including existing mask initialization. Cold eviction remains an LRU walk to
find the first unprotected resident. No target API, quota, runtime lock or
external dependency changes.

Semantics retained: pin every selected hit/miss for the snapshot, use the entry
fullness snapshot and original Q16 CPU-share sequence, invalidate on changed or
unproven source ownership, and evict before compiling a replacement. A compile
failure leaves the victim evicted and the new expert absent; execute failure
retains its successfully compiled entry. Ordinary source validation still runs.

## Evidence

- `cargo test -p onnx-runtime-ep-cpu --lib routed_moe::cache::tests:: --offline -- --test-threads=1`:
  2 passed. A 4096-step differential against a VecDeque model checks exact
  forward/reverse LRU order, membership, kernel identity and drop counts,
  including protected-victim search, middle/tail promotion and clear/reuse.
  Empty and single-entry cases cover no-slot allocation and repeated MRU hits.
- `cargo test -p onnx-runtime-session --lib cache_selection:: --offline -- --include-ignored --test-threads=1`:
  38 passed, none ignored, including 6 actual MLX tests. Existing dense,
  affine, packed/mixed and Softmax-first cases retain target call/compile
  counts, CPU misses, source invalidation, fractional carry and execute retries.
  The new compile-failure test proves a pinned hit survives while the old
  unselected victim stays evicted, followed by healthy recompilation/reuse.
- Strict CPU EP/session library/test Clippy passed:
  `cargo clippy -p onnx-runtime-ep-cpu -p onnx-runtime-session --lib --tests --offline -- -D warnings`.
- Rustfmt and `git diff --check` passed.

Execution uses the shared Darwin lock, two Cargo jobs, incremental off,
dev/test debug information off and an isolated target directory. Native tests
set `ONNX_GENAI_ORT_LIB` to an absent dylib, so no ORT fallback is available.
Real hardware: Apple M1 Max, 32 GiB, macOS 27.0.1, explicit `mlx` target/plugin
`/private/tmp/nxrt-qwen4-regional-mlx-target/release/libonnxruntime_mlx_ep.dylib`.
Plugin SHA256:
`db9a42e3483f7bc1440ef556d24e739d151ca7d781e592f671a4232e0f1c321a`.
No CUDA hardware was tested; hosted CI is not awaited.

## Limits

A nonzero-capacity cache retains O(E) cold metadata slots; zero capacity retains
none. This trades metadata for direct hot lookup and is not charged as encoded
payload or advertised as a total RSS/device ceiling. The change removes scans
and kernel-container shifts from hits, but no end-to-end latency gain was
measured. Cache source-owner preparation, target workspace and actual execution
remain unchanged. Global device residency, selective paging and async overlap
are separate work.
