# Cold expert publication — 2026-12-08

Base: #3177 (`6d5ea51ec4c9fa24fdabe2a3a8325890642752a8`).

Previously a newly compiled body entered the cache before actual workspace
preparation and first execution. Failure could therefore leave a never-successful
program retained as a hit. The cache now owns a cold Box locally, invokes the
complete preparation/execute closure, and inserts only after success. This uses
ordinary ownership and no extra readiness field, ticket, lock or pool. Non-cache
execution directly uses the original prototype without a cache RefCell borrow.

Eviction still precedes compilation. Resident entries plus one cold local program
stay within the existing count bound. Protected hits remain pinned; a warm call
still touches recency before execution and retains its entry after an error.
Preparation guards leave the closure before a failed local kernel is destroyed.
The body reference and guard cannot escape the closure's unit result.

## Validation

- `cargo test -p onnx-runtime-session --lib does_not_publish_a_cached_expert --offline -- --test-threads=1`:
  3 passed for cold preparation error, execution error and unwind in selected MoE.
- `cargo test -p onnx-runtime-session --lib cache_selection:: --offline -- --include-ignored --test-threads=1`:
  46 passed, none ignored, including 8 actual MLX tests. The additional dense case
  exercises both bank orientations with bias across all three failure phases.
  Failure cases execute original nonzero arithmetic and compare healthy outputs
  to source oracles. They count actual wrapper construction/drop: after failure
  only the prototype and pinned known-good expert remain, the failed cold program
  must compile again, and healthy retries restore the expected cache. Warm errors
  keep known-good entries without recompilation. Session teardown drops wrappers.
- Strict CPU EP/session library/test Clippy passed:
  `cargo clippy -p onnx-runtime-ep-cpu -p onnx-runtime-session --lib --tests --offline -- -D warnings`.
- Rustfmt and `git diff --check` passed.

Runs use the shared Darwin lock, offline Cargo, two jobs, incremental off,
dev/test debug information off and an isolated target directory. Native tests
set `ONNX_GENAI_ORT_LIB` to an absent dylib. Hardware cases use an explicit `mlx`
provider/device on Apple M1 Max, 32 GiB, macOS 27.0.1, plugin
`/private/tmp/nxrt-qwen4-regional-mlx-target/release/libonnxruntime_mlx_ep.dylib`.
SHA256: `db9a42e3483f7bc1440ef556d24e739d151ca7d781e592f671a4232e0f1c321a`.
No CUDA hardware was tested. Hosted CI is not awaited.

## Capacity boundary and remaining work

The host plugin bridge currently maps Compute failures to KernelFailed text and
Compile failures to EpLoadFailed (`abi/host.rs` status checks). These status
conversions do not provide a reliable typed capacity signal for automatic CPU fallback.
This change preserves failure propagation; it does not parse error strings or
infer safe replay from a wrapper being dropped.

A future capacity fallback needs backend cooperation: an actual call-local typed
capacity report, tied to the current resource scope, plus proven completion,
successful cleanup and no committed result before safe replay. This is a coarse
failure classification, not a quota per expert. It must separately test genuine
arena pressure, ordinary kernel errors, unknown completion and retry.

Wrapper-drop counts prove absence of failed cache retention, not GPU completion,
physical arena release, total RSS or latency. Existing backend owners, deferred
release and quarantine retain real in-flight backing when required. Whole-model
residency, selective paging and asynchronous overlap remain separate work.
