# Expert cache retention across row shapes — 2026-12-08

Base: #3176 (`71b8791497389e28b080d28def9f3a34207f33c4`).

Previously each concrete token shape made Session create a new expert dispatcher
and independent ExpertCache, even though the exported expert body uses a symbolic
row axis. Up to four variants could retain duplicate programs. An explicit Kernel
shape-rebind check now lets supported graph kernels move to a new full shape key
without recompiling or sharing mutable state. Rejections explain the unsupported
boundary. Stock kernels default to exact-shape specialization.

Only CPU expert dispatchers opt in: grouped projections vary activation rows and
route row/selection axes; selected MoE varies rank-preserving leading token axes
(including X[1,T,H]). Hidden widths, bank/bias extents, ranks and slot layout remain
fixed. Runtime source geometry, dtype, route and workspace validation still runs.

Session requires matching node/facts, graph/input identity, runtime dtypes,
constant mask and byte descriptions, resolver presence, provider/opset, executor
artifact configuration, scope and exact ExecutionResources Arc. Metadata identity
is scoped to the existing Session graph/WeightStore lifetime and grants no source
ownership or funding. Cold metadata is boxed and retained only for opt-in kernels.

Before moving an entry, reset all owned capture tokens. On reset failure preserve
the old cache, workspace memo and readiness; earlier successful native resets are
not rolled back. On success drop old memo subscriptions, move the same Box and
node state, advance readiness, and plan workspace against actual new metadata.
Exact-shape prebinding stays unchanged. There is no wildcard key, shared cache
pool, hot mutex, new dependency or per-expert credit.

## Validation

Commands use the shared Darwin lock, offline Cargo, two jobs, incremental off,
dev/test debug information off and an isolated target. Native execution sets
`ONNX_GENAI_ORT_LIB` to an absent dylib.

- CPU `cargo test -p onnx-runtime-ep-cpu --lib expert_shapes::tests:: --offline -- --test-threads=1`:
  2 tests cover permitted token/selection changes and reject rank, hidden,
  bank/bias, positional and optional-slot changes. Selected rank3 cases include
  [1,2,H]→[1,5,H] and [2,3,H]↔[3,2,H].
- Session `cargo test -p onnx-runtime-session --lib workspace_metadata_tests:: --offline -- --test-threads=1`:
  21 passed, none ignored, covering metadata/subscription lifetimes and 3 new rekey tests. New tests
  prove identical kernel pointer and one compile/preparation across 1→7→1,
  old full-key removal, collection revocation, cold-context/facts/type/constant
  rejection and reset-failure recovery. The resource negative includes a new
  Arc with equivalent envelope contents: conservative identity is intentional.
- Session `cargo test -p onnx-runtime-session --lib cache_selection:: --offline -- --include-ignored --test-threads=1`:
  42 passed, none ignored, including 8 real MLX tests. New dense/selected cases
  execute T=1,2,5,3,7,0,9,1,4,1 with changing selection axes, failure retry and
  large-batch bypass, matching source oracles. Compile count stays 3: one
  prototype and two retained expert programs. Packed dynamic tests also require
  retained programs across changing rows/selections. This exceeds the previous
  four-shape variant bound without duplicating the same source cache.
- Strict EP API/CPU/session library/test Clippy passed:
  `cargo clippy -p onnx-runtime-ep-api -p onnx-runtime-ep-cpu -p onnx-runtime-session --lib --tests --offline -- -D warnings`.
- Rustfmt and `git diff --check` passed.

Hardware: Apple M1 Max, 32 GiB, macOS 27.0.1. Explicit provider/device `mlx`, plugin
`/private/tmp/nxrt-qwen4-regional-mlx-target/release/libonnxruntime_mlx_ep.dylib`,
SHA256 `db9a42e3483f7bc1440ef556d24e739d151ca7d781e592f671a4232e0f1c321a`.
No CUDA hardware was tested; capture-reset failure is checked with the recording
provider, not claimed as real CUDA execution. Hosted CI is not awaited.

This removes shape-only duplicated retention within an approved node/context.
Different operations, bank geometries, facts or compilation contexts can retain
separate caches. Encoded-operand limits remain distinct from actual backend
Weights-arena allocation limits; no whole-model residency or total RSS ceiling
is implied. Shape switches perform cold checks/reset/replanning; no end-to-end
latency gain, selective paging or asynchronous overlap is claimed.
