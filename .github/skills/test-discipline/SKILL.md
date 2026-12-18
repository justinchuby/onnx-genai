---
name: "test-discipline"
description: "Pre-commit and pre-merge test, ledger, Miri, feature-matrix, and cross-platform hygiene for onnx-genai. Load before committing, opening/merging a PR, changing public APIs, editing maintained upstream crates, adding/removing env vars, writing parallel/fused kernels, touching unsafe FFI, or writing filesystem tests."
domain: "quality"
confidence: "high"
source: "earned (#3475 Qwen4 CausalConv/Miri/Windows/ledger sweep, #3437, #1909, #1913)"
---

# Test & CI discipline

Backs Rule 8 in [`RULES.md`](../../../RULES.md). Every rule here comes from a real `main` CI failure that passed a narrow local run and broke another lane, platform, or checker.

## 1. Keep repository ledgers and fast gates in sync (same commit)

Local `cargo test -p <crate>` does not run the repository's policy scripts. Whenever you touch any of the surfaces below, update its ledger and run the exact gate in the same commit:

| Surface touched | Required sync | Exact local check |
| --- | --- | --- |
| Any Rust file | Workspace formatting | `cargo fmt --all -- --check` |
| Public API, behavior, or counted fixtures | Update callers, tests, snapshots, expected counts, and docs | Targeted `cargo test` proving >0 tests executed |
| Maintained upstream crates (`crates/onnx-genai-{tokenizers,toktrie-hf-tokenizers,fancy-regex,regex-automata,minijinja,minijinja-contrib,symphonia-*}`) | Refresh `UPSTREAM.json` (`maintained_files` SHA-256) and `CHANGES.md` on any `src/` or `tests/` edit (#3437 → #3475) | `python3 crates/<crate>/verify_distribution.py --source-root .`, `python3 .github/scripts/test_prepare_tokenizer_test_fixtures.py`, `python3 -m unittest discover -s scripts -p test_minijinja_distribution.py` |
| `ONNX_GENAI_*` / `NXRT_*` env vars (added, renamed, removed, or mentioned in docs) | Keep docs, `KNOWN_UNIMPLEMENTED`, and `.github/scripts/env_var_registry.json` in sync. Register new runtime reads with owner, purpose and default; experiment-only reads also need retirement criteria. Do not add legacy entries. | `python3 .github/scripts/verify_documented_env_vars.py` |
| CUDA test targets (`crates/nxrt-ep-cuda/tests/`) | Register `*_gpu` targets in `EXPECTED_CUDA_TARGETS_BY_DIR`; keep CPU-only tests in non-`*_gpu` targets (#1909) | `python3 .github/scripts/verify_cuda_test_honesty.py --source-scan` |
| GitHub PR workflows (`.github/workflows/`) | Register in `WORKFLOW_JOB_INVENTORY` and `PR_TRIGGERED_WORKFLOWS` in `.github/scripts/workspace_test_packages.py` | `python3 .github/scripts/workspace_test_packages.py verify-workflow-integrity` |

**Hidden-failure trap:** In multi-step CI jobs like `Rust quality`, an early failure (such as `cargo fmt --check`) aborts the job before later steps (`test_prepare_tokenizer_test_fixtures.py`, `test_minijinja_distribution.py`, clippy) run. Always run those downstream checks locally when fixing an early failure in the same job.

## 2. Test every kernel dispatch branch — not just the small serial path

A kernel with multiple execution paths (single-step decode vs parallel Rayon prefill vs serial fallback; fused vs unfused activation; direct vs aliased/scratch output) can pass every small unit test while leaving an output buffer completely **uninitialized** on real model shapes.

**Earned incident (#3475 — Qwen4 `CausalConvWithState`):** `use_parallel_rows` (`elements >= 16384`) wrote into scratch `out` instead of `activation_destination` when `apply_silu_fused && direct_out`, leaving `primary_output[0]` uninitialized across Linux, macOS, and Windows. Small unit tests never reached the parallel threshold.

Required guards when adding or modifying a multi-path kernel:
- **Poison output buffers with `f32::NAN`** (never `0.0`) before calling `execute`, so an unwritten destination fails deterministically instead of looking plausible or flaky.
- **Exceed every dispatch threshold** in a unit test (e.g., `[1, 1024, 17]` for `>= 16384` elements), and cover the orthogonal combinations: fused vs unfused epilogue, direct vs aliased output, serial vs parallel execution.
- **Pin a multi-thread Rayon pool for parallel-path unit tests:** construct inputs/outputs inside `rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap().install(|| ...)` so the test still exercises the parallel branch under `RAYON_NUM_THREADS=1`.
- **Verify under `design-discipline`:** resolve shared buffer destinations/aliasing **once** before branching into fast/parallel/ISA paths.

## 3. Preserve opaque FFI pointer provenance for Miri (Stacked Borrows)

`.github/workflows/miri.yml` runs Miri under strict **Stacked Borrows** on `onnx-runtime-{ep-api,ep-cpu,ep-plugin,session,capi,memory,memory-api,dlpack}`.

**Earned incident (#3475 — `ComputeInputSources` in `nxrt-ep-api`):** Storing an opaque zero-sized C FFI handle (`#[repr(C)] struct OrtKernelContext { _private: [u8; 0] }`) as `&'a ort::OrtKernelContext` shrank its Stacked Borrows provenance to **0 bytes**. Native tests passed; Miri flagged UB as soon as `context_has_resources` retagged it back to `&HostKernelContext`.

- **Never materialize `&T` or `&mut T` for an opaque / ZST FFI type** (`OrtKernelContext`, `OrtApi`, `OrtKernelInfo`, etc.) whose backing allocation is accessed through a larger concrete type.
- Store `*const T` / `*mut T` paired with `PhantomData<&'a T>` (and document `unsafe impl Send`/`Sync` invariants when the handle is thread-safe).
- When editing unsafe code in Miri-watched crates, check `.github/workflows/miri.yml` for the exact Miri test commands and verify the `Miri unsafe-crate soundness` lane.

## 4. Check feature-matrix Clippy and Windows file-lock portability

Default local builds (`cargo test -p <crate>`) routinely miss CI lanes with stricter flags or different OS semantics:

- **Feature-matrix Clippy (`-D warnings`):** Run `cargo clippy --no-deps --all-targets` with `-D warnings` across the relevant feature flags of every touched crate (e.g., `native-backend`, `cuda` / `native-cuda`, `drift`, `gpu-tests`). This catches `clippy::large_enum_variant` (e.g., unboxed `InferenceSession` in `nxrt-ep-drift-plugin` on `CUDA compile`), `#[cfg]`-gated unused imports, and missing `#[cfg_attr(not(feature = "gpu-tests"), ignore)]` guards (#1909, #1913, #3475).
- **Windows mandatory file locks (`ERROR_LOCK_VIOLATION`, `Os { code: 33 }`):** On Linux and macOS, walking or reading files in a temp cache directory while a server/router/feed or lock guard still holds an open handle succeeds; on Windows it fails. In filesystem/server tests (`paired_hub_http_tests.rs`, #3475), explicitly drop live server/router/lock handles before inspecting temp directories and skip `.lock` sidecar files when reading artifact bytes.

## 5. Pre-merge CI hygiene

- **Never merge over a completed red check.** Before merging (especially with `--admin`), inspect all already-completed CI checks and fix any failure rather than assuming it is unrelated.
- **Prove test filters ran tests:** per Rule 8 and `measurement-discipline` §9, `cargo test <filter>` exits `0` when 0 tests match; confirm the reported `N passed` count is non-zero.

## Anti-Patterns

- Editing a vendored/maintained crate's `src/` without updating its `UPSTREAM.json` hash and `CHANGES.md`.
- Adding, renaming, or removing an `ONNX_GENAI_*` / `NXRT_*` env var without running `verify_documented_env_vars.py`.
- Writing a kernel unit test with zero-filled outputs and shapes below the parallel/SIMD threshold, then assuming the parallel fused path is covered.
- Converting an opaque C FFI pointer (`*const Ort*`) into `&Ort*` "for ergonomics".
- Reading a temp cache directory in a test while the server/feed holding `.lock` files is still alive.
- Pushing without `cargo fmt --all -- --check` or merging while an already-completed CI check is red.
