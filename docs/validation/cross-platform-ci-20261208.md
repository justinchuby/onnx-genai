# Cross-platform CI follow-up — 2026-12-08

Evidence: main CI run [48135673179](https://github.com/justinchuby/onnx-genai/actions/runs/48135673179)
on `82bce8896a9ca58eb4600498356bdab22674ed2c`. All six failed jobs reduce
to four regression-test assumptions, still present after #3180.

- macOS arm64 coverage and Windows ARM64: the NEON projection test expected a
  1-by-4 projection to use the portable path. Runtime correctly admits NEON when
  either output dimension supports a four-wide tile. Update expected counters;
  preserve the exact two-ULP logit bits and strict winner. Add a 1-by-1 portable
  control and retain the eight-row tile witness.
- Windows engine library: the test truncates an original GGUF while the last
  `PreparedModelSource` still retains its mapped backing. Explicitly drop that
  prepared source before truncation. Keep original-config identity, mutation
  rejection and healthy retry assertions. Production mapping lifetime is intact.
- Windows loader coverage: confined open records a canonical Windows path,
  including its extended prefix. Check the ordered original labels and actual
  admitted source paths, rather than comparing a noncanonical temporary locator.
  The original parser cause assertion remains.
- Linux engine integration and Rust quality: paired embedded-input and raw token
  decode produce identical token order but scores differ by roughly 1–2 f32
  rounding steps. Require exact generated tokens and top-token order, finite
  scores, and absolute error at most `4 * EPSILON * max(1, abs(reference))`.
  All same-path repeatability assertions remain exact; no-media still supplies
  no synthetic image. No production arithmetic or dispatch changes are made.

Local validation uses the existing Darwin validation lock, two Cargo jobs,
no incremental/debug information, offline Cargo and an absent ORT dylib.
Windows and Linux runners are diagnosed from the linked logs; local macOS
execution does not prove those platform runs passed. Hosted CI is not awaited.


## Local results

On Apple M1 Max, native backend with ORT unavailable:

- CPU EP `native_neon_projection_dispatch_preserves_the_two_ulp_argmax_margin`:
  1 passed; includes the updated 1-by-4 NEON and new 1-by-1 portable witnesses.
- Loader `admitted_gguf_group_semantic_errors_preserve_original_ordered_source_labels_paths_and_cause`:
  1 passed.
- Engine `gguf_companion_config_binds_raw_identity_cold_selection_original_context_and_healthy_native_retry`:
  1 passed (`--no-default-features --features native-backend`).
- Engine `--test paired_gguf_image`: 2 passed, including cancellation/retry and
  physical-context admission.

The engine test links emitted the macOS linker warning that its `__eh_frame`
section exceeds the compact unwind table's 16 MiB encoding limit. Tests ran and
passed; no exception-handling performance claim is made.


Strict lint passed for the changed crates and their tests:

```text
cargo clippy --no-deps -p onnx-runtime-ep-cpu -p onnx-runtime-loader -p onnx-genai-engine --no-default-features --features onnx-genai-engine/native-backend --lib --tests --offline -- -D warnings
```

An initial command without `--no-deps` failed on the maintained regex fork's
upstream diagnostics. These fork baselines have their own exact-source CI gate
(`check_maintained_upstream_lints.py`); no dependency source, baseline or lint gate
was changed. The command above strictly checks the three selected crates.
Rustfmt and `git diff --check` passed.
