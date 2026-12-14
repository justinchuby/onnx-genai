---
name: "onnx-ir-rewriter"
description: "How to write declarative ONNX IR graph pattern matchers and rewrites using Pattern, RecognitionRule, shared MatchSession, boundary policies, private EP domains (pkg.nxrt._private.drift), and targeted tests."
domain: "ir-rewriting"
confidence: "high"
source: "earned (#3456 Drift EP ONNX IR pattern & pkg.nxrt._private.drift refactor)"
---

# ONNX IR pattern matching and graph rewriting

Use this skill when adding or refactoring graph fusion passes or EP lowering recognizers on `onnx_runtime_ir::Graph`. Pair it with [`docs/architecture/IR_PATTERNS.md`](../../../docs/architecture/IR_PATTERNS.md) for dialect syntax.

`onnx_runtime_ir::pattern` is a **compile-once, read-only** matcher; semantic eligibility (opsets, attributes, shapes, dtypes, constant payloads) and graph mutation stay separate in the pass or lowering caller.

## 1. Choose `Pattern` vs `RecognitionRule`

Compile fixed declarative text once inside `std::sync::LazyLock` (use `Pattern::builder()` only for programmatically generated graphs):

| Need | API | When to use (#3456 examples) |
| --- | --- | --- |
| Single-root match, custom visit order, or structural-only scan | `Pattern` (`Pattern::parse_ort` / `Pattern::parse_native`) | Whole-graph lowering recognizers queried via `session.match_at` / `session.visit_at` / `session.find_matches`: `PARTIAL_ROPE` / `FULL_ROPE` (`rotary_layout.rs`), `PACKED_RHS_MATMUL` (`packed_rhs_matmul.rs`), `CONDITIONED_NGRAM_GATE` (`prologue_fusion.rs`), `L2_NORMALIZATION_PATTERN`, `ROUTER_PROJECTION_PATTERN`, `SPARSE_INDEXED_ATTENTION_PATTERN` (`drift/graph.rs`), and terminal-only `INDEX_VISIBILITY` (`visibility.rs`). |
| Deterministic closed-region `OptimizationPass` with explicit anchor | `RecognitionRule` (`RecognitionRule::parse(name, text, anchor)`) | Passes that enumerate `OrtBoundary`-closed candidates sorted deterministically by `(anchor_node, selected_alternative)` via `rule.candidates(&session)` or `rule.rewrite(...)`: `STREAM_WRITEBACK`, `STREAM_PROJECTION_HEAD` / `STREAM_PROJECTION_TAIL` (`stream_writeback.rs`), and `SIGMOID_MUL_RULE` (`operators/elementwise.rs`). |

**Pattern pitfalls caught in #3456:**
- **Connectedness**: An operator-entry pattern must be connected through produced edges. Two disjoint `Slice` chains sharing only an input formal (`source`) fail to compile as one `RecognitionRule`; split into two rules (`STREAM_PROJECTION_HEAD` + `STREAM_PROJECTION_TAIL` in `stream_writeback.rs`) and join by `(source, boundary, divisor)`.
- **Self-operand products**: In `Mul(gate, input)` where `gate = Sigmoid(projected)`, a header input formal `input` will not bind to `gate`. For terminal-only rewrites that allow `Mul(sig, sig)`, add a second `Pattern` (`STREAM_MIX_SELF` in `stream_writeback.rs`).
- **Plain-node guard**: The matcher does not reject `node.overload` or pre-bound runtime artifacts. Always check `no_artifacts_or_overload(graph, matched)` (`drift/rewrite.rs`) plus exact opset, attribute set, dtype, and static-shape invariants.

## 2. Reuse one `MatchSession` per graph revision

`MatchSession::new(graph)` builds root buckets and lexical-capture indexes for the entire graph.
- **Construct it once per immutable graph** — once per `OptimizationPass::run` / `closed_replacements`, and **once per `compile_graph`** (`drift/graph.rs`, `let matcher = MatchSession::new(graph)`) and pass `&MatchSession<'_>` into every lowering recognizer (`rotary_layout`, `packed_rhs_matmul`, `prologue_fusion`, `stream_writeback::projection_tail`, etc.).
- **Never retain a `MatchSession` or `Match` across mutation.** Collect all planned rewrites first, drop the session, and apply in a batch (or let `RecognitionRule::rewrite` rebuild the session between sequential edits).
- **Use `MatchBudgetScope::Root`** (not `Search`) on full-graph scans (`closed_options()` / `structural_options()` in `drift/rewrite.rs`) so large models (~5k+ nodes) do not hit the single-query aggregate budget.

## 3. Handle boundaries, overlaps, and replacement

- **`BoundaryPolicy::OrtBoundary`** (`closed_options()` / `RecognitionRule::candidates`): Use whenever intermediate nodes will be removed or skipped (`StreamWriteback`, `FuseProjectionSlices`, `FuseSigmoidMul`, `rotary_layout`, `packed_rhs_matmul`, `GATED_RMS_PATTERN`, `SPARSE_INDEXED_ATTENTION_PATTERN`). It verifies no non-returned value escapes to a graph output, external consumer, or descendant subgraph lexical capture.
- **`BoundaryPolicy::Structural`** (`structural_options()`): Use only when intermediate values may remain live and you either replace only the terminal node (`visibility::Fuse`, `stream_writeback::FuseMix`, leaving dead intermediates to `DeadNodeElimination`) or explicitly check partial privacy yourself (`FLAT_STREAM_RMS_PATTERN` allows a shared input `Reshape` while requiring a private `RMSNormalization`).
- **Claim tracking & optional extensions**: When applying multiple matches in one batch (`Graph::replace_node_groups`), track `claimed: HashSet<NodeId>` so overlapping matches do not collide. Check `claimed` **before** absorbing an optional producer (e.g. `StreamWriteback`'s optional 4th-input block `Add` in `stream_writeback.rs`) so an already-claimed upstream node degrades cleanly to the core match instead of dropping it.
- **Combined regions**: When joining two separate matches (like `STREAM_PROJECTION_HEAD` + `STREAM_PROJECTION_TAIL`), validate the union with `session.first_escaping_use(&source_nodes, &outputs)`.
- **Batch mutation**: Use `apply_closed_replacements` (`drift/rewrite.rs`), which inserts the custom domain's opset import (`opset_imports.entry(...).or_insert(1)`) only when at least one replacement is emitted and calls `graph.replace_node_groups(groups, &outputs)`.

## 4. Choose the right operator domain

| Domain | Constant / Path | When to use |
| --- | --- | --- |
| `""` (default ONNX) | `Node::is_default_domain()` | Standard ONNX ops. |
| `"pkg.nxrt._private"` | `onnx_runtime_ir::RUNTIME_DOMAIN` (`crates/onnx-runtime-ir/src/node.rs`) | Cross-EP internal ops shared by IR, optimizer, shape inference, or multiple EPs (`PackedMatMul`, `PackedGroupedMatMul`, `SampleLogits`, `RankHistogramLookup`). |
| `"pkg.nxrt._private.drift"` | `drift::DRIFT_DOMAIN` (`crates/onnx-runtime-ep-drift-plugin/src/drift/mod.rs`) | Drift whole-graph private fused ops created and consumed only inside the Drift compiler (`IndexVisibility`, `StreamWriteback`, `StreamMix`, `StreamProjectionSlices`). Emit with `drift_node(...)` and match with `is_drift_op(...)` (`drift/rewrite.rs`). |
| `"nxrt.ml_drift"` | `operators/elementwise.rs`, `region.rs` | Legacy Drift pre-partition custom ops that already carry external shape-inference rules in `crates/onnx-runtime-ep-plugin/src/compute.rs` (e.g. `SigmoidMul`). Keep existing contracts stable unless migrating the plugin shape-inference table together. |

In IR pattern text, qualify custom domains with `::` (e.g. `pkg.nxrt._private::PackedMatMul`, `pkg.nxrt._private.drift::IndexVisibility`).

## 5. Validate with targeted tests

1. **Fast CPU IR rewrite tests** (no GPU required) — verify emitted domain/opset/op_type, `graph.validate()`, commutative operand orders, escaping-intermediate rejection, and multi-candidate disambiguation:
   ```sh
   cargo test --release -p onnx-runtime-ep-drift-plugin --lib \
     drift::rewrite::tests::drift_private_passes_rewrite_into_pkg_nxrt_private_drift_domain -- --exact
   cargo test --release -p onnx-runtime-ep-drift-plugin --lib
   ```
2. **Hardware Metal v5 lowering tests** (both Metal 4 enabled and disabled):
   ```sh
   NXRT_ML_DRIFT_BACKEND_LIBRARY="$PWD/target/release/libnxrt_drift_metal.dylib" \
     cargo test --release -p onnx-runtime-ep-drift-plugin --lib metal_v5 -- --ignored
   NXRT_ML_DRIFT_BACKEND_LIBRARY="$PWD/target/release/libnxrt_drift_metal.dylib" \
   NXRT_DRIFT_METAL_DISABLE_TENSOR=1 \
     cargo test --release -p onnx-runtime-ep-drift-plugin --lib metal_v5 -- --ignored
   ```
3. **End-to-end fusion census & parity** (for whole-graph refactors): run with `NXRT_DRIFT_METAL_TIMING=1` to confirm identical fusion counts (`drift-fused-stream-slices`, `drift-q8-fusions`, `drift-sparse-indexed-attention`, etc.) and check full-vocab logits parity (`max_abs_diff = 0` for pure matcher refactors) plus bracketed A/B timing on a fixed config (using `tq run` on this machine).

## Verified reference paths (#3456)

- Pattern engine & authoring guide: `docs/architecture/IR_PATTERNS.md`, `crates/onnx-runtime-ir/src/pattern/mod.rs`, `crates/onnx-runtime-optimizer/src/recognition.rs`
- Shared Drift rewrite helpers & unit tests: `crates/onnx-runtime-ep-drift-plugin/src/drift/rewrite.rs`, `crates/onnx-runtime-ep-drift-plugin/src/drift/mod.rs`
- Declarative rewrite passes: `crates/onnx-runtime-ep-drift-plugin/src/drift/visibility.rs`, `crates/onnx-runtime-ep-drift-plugin/src/drift/stream_writeback.rs`, `crates/onnx-runtime-ep-drift-plugin/src/operators/elementwise.rs`
- Shared-`MatchSession` whole-graph recognizers: `crates/onnx-runtime-ep-drift-plugin/src/drift/graph.rs`, `crates/onnx-runtime-ep-drift-plugin/src/drift/rotary_layout.rs`, `crates/onnx-runtime-ep-drift-plugin/src/drift/packed_rhs_matmul.rs`, `crates/onnx-runtime-ep-drift-plugin/src/drift/prologue_fusion.rs`
