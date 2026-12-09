# Capture routed packed projections with reflected TopK indices

## Implemented contract

`onnx_runtime_ir::index_provenance::TopKIndexProof` recognizes a local TopK
index output followed by integer views and immutable scalar reflections
`C - index`. Each reflection requires C = the **live** bank extent - 1.
Non-selection score dimensions bound each expert's occurrences, including after
flattening. The consumer retains the actual score binding and validates live
geometry. Views, TopK and reflections must execute in the same owning EP compile scope;
initializer constness follows the existing ONNX IR mutability classification;
overridable constants, unknown transformations and changed programs cannot reuse
the proof. Private internal captures remain subordinate to that plan and its
original bindings; they are not arbitrary-index entry points. This is metadata
analysis and does not read live routing values.

The isolated MLX consumer replaces its private matcher and extent arithmetic
with this shared rule. One cold metadata adapter is built per compile scope;
it copies only owned integer scalar literals, not weight-bank payloads. The
existing four-row device-kernel threshold, live GroupedMatMul geometry, source
backing, output-commit guards and host-validation fallback remain. No new
resource accounting, placement policy, ONNX operator or compatibility shim is
introduced.

## Actual GPU qualification

M1 Max / macOS 27.0.1, Rust 1.100.1. A retained dirty MLX snapshot was copied to
an isolated source tree. Both baseline and candidate were freshly rebuilt with
the same final shared IR, compiler, dependencies, SDK, Session executable and
coarse resource configuration. Cargo artifact events confirm `fresh=false` for
both dylibs. This rebuilt baseline is distinct from earlier plugin binaries.

Four independent processes exercise baseline/candidate × fixed/mutable Q4_0
banks. Each selects exactly one existing real-GPU test and performs three runs
with changing activations and router membership. Mutable banks also change
encoded payloads. The original reverse-router Slice and expert-ID subtraction
remain. Complete nonzero outputs match the unfused CPU graph at the established
MoE tolerance; CPU fallback is disabled. All 30 nodes form one EP partition.

| Per process | Baseline | Candidate |
| --- | ---: | ---: |
| Internal compiled regions | 6 | 4 |
| Cold region MISS events | 6 | 4 |
| Warm region HIT events | 12 | 8 |
| Regions containing a captured packed projection | 0 | 2 |
| Cold packed-region MISS events | 0 | 2 |
| Warm packed-region HIT events | 0 | 4 |

Each captured packed region reports one packed node: both projections enter
capture and are reused. Outer execution remains three eager Computes in both
arms. These are structural counts, not synchronization counts or performance
ratios. This fixture does not qualify whole-layer capture, physical bank
residency, bounded device memory/RSS, overlap, safe OOM replay, a full model,
other hardware or CUDA. No latency or speedup is claimed.

Eight shared-IR tests pass, including legacy TopK, region boundaries, overridden
constants, repeated reflections, invalid transformations, shape changes and
overflow. Strict shared-IR lib/test Clippy passes. Six MLX routing regressions
pass, including the new constant/boundary checks and three actual GPU routing
cases preserving flattened-down and large-row fallback behavior. Existing C++
dependency warnings are retained in build logs; no lint allowances were added.

## Integration status and reproduction

**Upstream integration completed in [MLX EP #188](https://github.com/onnxruntime/onnxruntime-ep-mlx/pull/188)**
(merge `7494ea70089216ac56c60346ba4526b3752f1fc9`). The initial lookup used an
account without repository access; switching to the authorized account restored
Git and REST access. That earlier lookup was not evidence of a repository outage.

The integrated plugin passes 316 lib tests and strict Clippy on M1 Max, plus the
fixed/mutable whole-Session GPU tests. Each process captures both packed
projections and reuses them. Integrated logs and fingerprints are retained in
that PR's `docs/validation/shared-topk-capture-20261208` artifact. Its dylib SHA256
is `78dfc61c257627f316d155546581b5b80d89d4da58536a4c3a765eca2760d19b`.

The archive below remains the historical isolated baseline/candidate study;
its source snapshots, logs and fingerprints are not relabeled as the integrated
plugin. No released binary is implied. The plugin's development Git dependency
must move to a registry version containing this API before Rust crate publication.

`mlx-source-snapshot.tar.gz` preserves the complete Rust/plugin source snapshot
and MIT license, including its pre-existing uncommitted files. Its Git base is
recorded solely as provenance: that base alone does not reproduce the snapshot.
Apply `mlx-api-port.patch.gz` to adapt its optional-output/subgraph-key call sites
and lockfile to current IR. Build the baseline, then apply
`mlx-consumer.patch.gz` and rebuild the candidate. The consumer patch includes
its regression changes; no public executable certificate attribute is added.

Extract into a fresh directory outside the nxrt workspace. Supply the resource
SDK in `nxrt-sdk.tar.gz`, matching patched MLX/MLX-C prefixes and ORT headers
whose fingerprints are recorded in `manifest.json`. Set `MLX_PREFIX`,
`MLXC_PREFIX`, `ORT_INCLUDE_DIR` and `NXRT_RESOURCE_INCLUDE_DIR`.
The last variable is consumed by the external MLX plugin's build script; this
nxrt workspace does not consume it. Build that external plugin with:

```sh
cargo +1.100.1 build --release --offline --manifest-path /path/to/source/rust/Cargo.toml \
  --config 'patch.crates-io.onnx-runtime-ir.path="/path/to/nxrt/crates/onnx-runtime-ir"'
```

`qualify.py` is the exact local orchestration, with its recorded local paths.
It holds the inherited shared Darwin lock, freezes each rebuilt dylib and runs
the existing whole-layer fixed/mutable tests in separate processes. Raw build
artifact events, logs, traces and fingerprints are archived here. Runtime MLX
binaries/toolkits are not bundled. With Python 3.12+ and git, `python3 verify.py` verifies raw hashes,
snapshot/patch reconstruction, nonempty test selection, fresh rebuilds, full claims
and packed-region reuse.
