# Single-row NBits worker workspace on Apple M1 Max

Measured 2026-11-29 on Apple M1 Max (10 cores), macOS 27.0.1. Both studies
compare against `6a9df3ecf2f2b92d43f59be54e5e5b7cc8c3f757` (#2898). This is a
one-thread CPU kernel probe including live workspace refinement and compute
with preallocated benchmark storage. Executor governor loan/return time is
excluded. Derived-weight admission and cache behavior are included.

## Evidence and interpretation

The [initial candidate](initial/results.md) added single-row operation storage
and eagerly constructed a decoder-workspace wrapper. Small dense retained hits
showed about 75–121 ns more CPU time; the M=8, K=256,N=64 dense retained case
showed about 172 ns more. Both positive and negative raw results are retained.

The [borrowed-plan candidate](borrowed-plan/results.md) removes that wrapper,
borrows decoder geometry and invokes decoding only on the actual fallback.
It is the adopted implementation because the borrowing interface is simpler;
the second study **does not establish that this cleanup removes the fixed cost**.
M=1 dense retained K=256,N=1 is about 80 ns (7.2%) slower, and K=256,N=64 about
147 ns (6.6%) slower, with nonoverlapping process-median ranges. The smallest
dense retained case is about 78 ns slower but its ranges overlap. Small strided
declined cases improve by about 88–107 ns; larger changes generally overlap their
own ranges. M=8 K=256,N=64 retained medians are 41–74 ns higher with overlapping
ranges. Relu and scalar controls have outliers, especially M=1 Relu; their complete
ranges remain part of the result. Do not infer a general speedup or zero overhead.
The studies are separate parent/head comparisons, not a direct initial/final
candidate experiment.

The migration removes fallback output/decoder payload allocations and accounts
for their complete live footprint. One-thread M=1 capacity increases by exactly
`4*(N+K)` bytes, including retained hits; M=8 capacity stays identical to the
parent. Retained hits never initialize the fallback bank. Governed correctness
tests separately cover one-owner reuse, unchanged complete scratch canaries,
zero warm issuer callbacks, and real workspace/derived-weight budget competition.
The measurements here do not time executor loans, multiworker/NUMA execution,
MLAS, a complete model, or GPU execution.

## Protocol and reconstruction

Each candidate has 1,600 raw CPU/wall samples: M in {1,8}, process order
parent/head/head/parent/head/parent/parent/head, five samples per case in each
process. Tables report medians of four process medians per arm and the full
process-median ranges. No processes or samples are discarded. All heavyweight
work, including both release builds and the full timed sequence, holds the
cooperating host's stable flock; the lock file is never recreated. Numerical
output digests and retained-weight bytes match across every run.

Each directory contains its runner, source fingerprints, forced-rebuild evidence,
distinct binary hashes, raw TSVs, stderr, build JSONL, and a reconstruction patch.
Both use the unchanged `nbits_prefill_workspace_ab` Cargo harness from the parent.
The runner touches watched sources without changing bytes and requires a fresh
CPU library in both builds. Actual workspace deltas independently distinguish
parent and candidate. The initial reconstruction patch was checked against the
pinned parent. The final patch reconstructs the runtime candidate before this
report was added; later report/validation-only commits do not change that code.

For reproduction, create two owned worktrees at the pinned parent; apply the
selected reconstruction patch in one. Adjust the runner's worktree, output,
shared target, SDK, and prerequisite-validation receipt paths for the host.
Run it through the stable-lock wrapper with its descriptor forwarded to children.
A prerequisite assertion intentionally refuses timing after incomplete or failed
regression validation. The EP benches README supplies the exact governed Cargo
invocation for a one-arm Linux run. `summarize.py <artifact-directory>` regenerates
the complete result table after the receipt reports all sixteen runs completed.


## Final validation

[Validation receipts and exact runner](validation/final.json) cover rebased
runtime revision `1383819fc59b22a2a914666da32ca3af1c239830`; subsequent evidence-only
commits preserve every measured runtime fingerprint. CPU library: 2,419 passed,
26 ignored. Session library: 458. Session integrations: control flow 29, projection
fusion 6, quantized/grouped 6, QMoE routing 1. Real ORT: 87 passed, 1 ignored.
The optional MLAS Session reference-ownership case executed and passed without
tier opt-out. Strict CPU and MLAS Session all-target Clippy, environment-document
honesty, and format checks passed. Focused and optional pool/dispatch receipts
are included alongside the final run. Local Miri was unavailable; CI now selects
the concurrent scratch-retag test explicitly. No CUDA execution was performed.
