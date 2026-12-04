# Funded expert window: minimal release acceptance proposal

Status: design only. No source changes, builds, queued jobs or measurements performed for this proposal. Implement only after the CPU units and real Session/MLX N64→512→64 owner witness pass. Read sources at the current candidate f05e25788c15698fedc7d5034d43714ee0020bb2; its pre-optimization parent is 1a7d8e3933972701728be836ae7454a0ff0b03fa. Freeze actual final revisions again before building.

This tests synchronous whole-Session latency and host process CPU for one concrete workload. Full debug traces are correctness/path evidence, never evidence of speedup. It does not measure GPU kernel time, generic placement coefficients, hard RSS, automatic tiering, or asynchronous overlap.

## 1. One common benchmark, two production implementations

Reuse `crates/onnx-runtime-session/benches/expert_cost_calibration.rs`; do not add a production switch to disable/enable the optimization. Build one baseline at the pinned parent, and one candidate at the accepted optimization commit. Apply exactly the same declared benchmark-only changes to both. Pin the benchmark source SHA, Cargo target stanza/features and protocol/runner/analyzer SHA. Baseline production code must equal its base outside the explicit common harness allowlist. Candidate production difference must be exactly the funded-window implementation and accepted tests.

Do not take the entire candidate worktree and call one binary baseline. Do not compare an old static benchmark against a new dynamic benchmark. Do not drop the candidate implementation merely by changing placement: that would be a different operation, not an implementation A/B.

Existing defaults H48/N8 do not reach this optimization: `preferred_rows=min(N, 256KiB / ((k+2)*H*4))` already covers N. The first functional-neighbor cell uses CLI H1024/I16, N64, k2, three fixture experts, eligible expert1. Its ordinary body bound is16. H1024/I1024 is an optional second, pilot-neighbor cell, not a model profile or a prerequisite for a narrow first result; increase explicit fixture/arena budgets to cover the existing coarse estimate rather than bypassing it. All row/shape arithmetic includes max(N, primeRows), with checked products. Never call one toy geometry general MoE performance.

## 2. Dynamic graph: choose the narrow, accurately named scenario

For this first window scenario, cold-build the existing standard fixture, invoke the real production QuantizedGroupedFusion and RoutedMoeFusion once, and export exactly the resulting Routed node and its true boundaries into a new Graph. This is the same structural approach as the Session functional witness, not a fake kernel/factory.

Use `graph.intern_symbol("N")`, not an unregistered `SymbolId(0)` (the encoder emits an unnamed symbol as an unknown dimension). Set X `[1,N,H]`, router `[N,3]`, Y `[1,N,H]`; copy all bank boundary dtype/shape/attrs unchanged. Serialize it and use the existing external-initializer path for exactly six original packed/scales/zero-point banks, with identical contents, offsets, lengths, dtype/shape and mapping admission in both binaries. Load through real InferenceSession and the real CPU→MLX expert provider.

Receipt `model_form` must say `serialized_dynamic_routed_node_from_production_fusion`. Replace the existing claim assertion with “the loaded graph contains the expected routed node/body and selected provider”; do NOT retain “Session claim fused the standard graph.” The benchmark performed that fusion during cold fixture construction. Keep the independent unfused standard graph for numerical reference; construct references separately for N64 and the chosen prime N using the same bank bytes. No hand-selected bank tensor/provenance substitution.

A fully standard dynamic source graph is a separate alternative, not a one-line equivalent: intermediate annotations contain N and 2*N. Replacing only input/output axes leaves static metadata behind. Supporting that alternative requires a semantically dynamic fixture and a real N512 standard-fusion acceptance test. It is unnecessary for this narrow dispatch-window comparison.

## 3. Common host resources and bench-only scenario inputs

The merged benchmark currently attaches governed ordinary buffers but no explicit Host workspace pool. Its default derived-weight configuration allows `CpuExecutionProvider::workspace_pool` to fall back to an ungoverned local pool. Fix the COMMON harness for both binaries: create `HostWorkspacePool::governed(&manager, governor.clone())` and attach it together with `CpuBufferMemory::governed` to the same CpuMemoryResources before initialization. Keep the existing same-domain native Weights/SessionWorkspace/StepWorkspace scopes and exact MLX177 image. This is a benchmark authority correction, not a production allocation-policy change.

Use a cold bench option such as `--prime-rows 0|512` within an explicitly named window scenario. It controls only an untimed sequence of genuine Session inputs; it is NOT an arena-size hint, manual allocation, runtime dispatch knob, extra quota API, or proof that the kernel widened. Baseline and candidate receive identical sequence/options. Always declare the scenario/model_form even when primeRows=0.

Add a dense route fixture to the benchmark (`--route dense` alongside sparse/clustered): expert1 is selected for every token. Update independent TopK population expectations to N for dense and N/4 otherwise. Keep all weights/scales/zp identical. In the window scenario, A/B/A changes X values while holding the selected route topology fixed; the current benchmark changes both X and topology for variant B, so it cannot be reused unchanged under a “fixed sparse” label. A separate explicit clustered warm-up is described below.

Use the existing same `EstimatedCosts` forcing policy in both implementations: target expert1 for MLX; force CPU by swapping explicit zero/nonzero coefficients. These are forcing controls, not fitted estimates. In forcedCPU keep eligible expert1 and the same foreign-provider fork/resources: replacing it with a plain CPU provider or empty eligibility would bypass the very scan/clear overhead under investigation. Other experts stay CPU.

## 4. Same-Session sequence, cold work outside timing

Each child process creates one new real measured Session and one owner generation (`--owner same`). Independently verify expected finite/nontrivial outputs for every runtime shape/variant outside timed intervals. File creation, external mapping, lowering, Session load/compile, first lazy run, priming, warming and checking are separately labeled; none enter warm latency.

Use this sequence in BOTH binaries for each cell:

1. First N64 current-route A run; record separately, validate output.
2. Untimed N64 clustered run with16 expert1 rows, then N64 current-route A/B/A. This warms the16-row foreign body without growing the token workspace. A sparse N512 prime alone can execute only4-row bodies, so it must not be assumed to warm the candidate's first16-row body specialization.
3. If primeRows>0, run the real N512 current-route input on the SAME Session and validate its independently computed output. No manual workspace reservation, pool injection or new Session here. Record priming and any real grant events separately.
4. At least two complete N64 current-route A/B/A warm rounds, then timed rounds. Requiring actual warm-cache/path evidence is preferable to assuming a fixed count warmed every backend. Preserve the first post-prime run as a separate transition observation.
5. Timed sample brackets `Session.run` only, stopping when synchronous Host outputs are available. Collect raw wall_ns and `(utime+stime)` deltas. Numerical comparison, output hashing and JSON writing happen afterward. Do not report wall-minus-processCPU as GPU time.

Use existing tolerances, not wider tolerances for the candidate; the independent oracle must reject non-finite/all-zero alternatives and A/B must differ above tolerance. Use identical warm counts and iteration counts in A/B. Bounds/arena sizes remain the same across implementation arms and cover primeRows. Do not purge the filesystem/GPU cache or call this disk/GPU-cold.

## 5. Minimal four-cell acceptance matrix

For H1024/I16, N64, both implementations, one MLX177 image and identical explicit capacities/threads:

| Cell | Placement | primeRows | measured route | purpose / expected foreign work |
|---|---|---:|---|---|
| Fresh | forced MLX | 0 | sparse | no enlarged owner; both4×4-row fragments, ordinary16-token window |
| Sparse retained | forced MLX | 512 | sparse | baseline4×4; candidate1×16, same16 expert1 occurrences |
| Dense retained | forced MLX | 512 | dense | both4×16; measures the candidate's clear and route-scan/fallback cost without a launch-count benefit |
| CPU retained | forced CPU, eligible1 unchanged | 512 | sparse | no foreign execute; measures route/clear/tile/fold effects of the changed operation on real CPU execution |

Actual counts override this prediction. Reject a cell if qualification does not establish its intended work. The candidate binds/initializes the larger staging BEFORE narrowing a dense route, and `funded_token_window` may scan64→32→16. ForcedCPU still uses eligibility before its cost decision, so it can also pay that work. Neither is an “optimization cannot touch” control. Fresh is the intended unaffected-path control; preserve it even if other cells look favorable. Clustered retained is an optional additional one-foreign-call control, but it too may pay changed staging/scans and is not equivalent to Fresh.

The narrow mechanical ceiling here is three fewer synchronous foreign invocations (4→1), not a promised4× latency gain. Batch4 versus batch16 can also change the MLX matrix algorithm and repeated dequant/materialization work, while CPU experts/folding remain in whole-Session time. Attribute results to the complete funded-window change, not solely launch overhead; do not reuse these measurements as two generic row/fragment coefficients.

Expected4→1 is specific to the verified16-row body bound and this geometry. For another I/scratch algorithm, first verify actual ordinary bound and fragment histogram; do not enforce a guessed4→1 or increase body batch beyond the original preparation envelope.

## 6. Qualification is separate from performance samples

Run a fresh qualification process/Session with Full Root trace and the same scenario/sequence, separately from trace-off timing. Do not derive speedup from `cpu.expert.fragment` durations or concatenate qualification durations with warm samples. The existing `--trace` path already creates a separate qualification Session, but must be taught the full dynamic/prime sequence, not just the old static ABA.

Before interpreting timed data, require:

- The real functional Session witness passed: its actual workspace owner grows at512 and remains identical when shrinking; actual target batches match4×4 before prime,1×16 afterward and4×16 on dense; no new workspace issuer calls after the large owner is established; actual native scope identity is retained. This witness is ownership proof, unlike a requested byte count or a pointer coincidence.
- Release qualification has exactly one complete-group decision per active expert per Run, expected selected target, original contribution semantics, actual fragment row histogram, total rows and `ok` outcomes; the entire Run succeeds. Preserve per-run markers and do not infer F as ceil(rows/16).
- A benchmark-local governor wrapper forwards real reserve/range calls to the same LedgerGovernor and records request/grant bytes and counts outside timers. Record setup/first64/prime512/post-prime snapshots. Fresh creates no pre-expanded workspace owner; initial bounded range admission must grant its actual preferred upper bound, not a fabricated capacity. Primed calls establish a larger genuine grant and no new grants on warm shrink.
- Do not label requested bytes or a reused raw address as an AllocationIdentity. The current public benchmark does not have the private Session witness's owner accessor. Reuse that owner witness as a prerequisite; if release-instance exact owner identity is additionally required, add only a common diagnostic/bench observation after design review, not a new production memory/provenance capability. Release loan/window qualification plus real grant evidence must not be upgraded into an unobserved physical-owner claim.
- Same canonical MLX177 artifact and SDK images load in both target runs, no core ORT DLL, no experimental block16/general-disable flags or default-CPU override. ForcedCPU must show zero actual foreign compute. Root fragment target labels are not GPU timestamps; use the existing real Metal functional receipt for device execution evidence, and do not claim kernel timing from this protocol.

Historical pilot rows retain their original configuration/provenance and interpretation: synchronous fragment observations only. This common workspace-domain change is new evidence, not permission to retroactively call old pilot workspaces funded or claim their RSS/budget total.

## 7. Small independent cohorts and planned nulls

Predeclare three independent cohorts, each with fresh child processes/Sessions and identical bank bytes. The sampling unit for the reported effect is the independent cohort, not each inner ABA iteration. A minimal schedule per cohort is:

- Sparse-retained primary: baseline,candidate,candidate,baseline (ABBA); reverse to BAAB in the next cohort. The planned repeated baseline and repeated candidate provide A/A and B/B drift controls using the identical pinned binary and identical arguments.
- Fresh, Dense-retained, CPU-retained: one baseline/candidate pair each, reversing pair order between cohorts. This is10 child processes per cohort,30 total, before an optional second I configuration.

Freeze iteration/warm counts and rejection rules before looking at signs. Retain every raw sample. Report paired per-cohort median latency ratios, processCPU, all three cohort ratios and full ranges; report repeated-arm spreads and Fresh movement beside the primary difference. If A/B is no larger than same-arm A/A variation, or Fresh moves comparably, report unmeasured/invalid comparison instead of a win. Do not keep rerunning until favorable. CPU-time is useful host-cost evidence, but a low CPU/wall ratio is legitimate while MLX waits: do not apply a CPU-only efficiency≈1 gate to GPU-backed latency. M1 P/E scheduling and unobserved co-tenants remain possible noise; lock and nulls supplement each other.

## 8. Build/run provenance, lock and disk discipline

Build baseline and candidate serially, with a frozen common harness patch, Rust1.98/release opt3/debug0/incremental0 and exact flags. Require the BENCH executable's actual compiler-artifact row to have fresh=false; record package/manifest_path/src_path/target.kind=bench/opt_level, frozen Cargo.toml harness=false and executable path. Cargo normally reports profile.test=true for a harness=false bench: retain that fact, do not normalize it to false. Preserve copied executables0555 and both images; verify SHA before every child. Different SHA is necessary here but not sufficient without matching source/worktree evidence; accidental same-binary A/B is invalid, never relabel it as a planned null.

Keep source HEAD/diff/untracked proofs, common harness/runner/protocol/analyzer hashes, complete commands/environment, bank/model manifests and all raw output. Pin the exact MLX177 candidate/provenance/SDK hashes, not merely a filename. Do not build under a different source and copy an old executable into the expected location. Do not use cargo clean.

Use the existing original cooperating host lock inode350964014. Build windows may be separate; the OUTER measurement harness must hold that same lock for the entire declared cohort including its setup/oracles/warmups/qualification/AA controls, not release between A/B cells. Record lock generation/inode at both ends. Check known activity before each child and retain available per-PID load/rusage evidence, without routine messages to other user sessions. On macOS do not fabricate Linux /proc or GPU-occupancy counters; label unavailable observations honestly.

Retain the original3.5GiB floor,512MiB growth bound,32MiB logical retirement batches and64MiB maximum per compressed archive. Source/DLL/SDK/EXE originals and all comparison data survive; retire only verified closed task-produced static deltas under the same lock. Compute coarse fixture/prime memory and external-file disk needs up front. If a build or cohort hits a guard, preserve the incomplete receipt/data and mark that cohort incomplete; never widen the guard or splice repetitions across interrupted cohorts. Retry under a fresh predefined cohort ID only after accounting for the actual completed artifacts.

## Implement only after functional gates

Likely common harness edits are limited to Config/parse (bench primeRows/dense scenario), a cold dynamic-routed exporter, `files` externalization, runtime input generation for arbitrary N, per-shape oracle generation, `session` same-domain workspace pool, and `execute` sequence/sample/qualification labels. Reuse `measure` Host-completion boundary and check tolerances. The outer runner handles two pinned executables, order/cohort/nulls, provenance and locking. None requires production flags, a new placement API, per-expert quota, an executor fork or modified MLX177.
