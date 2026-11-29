# Initial portable four-chain candidate — small-group regression

This initial candidate is **not adopted**. All 576 formal processes and 32 smokes pass output/owner/charge guards. Eleven of sixteen cells qualify; four full4/full8 cells resolve CPU reductions, but routed repeated2 resolves an increase and fails the predeclared adoption rule. Five cells fail same-build repetition controls and remain unqualified; six qualified cells are unresolved. No observation was removed or rerun for sign/noise.

| Endpoint | Pattern | Parent CPU s | Candidate CPU s | Paired candidate − parent s | Result |
|---|---|---:|---:|---:|---|
| grouped | single1 | 0.089729 | 0.092013 | +0.001785 | unresolved |
| grouped | repeated2 | 0.072488 | 0.073490 | +0.001021 | unresolved |
| grouped | repeated3 | 0.060200 | 0.060772 | +0.000579 | unqualified |
| grouped | full4 | 0.058216 | 0.050707 | -0.007748 | reduction |
| grouped | tail7 | 0.055844 | 0.055211 | -0.000916 | unresolved |
| grouped | full8 | 0.054886 | 0.046426 | -0.008122 | reduction |
| grouped | tail9 | 0.054767 | 0.050956 | -0.004373 | unqualified |
| grouped | unique3 | 0.088128 | 0.088774 | +0.000186 | unresolved |
| routed | single1 | 0.087271 | 0.088079 | +0.001164 | unqualified |
| routed | repeated2 | 0.069538 | 0.074755 | +0.005109 | increase |
| routed | repeated3 | 0.056112 | 0.060847 | +0.004644 | unqualified |
| routed | full4 | 0.051244 | 0.047247 | -0.004117 | reduction |
| routed | tail7 | 0.048122 | 0.048463 | +0.000345 | unresolved |
| routed | full8 | 0.049678 | 0.043961 | -0.005255 | reduction |
| routed | tail9 | 0.047307 | 0.045874 | -0.001717 | unqualified |
| routed | unique3 | 0.088504 | 0.088629 | +0.000206 | unresolved |

These are complete-process terminal CPU costs from parent wait4, including startup, allocation, warmup, scalar-order oracle, pooled workspace checkout/compute/return and output validation. They are not per-kernel latency or LLM throughput. Every child requests and checks one task thread. Apple M1 Max, 10 logical CPUs, 32 GiB, Darwin27; exact toolchain/environment/SDK are recorded. Native default-feature CPU test binaries contain no mlas feature; no GPU execution.

The operator implementations are real private fused routed MoE and PackedGroupedMatMul kernels. Inputs are tiny resident synthetic Q8_0 fixtures, hidden/depth128, grouped columns64, one selection/top-k, contiguous borrowed activations and preferred operation capacity. This supplies no large-model, mmap/offload, other-format or snapshot-path conclusion. The unchanged single/2/3/unique arithmetic controls remain in the matrix, but the complete candidate can affect their code generation and runtime checks.

The candidate shares a weight block across four independent K-ordered accumulators. It adds fixed local four-value state, no heap allocation, new workspace region, quota operation, pool or public API. Compiler register allocation/spills are not guaranteed absent. Block decode remains outside occurrence grouping. The standalone probe has vector multiplies but scalar additions and no fused instructions; it does not prove actual endpoint instruction identity or complete SIMD accumulation. Comparison is for the entire candidate, not isolated SLP or array-index cost.

Three repetitions, three setup/normal/double doses, baseline/candidate plus a duplicate of each build produce all 576 formal processes. Pair contrasts compare the mean of both same-build normal repetitions. Quality requires physical CPU bound, every same-build ratio within 5%, setup <=25% of normal CPU and setup-adjusted doubling in[1.7,2.3]. Resolution additionally requires all three pair signs agree and median contrast exceed the largest same-build repeat difference from either build. Estimates use unadjusted complete CPU; setup subtraction is only a dose guard. All controls, contrasts, ranges and absolute Darwin-byte RSS high-water marks remain in analysis.json/receipt.json.

Routed repeated2 has paired complete-process contrast +0.0051085s, against parent normal median0.069538s. This is a resolved regression under the fixed rule, not an inference that quota requests increased. Resource interfaces/layouts did not change. The v1 four-occurrence check sits inside every decoded block even when the group has fewer than four rows; source inspection motivates a separate coarse-dispatch candidate. That is a hypothesis about the regression mechanism, not a measured attribution. Any follow-up must freeze a new source/configuration cohort and retain this result.

Output bits match the scalar-order oracle and matching endpoint/case across both builds. Actual workspace capacity is asserted, managed owner identity matches before/after repeated work, and governor/process charges return0 on trim. A production LedgerGovernor is used in the loop; no RecordingGovernor or per-step observer. Exact capacity is selected once from the declared preference and layout preparation stays outside repetition. Source fixture/input/output allocations are outside the workspace ledger, so this is no complete memory-budget claim.

Named helper tests and both endpoint suites pass: helper 2, grouped 17 and routed 17, with one existing opt-in benchmark ignored in each endpoint suite. The special-value test was strengthened to isolated nonfinite values, observable zero signs and nonzero subnormals. A final opaque32-element FMA regression and the full helper pair pass in the optimized candidate binary. Formatting, strict all-target CPU lint and 16 debug endpoint smokes pass. Current helper scalar chains preserve mul/add boundaries; no family graduation or MLAS removal follows.

Parent `f7071d982d7193725066d5002474dd2d790e14e5`; candidate `a0e9e1835f23a35047aedc72d5a740dbb9bef474`. Both old parent production loops equal pinned Git bytes; common diagnostic modules/test files match across trees. Test executable, CPU API, memory API and governor must rebuild fresh=false with exact manifest/source roots. Binary SHA-256 baseline `9d344d176af5a8e7ae66bdab8af207dea8cbac7550f8692ee7de951a4d875eb7`, candidate `135c56ae74636483ed7836fcfae4b833f356687478d4db97e6283451ebe0bfc4`, verified before every process.

Shared cooperating Darwin flock covers build/smoke/formal work. Surviving processes outside each child (including coordinator) consumed 0.00–0.60 CPU seconds per interval; see host-analysis.json. Boundary snapshots cannot exclude transient work, and no isolated-host or CPU-affinity claim is made.

All 2432 raw process files are preserved byte-for-byte in processes.tar.gz, with per-member hashes; source.tar.gz retains both source snapshots with per-member hashes. Extract both into this directory to inspect raw files or verify source digests. Readable metadata, complete builds, optimized helper output, compiler probe and configuration remain alongside them. Incomplete receipts are refused by the analyzer, and synthetic reduction/zero/increase/impossible-CPU controls are retained.

Reproduce with the two pinned worktrees and paths in reproduce/nxrt-occurrence-stage1-inputs.json, using the candidate committed diagnostic files in both trees. The parent applies reconstruct.patch and copies the new packed_occurrence_process.rs from its source snapshot; its runtime loops must remain unchanged. Run the archived study via the shared-lock wrapper using a new empty output directory, then invoke the analyzer. SDK path and lock inode are host-specific; adapt explicitly and record new hashes elsewhere. Do not rerun merely to improve sign, control noise or qualification. Follow-up scope must include broader format/layout/minimum-loan checks before general adoption.
