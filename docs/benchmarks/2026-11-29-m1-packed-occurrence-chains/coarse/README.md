# Coarse static packed-occurrence specialization

This independent cohort compares the old production loops against a separate source repair of the rejected initial candidate. No initial observation is replaced. This screening does not justify production adoption: routed repeated2 fails the same-build repeat control (maximum ratio 1.0903), so the initial resolved regression is not demonstrated fixed. Its median paired contrast remains positive; no performance interpretation is assigned to that unqualified cell. Broader-format/layout/minimum-loan timing and a full CPU matrix are deliberately not run for this unadopted candidate.

All 576 formal processes and 32 smokes retain output/owner/charge guards. Result counts: {"reduction": 2, "unqualified": 6, "unresolved": 8}. Every unqualified and unresolved cell is retained; no sign/noise reruns.

| Endpoint | Pattern | Parent CPU s | Candidate CPU s | Paired candidate − parent s | Result |
|---|---|---:|---:|---:|---|
| grouped | single1 | 0.089537 | 0.089563 | +0.000171 | unresolved |
| grouped | repeated2 | 0.072287 | 0.073816 | +0.001220 | unresolved |
| grouped | repeated3 | 0.060283 | 0.061186 | +0.000985 | unresolved |
| grouped | full4 | 0.058372 | 0.047500 | -0.010844 | reduction |
| grouped | tail7 | 0.054641 | 0.052975 | -0.001705 | unresolved |
| grouped | full8 | 0.054266 | 0.045446 | -0.009023 | unqualified |
| grouped | tail9 | 0.054126 | 0.049114 | -0.004164 | unqualified |
| grouped | unique3 | 0.086716 | 0.086685 | -0.000120 | unresolved |
| routed | single1 | 0.086690 | 0.086416 | -0.000191 | unqualified |
| routed | repeated2 | 0.068589 | 0.070561 | +0.003049 | unqualified |
| routed | repeated3 | 0.055906 | 0.055434 | -0.000332 | unresolved |
| routed | full4 | 0.050968 | 0.047267 | -0.004178 | reduction |
| routed | tail7 | 0.048192 | 0.048140 | -0.000127 | unresolved |
| routed | full8 | 0.047508 | 0.045860 | -0.001828 | unqualified |
| routed | tail9 | 0.048239 | 0.047450 | -0.001417 | unqualified |
| routed | unique3 | 0.090247 | 0.089563 | -0.000021 | unresolved |

Packed routed dot_many selects a const-bool specialization once per projection; PackedGroupedMatMul selects it once per expert group. Groups below four keep the original scalar decoded-block/occurrence loop, with no quad initialization or tail slicing. Larger groups use four independent increasing-K multiply/add chains plus a scalar tail. Each decoded block remains shared across all occurrences. The private Dot trait and affine path are unchanged.

This adds fixed local state, not a heap allocation, workspace region, quota request, pool or public EP API. It does not guarantee compiler register allocation or absence of spills. A standalone compiler probe is retained separately from actual endpoint measurements; it does not prove actual endpoint instruction identity or complete SIMD accumulation.

Apple M1 Max, 10 logical CPUs, 32 GiB, Darwin27; native default-feature release CPU test executables contain no MLAS feature. Tiny resident synthetic Q8_0 fixtures use depth/hidden128, grouped columns64, one selection/top-k, borrowed contiguous activations and preferred operation capacity. The comparison does not isolate any one branch, codegen or resource operation. It establishes no other-format, snapshot, minimum-workspace, large-model/offload, GPU or family-graduation claim.

Parent wait4 measures complete-process CPU user+system, including setup, allocation, warmup, oracle and pooled workspace checkout/compute/return. These are not per-kernel latency or model throughput. Three paired repetitions include duplicate builds and setup/normal/double doses, retaining absolute CPU ranges and Darwin-byte peak RSS. Quality thresholds and contrast resolution are unchanged from the initial cohort; see reproduce protocol and analysis.json.

Common diagnostic files match between worktrees; old parent production bytes equal the pinned base. Actual executable plus CPU API, memory API and governor rebuild fresh=false at their exact manifest/source roots. Distinct copied binaries are hashed before every child. Parent f7071d982d7193725066d5002474dd2d790e14e5; candidate 309d0bdbec40200ad85c2bd8187c9f54be1bc391. Binary SHA-256 baseline 9d344d176af5a8e7ae66bdab8af207dea8cbac7550f8692ee7de951a4d875eb7; candidate 9baa160e63c44ffb06d4f39cf7835a5c6581770631a76f0c0619cd3662fe9930.

Formatting, strict all-target CPU lint and positively discovered helper/grouped/routed functional tests are retained in validation/. The optimized candidate helper pair must run and pass. Process guards compare exact output bits to scalar-order references and across builds, assert workspace capacity and pooled owner identity, and require governor/process usage to return zero after trim. Fixture/input/output allocations are outside this workspace ledger; no complete memory budget is claimed.

The shared cooperating Darwin flock covers builds and the complete sweep. Surviving processes outside each child, including the coordinator, consumed 0.00–0.58 CPU seconds per interval. Boundary snapshots cannot rule out transient outside work. No CPU affinity or isolated-host claim is made.

All 2432 raw process files and both source snapshots are preserved byte-for-byte in two tar.gz archives with member hashes; archive-manifest.json covers readable metadata/configuration/builds as well. Extract both archives here to inspect raw records. The unchanged analyzer must replay all 16 cells exactly and refuse incomplete receipts. Host paths/SDK/lock inode are recorded inputs, not portable defaults; adaptation requires a new frozen cohort. Keep the initial rejection and this full result when assessing any broader follow-up.
