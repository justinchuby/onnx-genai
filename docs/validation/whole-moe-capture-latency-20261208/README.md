# Whole-MoE capture latency: improvement unqualified

On Apple M1 Max / macOS 27.0.1, the #189 plugin's steady-state process medians
were lower than #188 in this small Q4_0 fixture, but neither workload passed the
preregistered improvement criterion. Do not cite this cohort as a speedup.
Structural capture and dynamic recovery are qualified separately in
[the preceding GPU evidence](../whole-moe-dynamic-capture-20261208/README.md).

| Banks | Pooled baseline median | Candidate median | Baseline process-median spread | Qualified improvement |
| --- | ---: | ---: | ---: | --- |
| Fixed | 394.54 us | 367.70 us | 24.11% | No |
| Mutable | 396.36 us | 369.46 us | 10.12% | No |

There are six fresh processes per workload/label, with baseline and null labels
loading the **same frozen library**. Both baseline labels are pooled in the
table. Each process warms up for 16 calls and measures 64 calls. Every call
checks complete output shape and nonzero values against the unfused reference;
CPU fallback is disabled. All 2,880 calls passed. See summary.json for every
arm's median/range and the per-process medians, and results.json.gz for all
individual timings. No observations were removed and the cohort was not rerun.

Protocol, runner, analyzer and common benchmark source were pushed in the
protocol_commit recorded in manifest.json before timing. The exact randomized
order and decision rule are in protocol.json. The A/A steady-state discrepancies
were 2.53% and 0.27%; the candidate did not beat both baseline labels in every
block, and its median improvement was smaller than baseline spread in both
workloads. These outcomes independently fail the declared criterion.

The timer encloses Session::run and a complete CPU-readable output copy, so
queued Metal work must be completed before timing stops. It excludes fixture
construction, CPU reference execution and assertions. This measures host-boundary
inference-call latency, not GPU-only kernel time. Trace/signpost/capture/verbose
environment switches are removed from timed child processes. The identical
common host executable was freshly built, copied and fingerprinted before the
sweep; host-build.json records the exact compiler-artifact with fresh=false.
Plugin fingerprints identify the already qualified frozen #188/#189 builds.

First-call timing is kept separate and unqualified: candidate first calls range
about 0.84–0.87 s, while the identical baseline binary ranges about 0.13–1.53 s
across labels/processes. That baseline variability prevents attributing a cold
startup difference to this change. Session construction is outside even that
first-call timer.

The shared Darwin host lock was held across all 36 processes. Process/load
observations are archived for every cell; the coarse foreign CPU guard did not
fire. Background OS activity remained (including airportd), and the guard does
not prove GPU quiescence or eliminate thermal/cache effects. A/A and within-arm
spread remain necessary. This is T=3, E=3, K=2, H=64, I=64, not a full language
model, a residency/VRAM study, token throughput, or evidence for automatically
replacing Cached placement. Next qualification must use representative larger
expert banks and complete-model execution rather than extrapolating this fixture.

Run `python3 verify.py` here for offline evidence checks. To reproduce the
original protocol on an Apple GPU, provide the exact fingerprinted binaries to
`run.py --host ... --baseline ... --candidate ... --output <new-directory>`.
Analyze that new cohort explicitly with `analyze.py <directory>/results.json`;
retain it separately rather than replacing this record.
