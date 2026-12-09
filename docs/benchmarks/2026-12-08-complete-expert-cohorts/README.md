# Complete eligible-set timing on Apple M1 Max

2026-12-08, Apple M1 Max (32 GiB), macOS 27.0.1, native execution and an absent
ORT dylib. One requested Rayon/decode/BLAS thread. This study uses the exact
fresh=false release binary retained in [complete-set qualification](../../validation/complete-expert-calibration-20261208/README.md).
No runtime implementation or default placement policy is changed.

All three source experts are explicitly eligible. CPU arms force CPU; MLX arms
must execute every active expert on MLX. Hidden/intermediate 512/512, rows 8/64,
fixed clustered router, A/B variants change X only. The loaded model is the
serialized Routed node exported cold through production fusion. Cached MLX has
an 8 MiB encoded-source budget; Cached CPU has one byte (zero complete experts).
This is not the same source form/route/eligible set as the prior subset study;
no cross-study absolute-time speedup is inferred.

## Verdict

- **8 rows: unqualified.** Process `p1-r8-mlx-cost` has a 5.43% process-CPU
  A/A repeat discrepancy, exceeding the predeclared 5%. The entire geometry
  stays unqualified for both clocks; no process is removed or rerun.
- **64 rows: unresolved.** Controls pass, but Cached-versus-transient paired
  signs vary and the contrast is below the larger own-arm spread. This applies
  to wall and process-CPU time.

For the qualified 64-row fixture, diagnostic whole-Session wall medians are:

| Arm | Median ms | Full process-median range ms |
| --- | --- | --- |
| CPU, estimated forcing | 93.237 | 91.117–95.589 |
| CPU, Cached forcing | 93.284 | 91.150–97.519 |
| MLX, transient body | 2.641 | 2.601–2.726 |
| MLX, Cached bodies | 2.585 | 2.576–2.749 |

The paired transient-minus-Cached MLX wall contrast is only +0.030 ms, against
0.173 ms of own-arm spread, and one of eight pairs has the opposite sign.
This does not establish a caching speedup, a zero-overhead result, full-model
throughput or a CPU/GPU algorithm-independent comparison. All original values,
including the unqualified 8-row case, remain in [analysis.json](analysis.json).
No default policy is tuned from these data.

## Evidence and scope

The new CLI separately passed 10 positive / 6 rejection cases, including
complete-set 128→64 row rebinding, inactive eligibility, malformed lists and
insufficient cache budget. This cohort then passed eight fresh Full processes:
256 oracle-checked Runs / 768 group decisions. All actual active experts target
MLX in GPU qualifications; CPU qualifications target none. At 64 rows the
independent populations are 64/16/48, totaling 128 selected rows, all eligible.

The fixed queue ran 64 fresh trace-off processes with 3,840 warm Session samples.
Every original output and Host workspace owner/issuer stability check passed.
Original six-bank manifests match across all arms/geometries, and each geometry's
serialized model hash is identical across processes/policies. No observation is
discarded. All CPU-control spread, foreign-work boundary and reported-GPU-before
checks pass; only the stated 8-row repetition gate fails. AGX's undocumented
boundary gauge and process snapshots do not prove GPU isolation or absence of
short-lived contention.

Timers cover synchronous Session.run through Host output production; destruction
and oracle checks follow timing. This includes the Host router/fold and multiple
synchronous target fragments. It is not a single fused device-wide MoE launch,
pure quota cost or GPU kernel time. Fixed routing does not imply every fragment
has the same shape. Both MLX policies have three synchronous target fragments
per Run at 8 rows and five at 64 rows. Independent native Compute counts agree
(96 / 160 across each 32-Run qualification); see
[fragment-boundaries.json](fragment-boundaries.json). This is a concrete
remaining fusion/synchronization boundary, not proof of which part dominates
latency. Physical residency, selective paging, asynchronous overlap
and CUDA remain outside this evidence.

## Custody and reproduction

The [protocol](PROTOCOL.md) was fixed before execution. The runner hashes the
verified binary/plugin before each child and holds the shared Darwin fcntl lock
through all qualification and timing positions (inode 366497966). Linux
`hostlock.sh` is unsupported here; no Linux lock or `/proc` proof is claimed.
[Receipt](receipt.json) records all 72 commands/exits, source commit, hashes and
environment; the linked qualification receipt/source patch supplies the actual
benchmark build provenance, rather than claiming these runs rebuilt it.

[raw-data.tar.gz](raw-data.tar.gz) losslessly contains all 304 original outputs,
Full/native traces, stderr/stdout and compressed host snapshots. Every original
byte hash/length is in [raw-manifest.json](raw-manifest.json). Packing and full
reanalysis have identical analysis SHA256:
`47b3cb9f22bd79bb9234c4f3a2332bbb9bb770f40ec4dd72e71c13e5ebbd36a8`.
Run `python3 analyze.py` here to verify archive bytes, source/arm identity,
all exits, exact sample order/cardinality and the predeclared gates. The executed
runner is retained unchanged; reproducing needs fresh output paths and verified
local binary/plugin paths. Do not overwrite the retained evidence.
