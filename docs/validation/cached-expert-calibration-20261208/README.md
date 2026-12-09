# Cached expert calibration qualification

2026-12-08, Apple M1 Max, 32 GiB, macOS 27.0.1. This is path/oracle qualification,
not a latency study. All processes use native execution, an absent ORT dylib,
one requested Rayon/decode/BLAS thread and the shared Darwin fcntl lock
(inode 366497966). Linux `hostlock.sh` is unsupported here; no Linux lock or
/proc isolation evidence is claimed.

| Scenario | Policy | CPU runs / target groups | MLX runs / target groups |
| --- | --- | --- | --- |
| Serialized standard graph, 8 rows | EstimatedCosts | 10 / 0 | 10 / 10 |
| Serialized standard graph, 8 rows | Cached | 10 / 0 | 10 / 10 |
| Serialized routed node, 16-row prime then 8 rows | Cached | 24 / 0 | 24 / 24 |

Every run has three complete expert-group decisions. All 88 runs / 264 group
decisions passed exact policy and target-selection checks, synchronous fragment
completion and nonzero independent unfused A/B/A oracle checks. Both paths share
original six-bank fixture bytes. Only expert 1 is eligible. Cached MLX has a
1 MiB encoded-source budget, zero CPU miss share and max batch rows 8 or 16.
The Cached CPU control has a positive one-byte effective budget, unable to fit
one complete fixture expert. Declared/effective budgets are recorded separately.
The first attempted zero-byte CPU control was rejected by the existing API;
it was corrected before these six final qualifications, without changing the API.

The executable artifact is fresh=false in the retained compiler receipt. Binary
SHA256 is `525c775fc895d44212c528de41d207bc88bcee5500017f2d33d30cde0b5f312d`;
plugin SHA256 is
`db9a42e3483f7bc1440ef556d24e739d151ca7d781e592f671a4232e0f1c321a`.
[Receipt](receipt.json) retains each actual command, source base, executable
origin, source hash and return code. Library artifact origins and source hashes
are retained alongside the exact benchmark source and source-change patch.
The runner sources preserve the executed local paths; reproduction must use
fresh output paths and rebuild/copy the benchmark from its actual artifact row.
Do not reuse an old executable merely because its dependencies rebuilt.

Each result JSON retains all run decisions and resource snapshots. The matching
host and per-process MLX-native trace JSON, stdout and stderr preserve raw evidence. `samples` and
`transition_samples` are empty in every result. The observed Host governor issuer count is 3 after every qualified Run in all
six processes; no warm issuer calls are added. This is that explicit Host
workspace governor, not all backend allocations or total quotas.
Positive-budget validation is
also exercised: `--cache-mib 0` rejects before execution. Strict benchmark
Clippy (`--features expert-cost-calibration -- -D warnings`), rustfmt and diff
checks passed. Release compilation passed; no CUDA hardware was used.

This verifies the benchmark reaches Cached placement and correct real MLX
execution, including row rebinding. A policy label alone does not independently
prove cache-hit counts, physical GPU residency or completed asynchronous work.
No speedup, low-overhead, full-model throughput, paging or overlap conclusion
is drawn. Timed cohorts still need independent processes, source/executable
identity, controls, same-arm spread and retained samples before interpretation.
