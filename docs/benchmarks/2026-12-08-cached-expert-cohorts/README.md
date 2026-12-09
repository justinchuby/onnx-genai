# Cached expert timing contrast on Apple M1 Max

2026-12-08, Apple M1 Max (32 GiB), macOS 27.0.1, one requested
Rayon/decode/BLAS thread, native execution and an absent ORT dylib. The verified
release executable and resource-enabled MLX plugin are exactly those retained
in [#3182 qualification](../../validation/cached-expert-calibration-20261208/README.md).
No runtime implementation or default policy changes accompany this study.

The predeclared [protocol](PROTOCOL.md) compares EstimatedCosts (transient
expert-body execution) with Cached placement. Only expert 1 is eligible for the
GPU; the two CPU controls execute the same original banks. Hidden/intermediate
are 512/512, with row counts 8 and 64. This is a routed affine-UINT4 fixture,
not full-model decoding. Cached MLX gets 8 MiB of encoded-source cache budget;
Cached CPU gets one byte, which cannot fit a complete expert.

## Result

All controls passed, but the Cached-versus-transient difference is **unresolved**
for both geometries and both wall/process-CPU clocks. Its paired sign is not
consistent and its magnitude is smaller than the larger arm's own spread.

| Rows | Transient MLX wall ms, median (process range) | Cached MLX wall ms, median (process range) | Paired transient−cached wall ms | Larger own-arm spread ms |
| --- | --- | --- | --- | --- |
| 8 | 11.406 (11.345–11.483) | 11.367 (11.284–11.438) | +0.046 | 0.153 |
| 64 | 81.263 (81.176–83.180) | 81.230 (81.175–83.079) | +0.017 | 2.004 |

These are diagnostic fixture medians, not an attributed speedup or a zero-cost
claim. Process-CPU contrasts are also unresolved; all values and ranges remain
in [analysis.json](analysis.json). Do not turn the near-equal global medians
into proof that retaining expert programs has no value on other workloads.

The largest CPU-control process spread was 3.02% (8 rows) and 3.00% (64 rows),
below the declared 10%. The largest A/A repeat discrepancy was 1.70% and 1.20%,
below 5%. No known foreign build/inference process appeared at the boundaries;
AGX's reported device-utilization gauge was 0 before every timed child. This is
shared-host boundary evidence, not proof of GPU isolation or absence of transient
activity. No samples or processes were discarded or rerun.

## What this experiment covers

Eight independent Full qualifications passed: 104 runs / 312 complete group
decisions, original nonzero independent unfused A/B/A oracles and actual policy/
fragment checks. Then 64 fresh trace-off processes emitted 3,840 warm whole-Session
samples, with source banks/model hashes checked across processes and policies.
Every timed process passed the existing workspace owner/issuer stability checks.
Timers bracket synchronous Session.run through Host output production. Numerical
checks and output destruction follow timing; cold setup and first-call samples
are kept separate. This does not isolate quota requests, compilation or kernel
time from the other Session work.

At 64 rows, the actual complete group populations are 64/16/48. Only expert 1's
16 rows target MLX: **1/8 of all selected expert rows**. Clustered/sparse A/B
routing also changes fragment geometry. These observations explain the coverage
limit; they do not prove a wall-time ceiling or the cause of an unresolved
contrast. An all-eligible, fixed-route study is needed before judging whole-layer
GPU MoE or choosing a default Cached policy. Physical residency, selective paging
and asynchronous overlap remain outside this evidence.

## Reproduction and custody

[Receipt](receipt.json) records every actual command, executable/plugin hashes,
source commit, lock inode and environment. The runner holds the same Darwin
fcntl lock for all qualifications and timed positions (inode 366497966); no
Linux `/proc` hostlock claim is made. The source/compiler-artifact chain is the
linked #3182 receipt, including its fresh=false benchmark artifact. This study
reuses that exact verified executable rather than claiming a rebuild occurred.

[raw-data.tar.gz](raw-data.tar.gz) losslessly retains all 304 original JSON,
Full/native trace, stdout/stderr and compressed host snapshot files. Every
original file's byte length and SHA256 appear in [raw-manifest.json](raw-manifest.json).
Packing and reanalysis produce the identical analysis SHA256:
`8ab1530a2298885133130fc813afb9eebd21510606e0a41469cd135286a6d379`.

Run `python3 analyze.py` here to validate every archived byte hash, source/arm
identity, all 72 exits, sample cardinality/order and predeclared control gates,
then regenerate the result. The executed runner is preserved unchanged; a new
run needs a fresh output directory and verified local executable/plugin paths.
Never rerun into these retained result names. No production tests were repeated
for this data-only change; archive integrity and full reanalysis passed.
