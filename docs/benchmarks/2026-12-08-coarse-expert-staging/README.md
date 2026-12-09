# Coarser foreign expert staging on Apple M1 Max

2026-12-08, Apple M1 Max (32 GiB), macOS 27.0.1, native runtime with an absent
ORT dylib, one requested Rayon/decode/BLAS thread. This compares identical
benchmark/plugin/input bytes in verified baseline and candidate binaries. The
candidate only changes the optional foreign staging preference from 256 KiB to
1 MiB, sharing one helper across selected MoE and grouped-projection dispatch.
The one-row minimum path, actual-loan fitting, source ownership, target scratch
bounds, original-rank weighted fold and successful-only output commit remain.
Stock CPU-only tile policy and EP/resource APIs are unchanged.

## Measured result

All predeclared controls passed. At 64 rows, hidden/intermediate 512/512,
complete eligible set [0,1,2] and fixed clustered routing, both MLX placement
modes show an attributable fixture improvement on wall and process-CPU clocks.

| Placement | Baseline Session wall ms, median (process range) | Candidate wall ms, median (process range) | Median paired wall reduction ms | Larger own-arm spread ms |
| --- | --- | --- | --- | --- |
| Estimated forcing | 2.699 (2.628–2.703) | 1.784 (1.778–1.788) | 0.915 | 0.076 |
| Cached | 2.691 (2.619–2.698) | 1.759 (1.750–1.764) | 0.927 | 0.079 |

All four adjacent build-pair contrasts have the same sign and exceed both
builds' own spread and repeat noise. Process-CPU paired reductions are 0.350 ms
(estimated) and 0.345 ms (Cached), also qualified. At 8 rows, unchanged-path
controls pass and build differences remain unresolved. These are synchronous
whole-Session fixture measurements, approximately 34–35% lower wall latency at
64 rows, not full-model throughput or a pure synchronization/quota timer.

Independent Full/native traces agree: each MLX Run at 64 rows has **5 target
fragments before, 3 after**. At 8 rows both have 3. Larger target batches also
change packing/GPU execution granularity, so the latency delta is not attributed
solely to one component of the synchronous boundary.

## Resource and portability tradeoff

The recorded 64-row Host workspace allocation extent grows from 400,678 to
662,822 bytes: **+256 KiB**. Its requested minimum remains 146,726 bytes in both
builds. At 8 rows both retain 86,582 bytes. Every timed process keeps the same
actual Host workspace owner after first Run and warm measurement; observed
Host issuer count stays 3, with no warm issuer calls added. This is that explicit
Host governor/owner record, not total CPU/GPU allocation, physical residency or
RSS accounting.

The preference is bounded, not a new quota or a promise of an optimal batch size.
Global routing/Y and target scratch remain separately represented in the same
operation layout; 1 MiB does not cap the whole operation or process. Low grants
still choose smaller fitting tiles and can run the original one-row path. Cold
prefix metadata can grow to more row counts (up to four times the old byte-derived
preference), so startup/retained metadata can increase; no cold-start gain is
claimed. Wider/longer requests may still fragment. No per-expert credits, extra
pool, allocator policy, worker policy or EP capability API was added.

## Validation

- Cache selection: 47 passed, including 8 actual MLX cases. The new 512-row
  nonzero-oracle regression checks one target call per complete selected group,
  healthy reuse and unchanged compiled-program count.
- Original grouped-source dispatch: 3 passed (CPU, real MLX, resource-enabled
  MLX), exercising minimum/preferred loans, short-loan rejection, math and scopes.
- Strict CPU EP/session library/test Clippy passed; rustfmt and diff checks pass.
- A/B Full qualification: 16 fresh processes, 368 oracle-checked Runs / 1,104
  complete group decisions. Actual native Compute counts equal target fragments.
- Timings: 64 fresh processes / 3,840 warm Session samples, no reruns or omitted
  samples. CPU warmup is 8 ABA rounds and GPU warmup 100, identical between builds
  per arm; every process supplies at least 200 ms of observed warmup work.
- Loose and archived reanalysis produce identical analysis SHA256:
  `59b6c152e2cdac6eb2b9678bf9d7300bd574bd239d56a1412165bb5d8dbb3e73`.

## Toolchain boundary

The frozen A/B cohort was built with repository-pinned Rust 1.98.0, before the
concurrent #3185 upgrade. During final integration, main moved to Rust 1.100.1.
The branch is rebased onto that main; correctness, minimum-loan tests and strict
lint pass there (78 relevant tests, including HostPool alias/reuse and
malformed-row/symbol/routing guards); see [integration.json](integration.json). These old-compiler timing numbers are not a measured
Rust 1.100.1 result. The measured source patch/fingerprints remain retained; a post-rebase lint
cleanup uses direct NonZero division/remainder and safe Box::into_non_null.
Those integration/dependency changes and new compiler code generation are
outside the frozen comparison. No claim transfers its precise latency to another build. Cargo 1.100 also emits
maintained-fork manifest-inheritance notices; no manifests, lint allowances or
maintained-source gates were changed.

## Reproduction and limits

[Protocol](PROTOCOL.md) was fixed before execution. Eight build positions are
baseline/candidate/candidate/baseline/candidate/baseline/baseline/candidate, with
matched adjacent-pair arm rotations. [Analysis](analysis.json) preserves every
process median/range, A/A repeat, paired contrast and gate. The 8-row control
checks also gate 64-row attribution. Source bank/model hashes match all builds,
policies and processes. Outputs are checked against the original independent
unfused graph after each sample. Timers stop after synchronous Host output
production, before output destruction/oracle validation; cold setup/first calls
are not compared as disk/GPU cold measurements.

Baseline binary SHA256:
`3766619907ddf50222e4a2b48eb16cf51911935046a3abb29f89eaee54927467`.
Candidate SHA256:
`57a6b165af586e38a899140c5fddfd77453ab7e0b2a88a90d7f4ee238d513866`.
The benchmark source hashes match. Baseline provenance is the retained
[#3184 qualification](../../validation/complete-expert-calibration-20261208/receipt.json).
Candidate's own tiny benchmark fingerprint was invalidated under the shared
lock, requiring an actual fresh=false benchmark artifact, not merely rebuilt
libraries; [candidate-build.json](candidate-build.json), library artifacts,
checksum record and source patch retain that evidence. Reconstruct the source
change with `git apply --unidiff-zero source-change.patch` on its recorded base.

All 352 original results, host/native traces, stdout/stderr and host snapshots
are losslessly retained in [raw-data.tar.gz](raw-data.tar.gz), with per-file byte
hashes in [raw-manifest.json](raw-manifest.json). Run `python3 analyze.py` here to
validate them and regenerate the result. The executed runner is preserved; a
new run needs fresh paths and verified binaries. Do not overwrite this evidence.

The whole cohort holds the shared Darwin fcntl lock (inode 366497966). Process
snapshots and reported AGX gauges pass the declared boundary checks but cannot
prove GPU isolation or rule out short-lived contention. No Linux /proc lock,
CUDA, physical-residency, paging, async-overlap or whole-layer device-fusion
claim is made. Routing/folding remain on the Host and target calls synchronous.
