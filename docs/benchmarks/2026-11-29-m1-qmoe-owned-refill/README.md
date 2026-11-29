# M1 Max QMoE owned decoded backing refill

All four CPU/wall intervals remain **unresolved** under the frozen paired rules. This proves neither a latency benefit nor zero overhead.

This compares the complete owned-refill implementation against its quota-window parent. Both already retain one complete expert quota per serial operation. The candidate reuses actual decoded Vec backing, adds shared source-span checks, and changes private ownership routing. Allocation behavior is independently verified; timing does not isolate allocator cost.

Apple M1 Max, 10 CPU cores, 32 GiB RAM, Darwin kernel 27.0.0. Native CPU Session, one decode/Rayon/BLAS thread requested, no CUDA. Actual checked-in mmap int4 fixture: four tokens, hidden/intermediate 16, four experts, k=1, identity activation. These tiny-fixture results do not establish full-model throughput or GPU behavior.

| Selected experts | Clock | Parent µs | Candidate µs | Paired candidate − parent µs | Largest repeat spread µs | Result |
|---:|---|---:|---:|---:|---:|---|
| 1 | cpu | 13.55904 | 13.53647 | -0.06560 | 0.09375 | unresolved |
| 1 | wall | 13.55859 | 13.53621 | -0.06990 | 0.09304 | unresolved |
| 4 | cpu | 22.39621 | 21.93828 | -0.46019 | 0.30208 | unresolved |
| 4 | wall | 22.39531 | 21.94006 | -0.45732 | 0.31111 | unresolved |

Interpretation follows the frozen protocol, with all 16 processes and 320 sample rows retained. A resolved effect requires qualified scalar/repetition controls, all four paired contrasts sharing a sign, and median contrast larger than the largest own-repeat spread. Unresolved does not prove zero overhead or no regression. The single-expert non-reuse control also uses changed shared decoder checks; it must be reported and cannot isolate removed allocations.

Timing includes Session::run, manager-backed workspace checkout/return, weight load/dequantization, compute and output drop. Mapping, construction, input setup, authority anchor, warmup and output/reference checks are outside clocks. Production LedgerGovernor only, no allocation observer or recording governor in timing. Both versions use discovered 1320-byte workspace charge plus exact 2048-byte expert headroom, zero retention and no prefetch.

The separate allocator integration test observes FC-sized allocations falling from eight to two for four selected experts, and two in both single-expert cases. Positive allocation controls, output bits, source traffic and charge teardown are checked. This observes selected FC buffers, not every allocation or Arc metadata. First admission still creates ownership metadata, and other kernel allocations remain.

The resident inline oracle shares production arithmetic; it independently checks storage/admission, not the arithmetic implementation. Output bits are also matched across builds. Cumulative residency peak bounds overlap but does not prove every timed call is Dense. Dense execution is inferred from private governors, exact headroom, fixed source and no competing users, without adding a timed per-call observer.

Parent commit: `9a12f4bb11706cd64175f12adbd2d36232fb44da`; candidate production commit: `d634a96fe392776053fae683686267f08440c6bb`. Both clean worktrees contain identical committed benchmark files. Source snapshots, configuration hashes, compiler output and exact artifact origins are archived. Key libraries and benchmark itself require fresh=false. Executables are copied preserving mode and hashed before every run. Parent binary SHA-256: `98a2c9a691a9af5586ad9855a75aef48b185b985fbcc468f25b3f7a29db6364b`; candidate: `a4d92e71d87de8f599ba9e8b1fee9aea2aafd77a2a1024949b88c505975f6ea9`.

The cooperating host flock covers builds and the entire sweep. Redacted process CPU boundary snapshots are preserved. Surviving processes outside the measured child (including the coordinator) consumed 0.18–1.26 CPU seconds per interval; see `host-analysis.json` for named-process observations. This is a shared-host measurement; snapshots cannot exclude transient foreign work and no CPU affinity or isolation is claimed.

Reproduce using the pinned clean worktrees and paths in reproduce/nxrt-qmoe-owned-refill-study.py, archived protocol/analyzer and the shared-lock wrapper. The SDK path and lock inode are host-specific: adapt them explicitly and record new configuration hashes on another host. Use a new empty output directory. The runner refuses source drift, stale benchmark artifacts, differing outputs/contracts and incomplete runs. Invoke the archived analyzer against the result folder. Never rerun merely to improve sign or noise.

Correctness validation: CPU library 2419 passed, 26 existing ignored; allocator integration one passed and zero ignored; formatting and strict all-target CPU clippy passed. Full receipts/logs are in validation. No hosted CI wait or CUDA runtime test.
