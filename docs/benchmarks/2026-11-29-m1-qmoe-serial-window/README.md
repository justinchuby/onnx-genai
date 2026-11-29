# M1 Max QMoE serial transient window — unresolved latency comparison

Both parent and candidate pass the numerical, mmap-route, ownership and quota guards. All four timing intervals remain **unresolved** under the predeclared paired rules. This supplies no resolved CPU/wall benefit or regression, and does not prove zero overhead. Do not interpret reduced grant counts as model throughput.

Apple M1 Max, 10 CPU cores, 32 GiB RAM, Darwin kernel 27.0.0; one decode/Rayon/BLAS thread requested. Native CPU Session only, no CUDA device. The tiny checked-in int4 QMoE fixture uses four tokens, hidden/intermediate 16, four experts, k=1, identity activation. This is an actual mmap-backed Session workload, not a complete model, large working set, memory-bandwidth tier, allocator-only or quota-callback-only measurement.

| Selected experts | Clock | Parent µs | Candidate µs | Paired candidate − parent µs | Largest same-arm repeat spread µs | Result |
|---:|---|---:|---:|---:|---:|---|
| 1 | cpu | 13.45361 | 13.56040 | +0.10791 | 0.20638 | unresolved |
| 1 | wall | 13.45311 | 13.55982 | +0.10784 | 0.20565 | unresolved |
| 4 | cpu | 22.53516 | 22.45675 | -0.08610 | 0.26667 | unresolved |
| 4 | wall | 22.54592 | 22.45796 | -0.08797 | 0.26649 | unresolved |

The scalar and repeat controls qualify in every interval. All four pair contrasts must have the same sign and exceed the case’s own repeat spread to resolve an effect; neither case does. Single-expert CPU pair contrasts range from −0.775 to +0.162 µs; four-expert CPU contrasts range from −0.154 to +0.022 µs. Raw arm ranges and every process/repetition are retained in `analysis.json` and TSV files. The roughly 0.21/0.27 µs repeat spreads describe this cohort, not universal regression bounds or confidence intervals.

Each process uses the production `LedgerGovernor`, with the same manager-backed workspace pool and derived weights in one Host domain. Its discovered retained workspace charge is 1320 bytes, and the exact remaining headroom is one complete 2048-byte expert payload. Retention is zero and prefetch is off. The timed boundary includes Session run, workspace checkout/return, selected-weight load/dequantization, compute and output drop. Creation, mapping, authority anchor, inline-weight resident reference, output/route checks and >=200 ms warmup are outside clocks. No Recording/CountingGovernor is present in timing; existing production metrics remain part of both builds. The resident reference is independent of mmap storage/admission, not an independent mathematical implementation (this is also the intended scope of the frozen source comment’s word “independent”).

The residency metric is a process-cumulative peak. It directly bounds simultaneous payloads, not the Dense/row-streamed selection of every timed call; mmap misses and bytes-read do not distinguish those variants either. Dense execution is expected from the private production governor, constant sources/shapes, fixed complete-payload headroom and absence of competing users of that governor. That is source/budget reasoning, not per-timed-call variant observation. No observer was installed in the timed path. Interpret the table as the governed serial QMoE workload under those constraints.

The independent #2914 behavior test observes three actual invocations each making one nonzero 2048-byte payload grant; construction separately issues a zero-byte authority anchor. That counter result is not a timing attribution. Decoded weight vectors are still allocated and destroyed per expert.

Frozen parent `547f461248b77d2f392138483938b483b8cb0efa` and candidate `9f9e6342dd2fbe2e4bfab8ce39a37af5c84c9cae` differ only in the QMoE implementation and its architecture note. Both receive the same benchmark driver/module/README. Key library and benchmark compiler-artifact records require `fresh=false` and matching manifest/source roots. The benchmark’s own checksum is invalidated as well as libraries. Executables are copied from the returned artifact, with execute permission and per-run SHA verification. Distinct hashes are evidence of distinct artifacts, together with these source checks, not semantic proof alone.

Parent executable SHA-256: `159f56f7610cab4d7f3ef981d3ddd00eeae4b5f9daee38d1a376ada3489b28e3`.
Candidate executable SHA-256: `9f56e30fb935e1433ca26538abda9fbc1bb6076ade25437dc3b6471f12ab03c4`.

All 16 formal processes (320 CPU/wall TSV rows), four smoke processes, source snapshots, reconstruct patches, complete build output, configuration hashes, protocol and analyzer are preserved. Every process checks output bits against an inline-weight resident reference that shares production arithmetic but bypasses mmap admission and against the matching case in the other build; workspace owner/charge, exact source traffic, no retained entries, one-payload residency and teardown charges are checked. Smoke numbers are correctness diagnostics only.

The shared host lock covers compilation and measurement. Boundary snapshots retain PID/PPID/process CPU while redacting unrelated command names. Surviving processes outside the measured child (including its coordinator) consumed 0.71–2.25 CPU seconds per formal process interval; no known foreign build/model process was observed at boundaries. This is a shared-host result, not an isolation claim; boundary snapshots cannot exclude transient foreign work.

Reproduction is host-specific: create the two worktrees named in `reproduce/nxrt-qmoe-window-study.py` at the pinned commits, copy the three common benchmark files from `candidate/source` into both, and use an empty `/tmp/nxrt-qmoe-window-study` output location. Restore the archived protocol/analyzer to their named `/tmp` paths and run the study through the cooperating host-lock wrapper. The archived wrapper’s inode guard belongs to this host; adapt it to the actual shared lock on a different host and record the new configuration hash. Preserve SDK/toolchain and explicit environment settings. The script refuses source drift, reused output, stale benchmark artifacts, differing outputs/contracts or incomplete formal runs. Then invoke the archived analyzer against the receipt directory; an incomplete receipt is refused. Do not rerun merely to improve the sign or noise.

Validation: strict Session benchmark lint and formatting, both debug smoke cases, both rebuilt release smoke cases, and all formal source/ownership/numerical guards passed. No additional product runtime API or caching policy is introduced by the harness.
