# Grouped projection CPU/target overlap qualification

This protocol qualifies coarse CPU/target execution and complete output
correctness. It does not qualify throughput, physical residency or a GPU device
timeline. Each independent packed, affine or dense grouped projection may submit
one CPU task while its caller applies target expert programs. No per-expert task
or quota request is added. Minimum workspace retains serial execution; preferred
workspace adds one output-sized CPU lane and one activation-row scratch lane.

## Fixed checks

1. Run the complete CPU EP and Session library suites and strict Clippy. The
   scheduler tests establish overlapping execution while a non-Sync target stays
   on its caller thread, joining CPU work on failure/unwind, and healthy reuse.
   The Q4_K projection test binds both minimum and preferred workspace with
   mixed routes and aligned/unaligned activation, checks every output value
   against the unfused graph, rejects target failure without publishing any
   output, and retries successfully.
2. Build Session tests with `expert-cost-calibration`. Freeze the actual test
   executable from its successful Cargo compiler-artifact record, requiring
   `fresh=false`. Enumerate and execute exactly
   `packed_hybrid_gpu_overlaps_cpu_misses_with_target_applications` with
   `--ignored --nocapture --test-threads=1`. Use the resource-enabled MLX #192
   image on M1 Max / 32 GiB and a four-worker pool. Two Q4_K projections must
   each select two actual target groups and one CPU group, call the real target
   four times in total, satisfy the unfused complete-output tolerance, and show
   at least one overlapping CPU/target host interval on distinct threads.
3. Build and freeze the actual `native_checkpoint_probe` compiler artifact,
   again requiring `fresh=false`. Run a fresh CPU phase and a Hybrid phase with
   this same binary and the MLX #192 library using the unchanged
   [original-model controller](../full-model-hybrid-mlx-20261208/run_model.py).
   Preserve its original three verified Qwen4-35B-A3B Q4_K_M shards, explicit
   Hybrid arguments, four CPU threads, one warmup/run/decode step, prompt
   `100 200 300`, teacher-forced token 300, context 32 and pressure/disk guards.
   Compare all four complete vectors with
   `abs(hybrid-cpu) <= 0.0002*(1+abs(cpu))`; require finite values, matching greedy
   tokens and a normal process exit. Reuse its `summarize.py` to verify target
   capture and model/runtime identity. Hash-match any deduplicated vectors to
   the already archived Core #3200 blobs rather than storing duplicate payloads.

All heavy builds/tests and GPU phases hold the existing shared Darwin host lock
at inode 366497966. Do not overlap validation with another local performance job.
No hosted CI wait is part of this protocol.

## Interpretation limits

CPU spans bracket actual CPU projection arithmetic; target spans bracket
synchronous application including preparation/gather and target completion.
Their intersection proves CPU/EP callback overlap, not GPU occupancy or exactly
which GPU commands overlapped CPU instructions. MLX trace independently checks
that actual packed target applications execute. Trace-enabled correctness runs
are not matched latency comparisons. Multiple target experts still cross
separate EP boundaries; batched applications and selective device paging remain
separate work.


## Handoff state

Implementation is on `codex/overlap-hybrid-projection`. The
[handoff status and archived logs](handoff/status.json) record 2,634 passing CPU
and 663 passing Session tests. Strict Clippy passes after the test-only
`vec![0u8; 13]` to `[0u8; 13]` cleanup. The full suites preceded that lint-only
change. The real MLX overlap test and original-model candidate qualification
have **not** run. No PR has been created or merged for this branch.
