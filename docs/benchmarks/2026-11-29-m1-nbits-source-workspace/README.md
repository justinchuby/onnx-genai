# NBits source workspace on Apple M1 Max

Measured 2026-11-29 on Apple M1 Max (10 cores), macOS 27.0.1. Parent:
`19fb20456e07a89eee5dbb727ce2354c5793bf47`. Candidate source fingerprints,
harness SHA and distinct release binary hashes are in [receipt.json](receipt.json).
This is a CPU kernel microbenchmark, not model latency or a GPU result.

One decode/Rayon/BLAS thread; one shared-host flock excludes cooperating builds
and benchmarks. Eight processes run parent/head/head/parent/head/parent/parent/head;
each case has five samples per process. Each cell below is the median of process
medians; ranges are process medians. CPU time uses getrusage user+system, with
wall time retained alongside it in every raw TSV. Start/end controls are combined
within each process. Scalar control is independent of EP code; Relu is a guard
for the shared validation path and is not an independent unaffected control.

The timed loop includes live workspace refinement and compute, with a preallocated
benchmark scratch owner. **Executor governor loan time is excluded.** Derived
weight admission/cache behavior is included. Inputs contain g_idx to exercise
the dense/cache-declined row decoder. Strided sources use stride-two packed bytes,
half scales and stride-two Int32 groups. Numerical output digests and retained
weight bytes must match in every arm; they are checked outside timing. Capacities
must distinguish head snapshots from the parent's ungoverned source copies.

Larger strided cache-declined cases improve about 22–23%; dense declined cases
improve about 4%. Cached 1024×256 cases overlap process spread. Small cached cases
retain a measurable ~74–120 ns cost (about 7–12%) from complete source descriptor
validation: this is not a zero-overhead claim. The 256×256 strided cached case
also shows ~2.3% regression with narrowly separated ranges. We retain validation
rather than add a metadata cache or pin cached weights before workspace admission.
Governed behavior tests separately prove one reused owner, unchanged warm snapshot
canaries and zero warm issuer calls; this benchmark does not measure those loans.

| Case | K×N | Parent CPU ns | Head CPU ns | Head/parent | Parent CPU range | Head CPU range | Parent/head wall ns |
|---|---:|---:|---:|---:|---:|---:|---:|
| scalar_control | 64×1 | 16.3 | 16.2 | 0.992 | 16.1–17.1 | 16.1–16.3 | 16.3/16.2 |
| relu_control | 1024×1 | 76.8 | 75.1 | 0.978 | 75.2–91.8 | 74.5–76.2 | 76.7/75.1 |
| nbits_dense_cached | 16×4 | 1023.9 | 1097.8 | 1.072 | 982.1–1075.9 | 1096.5–1325.7 | 1025.3/1097.8 |
| nbits_strided_cached | 16×4 | 1019.7 | 1139.2 | 1.117 | 988.9–1059.1 | 1136.3–1149.5 | 1022.7/1139.2 |
| nbits_dense_declined | 16×4 | 1554.5 | 1534.0 | 0.987 | 1546.7–1632.0 | 1526.5–1588.1 | 1558.0/1534.1 |
| nbits_strided_declined | 16×4 | 1756.0 | 1615.2 | 0.920 | 1747.8–1863.5 | 1595.6–1636.0 | 1756.1/1615.1 |
| nbits_dense_cached | 64×32 | 1198.5 | 1290.7 | 1.077 | 1161.3–1254.0 | 1272.4–1322.3 | 1198.4/1290.4 |
| nbits_strided_cached | 64×32 | 1204.3 | 1319.0 | 1.095 | 1186.6–1265.5 | 1311.3–1365.3 | 1204.1/1318.8 |
| nbits_dense_declined | 64×32 | 11075.5 | 10579.7 | 0.955 | 11020.5–11207.1 | 10374.0–10624.7 | 11075.5/10579.9 |
| nbits_strided_declined | 64×32 | 14225.7 | 11101.0 | 0.780 | 14121.6–14305.7 | 10884.5–11267.5 | 14226.2/11102.6 |
| nbits_dense_cached | 256×256 | 6159.8 | 6209.0 | 1.008 | 6098.4–6286.9 | 6098.4–6303.3 | 6158.1/6199.3 |
| nbits_strided_cached | 256×256 | 6188.5 | 6332.0 | 1.023 | 6106.6–6254.1 | 6270.5–6475.4 | 6191.6/6327.0 |
| nbits_dense_declined | 256×256 | 301635.2 | 291069.7 | 0.965 | 299147.5–303532.8 | 287041.0–292885.2 | 301625.7/291064.5 |
| nbits_strided_declined | 256×256 | 393438.5 | 302647.5 | 0.769 | 388000.0–397286.9 | 297163.9–303565.6 | 393439.4/302648.7 |
| nbits_dense_cached | 1024×256 | 21320.0 | 21340.0 | 1.001 | 21240.0–21850.0 | 20930.0–21840.0 | 21315.4/21339.6 |
| nbits_strided_cached | 1024×256 | 21300.0 | 21400.0 | 1.005 | 20920.0–21840.0 | 21350.0–21800.0 | 21298.1/21396.2 |
| nbits_dense_declined | 1024×256 | 1201350.0 | 1156120.0 | 0.962 | 1174050.0–1211750.0 | 1147940.0–1168930.0 | 1201340.6/1156119.4 |
| nbits_strided_declined | 1024×256 | 1552440.0 | 1199010.0 | 0.772 | 1533480.0–1575600.0 | 1180600.0–1217100.0 | 1552481.7/1199001.7 |

## Reproduce

Use the repository's `crates/onnx-runtime-ep-cpu/benches/nbits_input_workspace_ab.rs`
harness unchanged in both worktrees, adding its harness=false Cargo bench entry
to the parent. [run_probe.py](run_probe.py) records the exact environment, build
commands, capacities, correctness guards and process order used here. Set its
owned worktree, target, ORT SDK and report paths for the new host, then run it
under the shared lock with the runner's lock-descriptor transport inherited by child processes.
Do not remove/recreate a shared lock file. Use `cargo build --release -p
onnx-runtime-ep-cpu --bench nbits_input_workspace_ab --message-format=json` per arm.

When sharing Cargo targets across worktrees, touching watched crate roots in both
owned worktrees forces recompilation without changing contents. The runner checks
that the CPU artifact is not fresh and that binaries differ. An earlier run reused
the same binary for both arms and was discarded; none of its numbers appear here.
Raw `[0-7]-*.tsv` files include all 800 samples and output/cache receipts. Optional
MLAS, multiworker schedulers, GPU execution and end-to-end inference are not covered.
