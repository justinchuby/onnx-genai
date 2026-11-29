# Bounded packed grouped snapshots on Apple M1 Max

Measured on Apple M1 Max, macOS arm64, 10 logical CPUs and 32 GiB RAM. Native CPU release profile, CPU codegen-units=1, MLAS disabled. Rayon was configured to 4; this kernel executes serially. These are synthetic kernel measurements, not model token throughput or GPU results.

The identical benchmark source is linked against parent and candidate CPU code. Retained executables run in before/after/after/before/after/before/before/after order under one shared host lock. Each process warms both loan arms, alternates their seven timed samples, and averages five calls per sample. Every timed call invokes live workspace refinement and `execute_with_workspace`; provider admission, model loading and session dispatch are outside the timer. The final table uses 28 samples per source/loan arm. Both arms check exact output bits. An earlier planner-cost matrix is retained separately in `prior_planner_experiment.json`; the tables here use the final full-batch-first fitter.

Baseline CPU source is `59d642dd7`. The measured final candidate CPU sources are
byte-identical to rebased source `17235e163`; every recorded file hash was
verified after rebase. JSON preserves the original measurement commit and the
equivalent rebased commit, including the separate earlier-planner mapping.

## Representative projection

All rows below use 7 tokens, 16 expert groups, top-k 2, K=1024 and N=512. Repeated routing selects the same two experts across all seven tokens; unique routing uses fourteen distinct experts.

| Format | Routes | X | Parent minimum ms | Candidate minimum ms | Candidate preferred ms | Parent / preferred |
|---|---|---|---:|---:|---:|---:|
| gguf:q8_0 | unique | borrowed | 6.4801 | 6.3196 | 6.3205 | 1.025 |
| gguf:q8_0 | unique | stride-2 | 6.5310 | 6.3559 | 6.3553 | 1.028 |
| gguf:q8_0 | unique | unaligned | 6.3815 | 6.3830 | 6.4059 | 0.996 |
| gguf:q8_0 | repeated | borrowed | 2.8934 | 2.5234 | 2.5099 | 1.153 |
| gguf:q8_0 | repeated | stride-2 | 6.3456 | 6.3616 | 1.9635 | 3.232 |
| gguf:q8_0 | repeated | unaligned | 6.3137 | 6.3197 | 1.9301 | 3.271 |
| gguf:q4_k | unique | borrowed | 17.0776 | 17.0650 | 17.0945 | 0.999 |
| gguf:q4_k | unique | stride-2 | 17.0978 | 17.1143 | 17.0824 | 1.001 |
| gguf:q4_k | unique | unaligned | 17.1030 | 17.0879 | 17.0717 | 1.002 |
| gguf:q4_k | repeated | borrowed | 5.8922 | 5.8706 | 5.8797 | 1.002 |
| gguf:q4_k | repeated | stride-2 | 17.2447 | 17.1112 | 5.8380 | 2.954 |
| gguf:q4_k | repeated | unaligned | 17.1365 | 17.0650 | 5.8083 | 2.950 |

Borrowed rows request the same capacity in both loan arms, providing a within-source null as well as the parent/candidate check. Snapshot minimum is 32,880 bytes; preferred is 57,568 bytes, an extra 24,688 bytes. The 1 KiB canonical decoded-block scratch remains bounded, and no dense expert bank is materialized.

In the repeated snapshot cases, parent-minimum / candidate-preferred medians are
3.23–3.27x for Q8_0 and 2.95x for Q4_K. These gains exceed the within-arm spread
and the movement in the unique-route controls for these projections.

## Small projection control

Here N=2; K=64 for Q8_0 and K=512 for Q4_K. Token/expert/routing geometry is unchanged.

| Format | Routes | X | Parent minimum us | Candidate minimum us | Candidate preferred us | Parent / preferred |
|---|---|---|---:|---:|---:|---:|---:|
| gguf:q8_0 | unique | borrowed | 1.375 | 1.362 | 1.362 | 1.009 |
| gguf:q8_0 | unique | stride-2 | 3.525 | 3.508 | 3.542 | 0.995 |
| gguf:q8_0 | unique | unaligned | 1.629 | 1.633 | 1.542 | 1.057 |
| gguf:q8_0 | repeated | borrowed | 1.167 | 1.104 | 1.104 | 1.057 |
| gguf:q8_0 | repeated | stride-2 | 3.467 | 3.517 | 3.204 | 1.082 |
| gguf:q8_0 | repeated | unaligned | 1.588 | 1.675 | 1.204 | 1.318 |
| gguf:q4_k | unique | borrowed | 33.733 | 33.737 | 33.750 | 1.000 |
| gguf:q4_k | unique | stride-2 | 49.812 | 49.904 | 50.150 | 0.993 |
| gguf:q4_k | unique | unaligned | 34.679 | 34.071 | 34.250 | 1.013 |
| gguf:q4_k | repeated | borrowed | 12.154 | 11.892 | 11.875 | 1.024 |
| gguf:q4_k | repeated | stride-2 | 50.408 | 49.850 | 28.117 | 1.793 |
| gguf:q4_k | repeated | unaligned | 34.117 | 34.062 | 12.221 | 2.792 |

The small repeated unaligned Q8 minimum-loan median moves from 1.588 to 1.675 us
(+0.088 us, about 5.5%); its sample ranges overlap. The preferred median is
1.204 us. This is a residual fixed-cost tradeoff in these measurements, rather
than evidence of zero overhead at every size. With full-batch-first selection, the tiny unique-route Q8 preferred medians
range from 0.5% slower to 5.7% faster than the parent. The earlier snapshot
medians were 3–6% slower; that matrix remains available for inspection. No whole-model overhead bound is inferred.

## Scope and reproduction

The optional layout is capped at 256 KiB beyond the unchanged correctness minimum. Wide rows that cannot fit a second snapshot offer no preference. Actual loans may fit fewer rows, and only occurrences in the same tile share decoded blocks. This fixture offers at most seven-way decode reuse; the number and order of each output’s f32 products do not change. Minimum-only budgets keep the original row traversal.

All-format tests check exact bits, nonfinite activations, selections 1/2/3, minimum/partial/preferred loans, shifted aliases and tail tiles. Invalid final routes are rejected before unreadable X/bank payloads. The governed 4096-call test funds the preferred owner and checks zero warm issuer callbacks. A real native `Transpose → PackedGroupedMatMul` session also checks minimum, two-row and three-row capacity, exact accounting and owner reuse.

Full distributions, compiler/feature data, executable and source SHA-256 hashes, process CPU/wall times and load observations are in [results.json](results.json). Load snapshots retain processes at >=0.5% CPU plus build/lock-coordination processes, with the total process count. Process observations describe scheduling, not a proof of fixed frequency; no frequency or power policy was pinned.

Acquire the shared host scheduling lock used by the other sessions, then run:

```sh
RAYON_NUM_THREADS=4 cargo test --release -p onnx-runtime-ep-cpu --lib \
  kernels::grouped_matmul::packed::tests::snapshot_tiles_cpu_release_ab \
  -- --exact --ignored --nocapture --test-threads=1
```

For the parent comparison, append that same benchmark function to the parent test module, build once, retain both binaries, and run the sequence above without compiling between processes. The recorded Darwin lock is `/tmp/onnx-genai-hostlock-darwin.flock` (inode 344052582); its FD was inherited through every child. The benchmark needs no model download.
