# NBits batched decoder workspace on Apple M1 Max

Measured 2026-11-29 on Apple M1 Max (10 cores), macOS 27.0.1. Parent:
`cdaf3de0eab6e39795d2a651fc2c02c6ae08a037` (#2895). Source/harness fingerprints,
forced-rebuild checks and distinct binary hashes are in [receipt.json](receipt.json).
The final candidate uses eight complete-operation regions, including one combined
prefill destination/decoder region. This is a CPU microbenchmark, not model latency.

## Scope and method

One Rayon/decode/BLAS thread, a stable shared-host flock across build and timing,
and the same release harness in both owned worktrees. For each M in {1,8}, run
parent/head/head/parent/head/parent/parent/head, five samples per case per process.
All 1,600 samples are retained in the sixteen TSVs. Table entries are medians of
process medians; ranges are process medians. CPU time is getrusage user+system,
with wall time retained alongside it. Start/end controls are combined per process.
Scalar control is independent of EP code; Relu observes the shared EP path.
No samples or processes are discarded. M=1 Relu has a noisy head range, so small
ratio differences alone do not establish a universal performance effect.

The timed loop includes live workspace refinement and compute using preallocated
benchmark storage. **Executor governor loan time is excluded.** Derived-weight
admission/cache behavior is included. Dense/strided sources and retained/declined
weights are separate cases; g_idx forces the generic dense/row decoder. Every run
checks numerical digests and retained byte counts against the other arm. For M=8,
head workspace must increase by exactly 4*(M*N+K) bytes in this one-shard run;
M=1 capacity must be identical. Metadata and pool widths remain live.

The new fallback removes the separate second M*N matrix allocation and places
one destination matrix plus bounded shards*K decoder values in the operation
loan. Warm retained hits do not initialize that region. Same-ledger integration
tests separately cover a 252-byte workspace-only budget and a 572-byte budget
that can also retain 320 bytes of weights on a supported NT backend. This explicit
workspace reservation can change cache admission relative to unaccounted scratch.

## Findings and limits

M=8 K=1024 N=256 cached/declined medians are within about 1% and their process
ranges overlap. There is no general speedup claim. Small M=8 cached cases retain
about 65–104 ns descriptor cost (~8–15%); K=256 N=64 cached cases retain about
172–213 ns (~7–9%). M=1 also has measurable small-case changes, including ~40–62 ns
in strided cached cases and ~70 ns in the smallest strided declined case. Larger
M=1 cases are near 0–1.5% change. The complete ranges below are part of the result.
This refactor improves accounted capacity and removes payload allocations; it
does not establish zero inference overhead. Governed tests prove owner reuse,
cache-hit scratch canaries and zero warm issuer calls; these timings do not
measure the executor's loans. MLAS, GPU, multiworker performance and end-to-end
inference are outside this evidence.

| M | Case | K×N | Parent CPU ns | Head CPU ns | Ratio | Parent CPU range | Head CPU range | Parent/head wall ns |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | scalar_control | 64×1 | 16.3 | 16.5 | 1.014 | 16.1–16.6 | 16.0–24.8 | 16.2/16.4 |
| 1 | relu_control | 1024×1 | 75.7 | 79.1 | 1.045 | 75.3–76.3 | 75.0–106.4 | 75.7/79.0 |
| 1 | nbits_m1_dense_cached | 16×4 | 1101.2 | 1117.0 | 1.014 | 1089.8–1124.8 | 1099.7–1270.7 | 1101.1/1117.0 |
| 1 | nbits_m1_strided_cached | 16×4 | 1146.3 | 1186.8 | 1.035 | 1139.5–1157.2 | 1176.9–1222.4 | 1146.7/1186.9 |
| 1 | nbits_m1_dense_declined | 16×4 | 1546.8 | 1583.2 | 1.024 | 1519.5–1558.0 | 1568.2–1605.3 | 1546.7/1583.2 |
| 1 | nbits_m1_strided_declined | 16×4 | 1615.9 | 1686.1 | 1.043 | 1579.7–1641.1 | 1677.5–1699.5 | 1616.6/1686.0 |
| 1 | nbits_m1_dense_cached | 256×1 | 1100.9 | 1123.4 | 1.020 | 1088.6–1119.2 | 1120.2–1127.2 | 1100.8/1123.4 |
| 1 | nbits_m1_strided_cached | 256×1 | 1143.4 | 1205.2 | 1.054 | 1139.0–1159.5 | 1187.8–1226.6 | 1143.4/1205.1 |
| 1 | nbits_m1_dense_declined | 256×1 | 2493.5 | 2535.2 | 1.017 | 2479.1–2533.3 | 2526.6–2654.5 | 2493.5/2535.1 |
| 1 | nbits_m1_strided_declined | 256×1 | 2758.8 | 2828.6 | 1.025 | 2748.4–2820.3 | 2818.9–2831.4 | 2758.7/2828.6 |
| 1 | nbits_m1_dense_cached | 256×64 | 2260.2 | 2263.3 | 1.001 | 2223.4–2305.3 | 2237.7–2288.9 | 2259.9/2262.6 |
| 1 | nbits_m1_strided_cached | 256×64 | 2306.4 | 2350.4 | 1.019 | 2295.1–2375.0 | 2325.8–2436.5 | 2304.4/2349.8 |
| 1 | nbits_m1_dense_declined | 256×64 | 74267.4 | 74548.2 | 1.004 | 73698.8–74877.0 | 74469.3–74696.7 | 74265.7/74547.7 |
| 1 | nbits_m1_strided_declined | 256×64 | 76780.7 | 77962.1 | 1.015 | 76723.4–77217.2 | 77612.7–78719.3 | 76780.3/77992.3 |
| 1 | nbits_m1_dense_cached | 1024×256 | 21350.0 | 21550.0 | 1.009 | 21300.0–21900.0 | 21300.0–21666.7 | 21339.6/21535.4 |
| 1 | nbits_m1_strided_cached | 1024×256 | 21383.3 | 21450.0 | 1.003 | 21333.3–21733.3 | 21366.7–22133.3 | 21362.5/21444.5 |
| 1 | nbits_m1_dense_declined | 1024×256 | 1152116.7 | 1156916.7 | 1.004 | 1151800.0–1158700.0 | 1154500.0–1180566.7 | 1152111.1/1158179.9 |
| 1 | nbits_m1_strided_declined | 1024×256 | 1196250.0 | 1200450.0 | 1.004 | 1195700.0–1208733.3 | 1198500.0–1206200.0 | 1196237.5/1200402.1 |
| 8 | scalar_control | 64×1 | 16.4 | 16.5 | 1.002 | 16.1–16.8 | 16.4–16.7 | 16.4/16.4 |
| 8 | relu_control | 1024×1 | 76.5 | 76.4 | 0.999 | 75.7–95.3 | 75.7–76.8 | 76.5/76.3 |
| 8 | nbits_m8_dense_cached | 16×4 | 628.2 | 723.1 | 1.151 | 616.9–628.9 | 710.5–731.4 | 628.2/723.2 |
| 8 | nbits_m8_strided_cached | 16×4 | 657.0 | 728.5 | 1.109 | 643.6–661.0 | 719.2–768.9 | 657.1/729.1 |
| 8 | nbits_m8_dense_declined | 16×4 | 1225.0 | 1248.5 | 1.019 | 1221.4–1232.1 | 1230.9–1288.8 | 1225.0/1248.4 |
| 8 | nbits_m8_strided_declined | 16×4 | 1303.8 | 1291.6 | 0.991 | 1299.6–1313.3 | 1282.8–1323.9 | 1303.8/1291.5 |
| 8 | nbits_m8_dense_cached | 256×1 | 777.4 | 881.5 | 1.134 | 773.9–786.2 | 871.2–888.1 | 777.3/881.5 |
| 8 | nbits_m8_strided_cached | 256×1 | 818.0 | 883.1 | 1.080 | 812.9–823.9 | 875.6–898.4 | 817.9/883.1 |
| 8 | nbits_m8_dense_declined | 256×1 | 2507.3 | 2510.8 | 1.001 | 2489.0–2588.3 | 2489.0–2535.3 | 2507.0/2510.7 |
| 8 | nbits_m8_strided_declined | 256×1 | 2764.2 | 2748.2 | 0.994 | 2756.5–2775.5 | 2723.8–2775.7 | 2764.0/2748.0 |
| 8 | nbits_m8_dense_cached | 256×64 | 2434.4 | 2647.5 | 1.088 | 2409.8–2475.4 | 2524.6–2786.9 | 2421.1/2625.0 |
| 8 | nbits_m8_strided_cached | 256×64 | 2409.8 | 2582.0 | 1.071 | 2409.8–2524.6 | 2508.2–2606.6 | 2404.0/2570.7 |
| 8 | nbits_m8_dense_declined | 256×64 | 103508.2 | 103524.6 | 1.000 | 103491.8–104721.3 | 101426.2–105278.7 | 103501.4/103528.7 |
| 8 | nbits_m8_strided_declined | 256×64 | 107114.8 | 105319.7 | 0.983 | 106524.6–108163.9 | 104344.3–108131.1 | 107105.5/105326.2 |
| 8 | nbits_m8_dense_cached | 1024×256 | 28800.0 | 28950.0 | 1.005 | 28600.0–29100.0 | 28200.0–29400.0 | 28698.0/28914.5 |
| 8 | nbits_m8_strided_cached | 1024×256 | 28900.0 | 28750.0 | 0.995 | 28400.0–29100.0 | 28100.0–29100.0 | 28820.8/28704.2 |
| 8 | nbits_m8_dense_declined | 1024×256 | 1641200.0 | 1638000.0 | 0.998 | 1638600.0–1671800.0 | 1637800.0–1663100.0 | 1640870.8/1637939.6 |
| 8 | nbits_m8_strided_declined | 1024×256 | 1697200.0 | 1682400.0 | 0.991 | 1683100.0–1704500.0 | 1681700.0–1689000.0 | 1697854.2/1682375.0 |

## Reproduce

Use `crates/onnx-runtime-ep-cpu/benches/nbits_prefill_workspace_ab.rs` unchanged
in both worktrees, with its harness=false Cargo bench entry. [run_probe.py](run_probe.py)
records exact build commands, environment, process order, capacity and correctness
guards. Set its owned worktree, report, shared target and ORT SDK paths for the
new host, then run it through the cooperating host's stable-lock wrapper. The
wrapper must pass its lock-descriptor transport to child processes. Never remove
or recreate a shared lock file. On Linux use the exact hostlock Cargo invocation
in the EP benches README for one-arm runs; parent/head evidence requires custody
across the complete sequence.

The runner touches watched crate roots in both owned worktrees without changing
bytes, requires a non-fresh CPU artifact and distinct binaries, and checks actual
workspace differences. This prevents cross-worktree Cargo reuse from turning A/B
into the same executable twice. A prior nine-region candidate was simplified;
only the final eight-region candidate's measurements appear here.
