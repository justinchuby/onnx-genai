# Affine weight reuse inside existing mixed-MoE tiles

Do not adopt this unconditional candidate. The complete cohort does not support attribution/adoption: one unchanged minimum-loan control fails A/A, two reached cells fail repetition/A/A checks, and three other reached cells satisfy the predeclared cell-local CPU-increase checks. Five cells satisfy local reduction checks. All signs and all failures remain recorded; no observation was rerun for noise or sign. Production code is restored to the pinned baseline.

The candidate changes only existing affine `dot_many` calls in mixed selected-logits MoE tiles. It shares rounded UINT4 weights through the existing 256-float decoder scratch; singleton dots, grouping policy, operation workspace and quota protocol stay unchanged. Fixed-size chunks may cross affine block boundaries; absolute nibble columns and increasing-K multiply/add order are preserved. No new affine-only or Softmax-first grouping is enabled.

## Scope and method

Apple M1 Max (10 physical/logical CPUs), Darwin ARM64, Rust 1.98.0, release opt-level 3, default native CPU build, Rayon/BLAS thread limits 1. No CPU affinity or per-core foreign-time counter was available. The cooperating Darwin flock (inode 350964014) covers the whole 192-process sweep; host process/load snapshots accompany each child. This is not an isolated-host claim.

Each of 16 cells has three repetitions of four interleaved process arms: two intentionally identical baseline binaries for A/A, plus baseline/candidate for A/B. These are **two separately verified executables**, not same-binary implementation switching. Both test-executable artifact rows are `fresh=false` at the correct manifest/source origin. Exact binary SHAs, source snapshots, common harness patch, candidate patch and build records are retained.

The primary measure is complete-process CPU per kernel call, including fixture/setup/warmup. The inner synchronous window brackets `execute_with_workspace`: metadata checks, full binding, computation and publication. It excludes external live refinement, provider checkout/return and Session/model execution. This comparison cannot establish quota overhead, model token throughput, peak RSS, MLAS parity or family graduation.

Thirty-two retained calibration processes check cross-build output digests and loan geometry and select shared iteration counts from baseline-only timings before formal data. Two additional builder smokes are also retained. Formal qualification requires process CPU/wall and inner wall/process CPU in [0.9,1.1], A/A within 3%, every arm's range/median within 5%, and a contrast above both 2% and its own A/A/spread floor. All six unchanged controls must qualify as unresolved and stay within 3%; that cohort-level condition failed. Cell-local labels below must not be promoted to a validated whole-cohort performance claim.

All cases use 3 experts, affine block 16, Q8_0 for the packed peer and equal runtime hidden/intermediate widths. Repeated cells use top-k 2; distinct-expert controls use top-k 1. Preferred-loan cases use the existing bounded tile layout. Minimum-only cases provably cannot select a tile (`TilePlan::fit` refuses available <= baseline). Inputs/weights are small resident fixtures; no large-model bandwidth conclusion follows.

## Retained results

CPU values are median [min,max] microseconds per call, n=3 per displayed arm, with fixture/setup amortized. Ratios and labels use the frozen analyzer's ratio of medians, not a paired-median estimator. Unqualified cells remain visible and have no performance interpretation.

| Cell | Fixture | Baseline CPU us | Candidate CPU us | Cell-local classification |
|---|---|---:|---:|---|
| 0 | affine first / 2 rows / 128 | 153.89 [153.56,153.94] | 249.79 [248.38,249.88] | increase |
| 1 | affine first / 4 rows / 128 | 276.34 [274.10,277.62] | 329.89 [329.62,330.66] | increase |
| 2 | affine first / 8 rows / 128 | 531.50 [528.26,553.08] | 492.10 [487.28,517.50] | unqualified (A/A, same-arm-spread) |
| 3 | affine down / 2 rows / 128 | 131.47 [128.25,132.75] | 174.62 [174.56,176.35] | unqualified (same-arm-spread) |
| 4 | affine down / 4 rows / 128 | 215.65 [214.95,217.47] | 238.23 [237.90,246.13] | increase |
| 5 | affine down / 8 rows / 128 | 410.97 [409.39,419.93] | 382.33 [381.87,382.75] | reduction |
| 6 | affine first / 8 rows / 512 | 9782.73 [9773.51,9788.04] | 9261.33 [9257.07,9361.51] | reduction |
| 7 | affine down / 8 rows / 512 | 7183.90 [7183.23,7187.30] | 6882.75 [6876.36,6934.79] | reduction |
| 8 | strided affine first / 8 rows / 128 | 562.93 [560.60,564.38] | 491.58 [487.83,492.34] | reduction |
| 9 | strided affine down / 8 rows / 128 | 430.41 [426.65,439.66] | 386.11 [385.59,399.21] | reduction |
| 10 | packed/packed control | 261.15 [259.79,262.49] | 260.21 [259.77,263.42] | unresolved |
| 11 | singleton control | 84.20 [84.01,84.55] | 83.60 [83.33,83.78] | unresolved |
| 12 | unique-expert first control | 123.71 [122.47,124.62] | 123.34 [122.33,125.51] | unresolved |
| 13 | unique-expert down control | 107.76 [107.76,107.89] | 108.12 [107.84,110.40] | unresolved |
| 14 | minimum first control | 598.69 [597.73,601.21] | 601.20 [596.22,602.43] | unqualified (A/A) |
| 15 | minimum down control | 535.07 [533.56,535.25] | 534.91 [534.00,535.13] | unresolved |

The candidate adds stack stores/loads and changes input traversal while avoiding repeated affine decoding. This study does not isolate their individual costs. Small groups cannot be assumed to amortize the added work; an independently designed scheduling/representation change would require its own frozen cohort. No rescue threshold is shipped from these data.

## Correctness and replay

Five affine-bank tests pass, including an independent raw-code/scale/zero scalar oracle across zero depth, odd block 5, 256 boundaries, blocks wider than the scratch, negative strides, unaligned storage, optional zeros, non-dyadic scales, nonfinites and output/scratch canaries. Routed-MoE passes 28 tests (two opt-in profilers intentionally ignored); Session passes 22, including dynamic and real control-flow cases. Strict CPU all-target checks with/without the MLAS reference and x86 cross-compilation pass. No x86 or CUDA execution occurred. Full-model generation/token-ID and family timing gates were not run because this candidate is rejected before adoption.

`evidence.tar.gz` preserves every formal/calibration log and row, both builder smokes, configuration, source snapshots and validation logs. Its member manifest verifies all bytes. Executable bytes are not committed; artifact records retain their hashes and rebuild provenance. `replay.py` verifies/extracts the archive and runs the **unchanged frozen analyzer** using an explicit virtual namespace for original absolute read paths; its only output goes to a temporary file and must exactly match `analysis.json`.

```sh
python3 docs/benchmarks/2026-12-01-m1-affine-route-decoding/replay.py
```

The archived sources/patches target production commit `b7b659ee658b40f38a020758c3e82b7e15e09b88`. Host SDK paths, lock inode and compiler are recorded conditions, not portable defaults. Rebuilding on another host or changing a runner requires a newly frozen cohort; it must not replace this rejection. The analyzer apparatus also passes eight synthetic acceptance/refusal checks for missing observations, wrong artifacts/digests, corrupt logs, A/A failures, moved controls and efficiency failures.
