# M1 Max bounded-domain Softmax candidate — default-build screening

Candidate remains **unadopted**. Resolved wide-domain fallback regressions block unconditional adoption.

The hypothesis adds NaN-propagating minima during the existing maximum scan. Finite extrema with maximum−minimum <=87 prove every vector argument after subtraction is in [-87,0]. The candidate then omits unreachable NaN/underflow repairs while keeping coefficients, range reduction, FMA and summation order. Wider/nonfinite rows use the general exp body after the same scan. No public API, allocation, retained payload, quota or scheduling policy is added.

Apple M1 Max, 10 logical CPUs, 32 GiB, Darwin 27; exact hardware/toolchain and requested environment are in receipt.json. Native CPU default-feature test executable, no MLAS feature or CUDA. All processes request one task/Rayon/BLAS thread and assert actual task width1. These are direct row entry points in a test binary, not a plugin/model benchmark.

| Shape | Input span | Native CPU s | Candidate CPU s | Paired candidate − native s | Result |
|---|---:|---:|---:|---:|---|
| 1x4 | 16 | 0.223000 | 0.223263 | +0.000265 | unresolved |
| 1x4 | 160 | 0.222897 | 0.223493 | +0.002874 | unresolved |
| 1x8 | 16 | 0.141575 | 0.126733 | -0.014846 | reduction |
| 1x8 | 160 | 0.143080 | 0.146136 | +0.004044 | unresolved |
| 1x16 | 16 | 0.090497 | 0.077515 | -0.012982 | reduction |
| 1x16 | 160 | 0.091877 | 0.099821 | +0.007420 | increase |
| 1x257 | 16 | 0.062775 | 0.044150 | -0.018541 | reduction |
| 1x257 | 160 | 0.062821 | 0.063391 | +0.000531 | unresolved |
| 32x1024 | 16 | 0.058636 | 0.040263 | -0.018380 | reduction |
| 32x1024 | 160 | 0.058498 | 0.058853 | +0.000355 | increase |
| 128x4099 | 16 | 0.067227 | 0.048135 | -0.019126 | unqualified |
| 128x4099 | 160 | 0.068808 | 0.068271 | -0.000537 | unresolved |

The default implementation is retained. Four narrow-range cells resolve reductions, but wide-range 1x16 and 32x1024 resolve increases (paired complete-process CPU contrasts +0.007420 s and +0.000355 s). Those regressions fail the predeclared adoption rule. The 128x4099 narrow cell has setup fraction 25.41%, exceeding the fixed 25% limit, so it is unqualified despite its observed sign. All data remain; no threshold was relaxed and no timing cohort was rerun. This is an arithmetic/dispatch tradeoff finding, not MLAS absorption or parity. The comparison includes the complete candidate: minimum scan, row dispatch and generic finish-loop extraction. It does not isolate which component causes a gain or regression.

The numbers are **whole-process terminal user+system CPU**, measured by parent wait4, including allocation, warmup, reference/f64 validation, repeated work and output checks. They are not divided by calls and presented as kernel latency. RSS values in analysis.json are absolute process high-water marks (Darwin bytes), not inferred memory savings. Unqualified cells establish no change; unresolved does not establish zero overhead.

Each of 12 cells has three repetitions, three arms (native, candidate, exact native duplicate) and setup/normal/double work:324 formal processes, plus 36 smoke processes. Normal work is floor(67108864/(rows*columns)) calls. The fixed protocol, every observation, gzip-compressed boundary snapshots and complete stdout/stderr are retained byte-for-byte inside `processes.tar.gz`; `processes-manifest.json` hashes every member. No samples were removed or rerun for sign/noise. Input span160 blocks bounded proof on all vectorized rows; span16 permits it. The four-element scalar control shares its original scalar route.

Controls require every CPU physical bound, per-repetition native A/A within 5%, setup median <=25% of normal CPU and setup-adjusted dose response in[1.7,2.3] for native/candidate. A resolved change additionally requires all three paired contrasts sharing sign and median effect exceeding the largest native A/A absolute contrast. Analysis retains all control values, pair ranges and raw arm ranges. Setup subtraction is used only for the dose check; effect estimates use complete-process CPU. Synthetic known reduction/zero/increase and impossible-CPU controls exercise the analyzer.

Candidate and native outputs match full bits in every process, with an additional f64 error bound 1e-6. Their production coefficient/math origin is shared; f64 validation independently bounds error. Sampled exp proof checked over 3M inputs; complete-row tests covered tails, exact alias/disjoint output, nonfinite values and gradual underflow at every position through 65. These are scoped tests, not exhaustive full-model numerical validation. Test-only per-row counters remain matched between native arms; their cost is included.

Base commit `625243265014d50a1cfa9a151aafa0bd5429353a`. The measured candidate tree added only a cfg(test) module declaration and its new test module. Both were removed after the screening; their exact bytes remain archived for reproduction. Production dispatch is unchanged. The test executable and API library require fresh=false with exact manifest/source origins. Binary SHA-256 `2b93529a311a1931b6ef725cac06e86cd2954b5117e1e649c619a829bda222a4`; hash is checked before each child. Source snapshots and source/configuration hashes are preserved.

Shared cooperating flock covers build and the complete sweep. Surviving processes outside each measured child (including coordinator) consumed 0.00–0.71 CPU seconds per interval. Named-process observations are in host-analysis.json. Boundaries cannot exclude transient foreign work; no affinity or isolation claim.

Reproduce from the pinned base in a worktree at the host-specific path in reproduce/nxrt-softmax-bounded-study.py. Extract `processes.tar.gz` into this archive directory to inspect the raw records. Apply reconstruct.patch and copy the new softmax_neon_bounded_tests.rs from source/ into its crate path. Restore the archived protocol/analyzer/wrapper to their named /tmp paths and use a new empty output directory. Adapt SDK path and cooperating lock inode explicitly on another host, recording new configuration hashes. Run the study via the shared-lock wrapper, then invoke the analyzer against the result folder. The launcher and earlier validation scripts are supporting receipts; the study runner itself is the reproduction entry. Do not rerun to improve signs or controls.
