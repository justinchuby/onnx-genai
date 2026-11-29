# Reusing Session input presence on Apple M1 Max

Measured 2026-11-29 on Apple M1 Max (10 cores), macOS 27.0.1, with one requested
Rayon/decode/BLAS thread. Runtime baseline is
`5ef40251779efd7569c02896821b5eee7d081759` (#2907). The candidate changes only
Session input-presence bookkeeping and its regression tests; common benchmark
sources, Cargo.lock, SDK, quota policy, cache, worker and retention settings match.
No GPU, NUMA, pressure, contention or complete model throughput is measured.

## Change and decision

Retain one Executor-owned vector of canonical host ValueIds, populated during
shape binding and sorted once per pass. Required-input and omitted-default
checks reuse it instead of creating temporary HashSets and repeatedly searching
host input names. Default restoration iterates the existing declared defaults,
without materializing omitted lists. Capacity starts from required inputs and
grows with supplied-input peaks; clearing Copy entries does not scan old capacity.
No graph-sized visit map, epoch, threshold, mutex or provider API is added.

Original argument positions preserve duplicate/host-device conflict precedence.
Shape/dtype/default-shape errors still occur at the original binding phase before
source rejection. Both prepare and run refresh presence before default shape
binding; rejected phases clear their logical entries. Caller binding order and
source/default ownership stay unchanged. This collection is metadata, not a
quota grant or execution permission. Other run phases retain their existing
binding lookups and allocations; this is not an allocation-free Session claim.

Adopt the simplification: six input-contract cases resolve reductions, including
both ordered and permuted larger-input cases. One sparse-default case remains
unresolved, as do the existing NBits intervals. No universal no-regression or
model-speedup claim follows from this cohort.

## Results

Times below are CPU microseconds for real owned-input `Session::run` and output
destruction on synthetic input/output-only graphs. Every declared input is also
an output, preventing unused-input elimination; the graphs have no model
arithmetic. `r` is required count, `d` default count, `s` overridden-default count.
The TSV k/n columns hold r/d, not matrix dimensions.

| Case | Baseline CPU µs | Candidate CPU µs | Paired C−B µs | Own-arm spread µs | Attribution |
|---|---:|---:|---:|---:|---|
| r1 / d0 / s0 / ordered | 1.113 | 1.058 | -0.052 | 0.033 | Qualified reduction |
| r8 / d0 / s0 / ordered | 4.936 | 3.885 | -1.037 | 0.190 | Qualified reduction |
| r64 / d0 / s0 / ordered | 62.553 | 27.487 | -35.041 | 2.551 | Qualified reduction |
| r64 / d0 / s0 / permuted | 62.115 | 27.858 | -34.164 | 2.120 | Qualified reduction |
| r1 / d128 / s0 / ordered | 63.018 | 64.268 | +1.175 | 2.228 | Unresolved |
| r1 / d128 / s128 / ordered | 91.514 | 62.522 | -29.270 | 3.181 | Qualified reduction |
| r1 / d128 / s128 / permuted | 92.369 | 62.985 | -29.379 | 4.794 | Qualified reduction |

The sparse-default r1/d128/s0 case moves from 63.018 to 64.268 µs in arm
medians; its +1.175 µs paired effect stays below the 2.228 µs spread. Preserve it
as unresolved, rather than selecting only beneficial cases or adding a special
representation for it. The 64-required cases reduce about 35/34 µs in paired
contrasts, but this is input/output contract overhead, not model execution.

Existing NBits Session totals are 4.004→3.982 µs (16×4) and 5.678→5.606 µs
(256×64); both remain unresolved under the same rules. All nine provider
refine/compute/checkout-only controls also remain unresolved. All 18 intervals
pass the predefined controls, six effects qualify, and no observation is removed.
[Full CPU/wall ranges, contrasts and decisions](analysis.json) retain every
interval, including all negative controls.

## Protocol and provenance

Eight cohort positions use baseline/candidate/candidate/baseline/candidate/
baseline/baseline/candidate, rotations 0/0/1/1/0/0/1/1. Each position launches a
fresh default process and a fresh input-presence process: 16 actual processes,
2200 formal CPU/wall samples. Each interval has eight processes, four per build,
and four adjacent paired contrasts. Tables use medians of process medians;
paired differences are reduced independently, so they need not equal subtraction
of global arm medians. Each case warms at least 200 ms and windows run at least
20 ms, checking time per batch. Smoke rows are diagnostic and excluded.

[The predeclared protocol](protocol.txt) requires scalar before/after and full
process-median ranges within 10%, repeated-mode medians within 5%, all four paired
contrasts sharing a sign, and median effect magnitude exceeding each arm's full
process-median spread. A failed gate marks the case unqualified, not a selected
subset. CPU and wall measurements remain separate; controls do not prove
statistical equivalence or an isolated host.

Builds, smoke and the entire cohort hold the stable cooperating host flock.
Every full output is checked outside timing, along with stable actual manager
and governor charges, workspace owner identities and teardown to zero. Bare
input/output graphs may correctly have no workspace owner; NBits cases still
require nonempty identities. Warm workspace/other-role claims and issuer releases
stay zero. Cached-weight admission also stays zero; declined-weight compute may
still attempt admission. Fixture tensors and general Session metadata are outside
that workspace/derived-weight budget, which is not complete RSS accounting.

Boundary snapshots observe no known foreign build/model CPU activity, while
surviving other processes accumulate 4.58–13.96 CPU seconds across intervals.
This is shared-host evidence with controls, not proof of an idle machine.

## Corrected build identity

The first attempt reused the baseline executable for the candidate despite
rebuilding selected libraries. It is entirely excluded and preserved separately
in [invalid-bench-reuse](invalid-bench-reuse/README.md). This rerun is an
instrument correction, not replacement of unfavourable valid measurements.
The same defect in the earlier layout comparison was explicitly withdrawn in
[#2908](https://github.com/justinchuby/onnx-genai/pull/2908); it supplies no layout
candidate-performance conclusion.

The corrected runner invalidates the benchmark's own tiny checksum, requires
benchmark and four key libraries to report `fresh=false` (newly rebuilt), and
checks manifest/source paths
against the respective worktree. Baseline production/test sources equal the
pinned base; only the common harness differs. It freezes runner, analyzer,
protocol and lock-wrapper hashes as well as runtime/harness source. Those checks
remain active through timing. Executable SHA is rechecked before each run:

- baseline: `39933d95cd09d7c1674a50aedcf7cd8d19dc7122fd54d63a6faa529261f99a36`
- candidate: `e675521a30d04e63dd6616b54f3662833ecc60bea5340d306805d0ce49909800`

Different bytes alone do not establish semantic identity; source/path, rebuild
and correctness evidence are required together. [receipt.json](receipt.json)
marks this completed comparison valid and retains each check's inputs/results.

## Validation and reproduction

[Session validation](validation/session.json) records strict Session all-target
Clippy, 461 unit tests, 11 default-input integration tests and 29 control-flow
tests: 501 passed, zero ignored. Regression coverage includes alias duplicates,
original rejection ordering, peak-capacity→small-input reuse, prepare/run default
shape transitions, errors/retry and 128-default full→sparse→omitted transitions.
[Final benchmark checks](validation/bench-lint.json) include formatting, 125
host-lock tests and strict benchmark Clippy. Both builds pass both release smoke
modes before any formal timing. The superseded queued draft and initial test
must-use lint error are retained separately and are not passing validation.

Each arm contains exact selected source, tracked reconstruction patch, compiler
JSONL, binary SHA and smoke. Apply its tracked patch to the pinned base, then
overlay every file in its source directory, including the candidate's added
input_presence.rs. Binaries are not committed. Adjust owned worktrees, SDK,
output and prerequisite-validation paths in [run_study.py](run_study.py), and run
through [serial_runner.py](serial_runner.py). Do not replace the stable lock file;
forward its live descriptor to children. Only tiny fingerprint checksums were
removed under lock; shared dependency/artifact caches were kept.

Run `python3 analyze.py <artifact-directory>` to regenerate every valid result.
Host snapshots retain every PID, parent and CPU counter, plus the basename
comparisons used by the analyzer; unrelated application names and paths become
opaque labels. Reanalysis after redaction exactly matches all original valid
statistics and decisions. The discarded attempt has no exact original-runner
custody claim because that script was overwritten during repair; its raw/source,
compiler and same-executable identity evidence remain preserved as invalid.

[Rebase validation](validation/rebase.json) confirms all measured Session and
harness source files remain byte-identical after incorporating #2908/#2909/#2910.
The lockfile changes only two server dependency edges, with no package-version
change. Those server/engine changes do not alter the measured standalone Session
source; all timing remains explicitly pinned to the recorded baseline.
