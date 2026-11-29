# Workspace layout identity shortcuts: unresolved on Apple M1 Max

Measured 2026-11-29 on Apple M1 Max (10 cores), macOS 27.0.1, one requested
Rayon/decode/BLAS thread. Both builds use runtime baseline
`b15e4a907321186b9f73342b71c339b786268f68` (#2906), the same Cargo.lock and the
same benchmark source. No real model, GPU, NUMA, concurrent owner or pressure
workload is measured.

## Decision

Withdraw the two constructor shortcuts. All 14 intervals pass the predefined
controls, but none resolves an attributable effect. The production constructor
keeps its standard `Layout::extend` loop. Retain the boundary differential tests
and separate `--layout-only` mechanism probe for future work. Correctness of the
candidate does not establish a performance benefit worth adding branches.

## Results

Values are CPU nanoseconds per call. Each arm is the median of four process
medians. Paired differences are candidate minus baseline within each adjacent
process pair, then reduced to their median; they need not equal subtraction of
the two global arm medians. Spread is the larger build's full process-median
range. Every row below is **unresolved**, including checkout-only negative
controls. Complete CPU/wall arm ranges, all four contrasts and control decisions
are in [analysis.json](analysis.json).

| Interval | Baseline CPU ns | Candidate CPU ns | Paired difference ns | Own-arm spread ns |
|---|---:|---:|---:|---:|
| dense preborrow compute 16×4 | 1067.16 | 1082.59 | +13.74 | 55.27 |
| dense loan compute 16×4 | 1100.39 | 1123.88 | +22.69 | 70.08 |
| dense loan only 16×4 | 37.07 | 37.26 | +0.21 | 1.17 |
| dense preborrow compute 256×64 | 2227.87 | 2230.99 | -2.56 | 69.21 |
| dense loan compute 256×64 | 2272.64 | 2299.64 | +19.52 | 83.21 |
| dense loan only 256×64 | 37.18 | 37.30 | +0.11 | 0.74 |
| strided declined preborrow compute 256×64 | 76729.00 | 76647.28 | -81.71 | 750.00 |
| strided declined loan compute 256×64 | 76907.53 | 76694.93 | -223.36 | 697.23 |
| strided declined loan only 256×64 | 37.23 | 37.22 | -0.06 | 0.23 |
| session run and output drop 16×4 | 4042.00 | 4003.15 | -37.50 | 172.03 |
| session run and output drop 256×64 | 5637.38 | 5654.00 | +16.62 | 111.75 |
| layout sparse | 11.65 | 11.63 | -0.03 | 0.39 |
| layout all nonempty | 11.54 | 11.72 | +0.03 | 0.42 |
| layout mixed alignment | 11.58 | 11.58 | +0.07 | 0.39 |

For layout-only TSVs, `k` is the case index (0/1/2) and `n` the region count
(8), rather than matrix dimensions. The three local constructor values (about
11.5–11.7 ns) include black-boxed
input/output arrays and copies. They are not pure `extend` instruction costs.
The real provider windows include live refinement and compute; Session windows
include ordinary owned-input `run` and output destruction. These measurements
neither prove equivalence nor establish zero overhead or model throughput.

## Candidate and safety checks

The archived candidate adds only two identity cases:

- An empty prefix whose alignment is no greater than the new region can be
  replaced by that region with offset zero.
- A zero-sized new region can retain the prefix only if it adds no alignment
  and the existing size is already aligned to the region. Otherwise even an
  empty region may add padding and must use standard checked extension.

Both builds retain all other standard overflow/error handling. The final
production implementation adopts neither shortcut. The exact unadopted source
is preserved in [candidate/source](candidate/source/crates/onnx-runtime-ep-api/src/workspace.rs)
and [candidate/reconstruct.patch](candidate/reconstruct.patch).

Two differential tests cover 13,933 sequences: all offsets, regions and final
layout on success, and the first failed region on overflow. They include empty,
single, triple and eight-region banks; mixed alignment and empty-segment padding;
a high-alignment empty prefix; every position of the sole payload; and layouts
near isize::MAX. Candidate validation executed six layout tests and strict API
Clippy, then the full CPU unit suite (2419 passed, 26 existing ignored), strict
benchmark Clippy, formatting and 125 host-lock conformance tests. Both builds'
default and layout smoke modes passed before formal timing. Final retained-source
validation is recorded [separately](validation/final.json) after withdrawing the
production candidate: all 143 API tests, 125 host-lock tests, strict API and
benchmark Clippy, and formatting pass. [Final source hashes](validation/final-source.json)
confirm the production workspace prefix is byte-identical to the measured base.

## Protocol and limits

The [predeclared protocol](protocol.txt) and matching benchmark README were
frozen before measurement. Eight cohort positions use baseline/candidate/
candidate/baseline/candidate/baseline/baseline/candidate with rotations
0/0/1/1/0/0/1/1. Each position launches one fresh default-protocol process and one
fresh layout-only process: 16 actual processes total. **Each interval has eight
processes and four paired contrasts**, not eight pairs. Preserve all 1,560 formal
CPU/wall observations; smoke output is excluded. Timed windows run batches for at least
20 ms, with at least 200 ms warmup per case.

Scalar medians before/after and across process medians must remain within 10%;
repeated mode medians within 5% where duplicate windows exist. Attribution also
requires all four contrasts to share a sign and their median magnitude to exceed
both builds' own process-median spread. All control decisions pass; all effect
attributions fail. No sample or process was removed, and no favourable rerun was
substituted. Passing controls establish only these checks, not strict isolation.

Builds, smoke and the whole cohort held the stable shared-host flock. All numeric,
owner identity, exact charge and teardown guards remain active. Warm workspace
claims, other-role claims and issuer releases stay zero; declined-weight compute
may still attempt derived-weight admission. Known foreign build/model CPU
activity was not observed at process boundaries. Other processes accumulated
0.57–10.85 CPU seconds across the observed intervals, so this is shared-host
controlled evidence, not an idle-host claim.

## Reproduction and custody

The [receipt](receipt.json) retains base, source fingerprints, frozen patches,
compiler/SDK identities, builds, smoke statuses and every timed process. Each
build directory contains its exact source, reconstruction patch, compiler JSONL,
binary SHA and smoke outputs. Apply its patch to the pinned base; the candidate
is intentionally not the final production code. Use identical harness sources
for both builds. No executable binary is committed.

Adjust owned worktree, target, SDK, output and prerequisite-validation paths in
[run_study.py](run_study.py) for the host, then invoke through
[serial_runner.py](serial_runner.py). Do not replace the cooperating lock file;
forward its live descriptor to children. Only tiny selected workspace library
fingerprint checksums were invalidated under lock to prevent cross-worktree
freshness reuse; shared artifacts and dependencies were retained. Both builds
assert fresh API/CPU/Session/governor libraries before copying the executable.

Run `python3 analyze.py <artifact-directory>` to regenerate every decision.
Host snapshots retain every PID, parent, CPU counter and executable-equivalence
group, while unrelated application names and paths are replaced with opaque
labels. Reanalysis of redacted snapshots exactly matches the original analysis.
[Validation receipts](validation/integration.json) retain actual commands and
outputs. CPU and wall observations remain separate throughout.
