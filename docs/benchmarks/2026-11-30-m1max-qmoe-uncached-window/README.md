# Uncached QMoE serial allowance window — Apple M1 Max

On this small native CPU Session workload, four routed expert groups showed a
resolved reduction under the predeclared rules: the median paired CPU contrast
was **−0.521 µs per Run**, approximately **2.5%** of the baseline arm median.
All four paired CPU contrasts were negative (−0.661 to −0.361 µs); the largest
same-arm repeat spread was 0.393 µs. Wall-clock direction also resolved. The
single-expert non-window control was unresolved, not proof of zero overhead.
The independent same-binary A/A cohort resolved no difference for either case
or clock. This is a fixture-scoped result, not full-model throughput, CUDA
performance, or an isolated measurement of quota/Mutex cost.

## Observations

Times below are µs per actual `Session::run` plus output drop. Each arm median
is the median of four fresh-process summaries; each process summarizes five
samples with two target repetitions. The paired contrast is the median of four
candidate-minus-baseline pairs, so it need not equal the difference of the arm
medians. No sample or process was excluded or replaced.

| Expert groups | Clock | Baseline arm median | Candidate arm median | Paired contrast | Max repeat spread | Interpretation |
|---|---|---:|---:|---:|---:|---|
| 1 | cpu | 12.174 | 12.225 | +0.083 | 0.180 | unresolved |
| 1 | wall | 12.174 | 12.225 | +0.083 | 0.180 | unresolved |
| 4 | cpu | 21.211 | 20.677 | -0.521 | 0.393 | reduction |
| 4 | wall | 21.211 | 20.677 | -0.520 | 0.391 | reduction |

The null used the exact baseline binary under both statistical arm labels.
All null and comparison scalar, same-arm repetition and process CPU/wall
efficiency gates passed. For the four-group CPU null, the paired contrast was
−0.046 µs, with mixed pair signs and a 0.325-µs repeat spread; it was unresolved.
The one-group comparison contrast was +0.083 µs versus 0.180 µs repeat spread,
with mixed pair signs; it was also unresolved. This does not bound every possible
single-group regression or establish identical code generation.

## Source, workload and ownership

- Machine: Apple M1 Max, ten physical/logical cores, 32 GiB RAM. One requested
  CPU/Rayon/BLAS thread; macOS core placement was not pinned.
- Baseline production source: `da9fbb42a20e608d2c8dad7056e320773b1c03a1`.
  Baseline build: `ebc118453b8dff536e7402c3e8972c505ff48056`.
- Candidate production source: `9eaab5782a0f84da1ae9c301a70a361c59bb1840`.
  Candidate build: `274f39478ae79152994f16337db5a5e0772e8b3d`.
- Both builds use the exact same benchmark driver/module/README, fixture and
  lockfile. Their runtime difference is the uncached serial QMoE payload window;
  the other tree differences are a test expectation and architecture prose.
- The checked-in four-token/four-expert fixture has hidden/intermediate width 16,
  int4/block16 and identity activation. Inputs/routes are fixed: the one-group
  case routes all four tokens to one expert; the four-group case routes one token
  to each expert. TSV k/n mean actual selected groups/tokens, not ONNX top-k.
- Formal mode is `--qmoe-source=inline`, `ONNX_GENAI_WEIGHT_OFFLOAD=0`, prefetch 0,
  zero expert/dense retention. The same fixture bytes become immutable inline
  banks outside timing. This path does not produce mmap/offload metrics.
- Timing uses only the real `LedgerGovernor`, one private Host authority for
  workspace and derived weights. The discovered physical workspace plus one
  complete 2,048-byte expert payload defines headroom. This is not whole-process
  RSS or a budget for every ordinary tensor allocation.
- Source loading/conversion, provider/authority/Session construction, arithmetic
  reference and at least 200 ms warmup are outside timing. The resident reference
  uses the same arithmetic/storage path for inline mode and is not an independent
  numerical oracle. Output bits are also identical across builds and every
  formal process; separate numerical tests cover the kernel change.
- Physical owner IDs and ledger/process-manager charges remain stable after
  warmup, and observed charges return to zero at teardown. These checks are
  outside clocks. No observer governor or callback counter runs inside timing.
- The change reuses both the grant and decoded backing. The observed difference
  cannot be assigned solely to issuer calls, allocator work, Arc work or Mutex
  cost. Behavior tests separately show 16→8 claims/returns over four two-step,
  two-expert Loop/Scan Runs. The window retains one successful allowance between
  serial groups until the invocation ends; it does not retain experts across Runs.

## Qualification and shared-host limits

The [frozen protocol](reproduce/nxrt-transient-expert-window-timing-plan.txt)
precedes the data. One whole shared host-lock interval covered both Release
builds, smoke, A/A and A/B. The runner verified the live FD/path inode against
the current lock generation and recorded it. It did not use a private lock or
restore a historical lock file. Compiler artifacts for API/CPU/Session/governor
and the benchmark were fresh, with the expected source origins; executable and
SDK digests, runtime bytes, Git refs and configuration hashes were rechecked.

Each cohort used sixteen fresh processes in B C C B C B B C order, reversing
expert-case order within adjacent pairs. The null and A/B each contain 320 TSV
sample rows (640 total), including scalar brackets. Each process has five samples,
two same-arm target repetitions/sample, fixed batches and >=20ms windows.
A direction resolves only when scalar gates (10%), repeat gates (5%) and process
CPU/wall efficiency [0.9,1.1] pass, all four paired signs agree, and the absolute
median contrast exceeds maximal within-arm repeat spread. A failed or resolved
nonzero null would veto the matching A/B interpretation. Six synthetic analyzer
controls verify null, both directions, repetition noise, efficiency failure and
invalid provenance. The single-group path control did not resolve a change.

[Boundary CPU observations](host-analysis.json) found no positive CPU delta for
known foreign compiler/model processes, and 5.16 CPU-seconds for other observed
processes across the 32 windows. These are descriptive observations, not a
post-hoc exclusion gate. Processes absent at either boundary are invisible;
CPU efficiency and the controls cannot prove absent external/core/cache
competition. No claim of an isolated host is made.

## Evidence and reproduction

- [Study manifest and source/build/configuration digests](receipt.json)
- [Same-binary null analysis](null/analysis.json)
- [A/B analysis](comparison/analysis.json)
- [Verified raw-file archive](archive-verification.json)
- [Four mmap/inline × one/four-group harness smoke cases](harness-smoke/receipt.json)
  are validation only, not timing evidence.

All 32 raw stdout/stderr and before/after host snapshots are retained under
`null/` and `comparison/`. Source snapshots are under each build arm's `source/`;
compiler JSON/stderr and smoke oracles are retained. Copied executables are
omitted from Git; their digests are preserved. Shared Cargo targets, models and
SDKs were not removed.

To reconstruct the two source trees, check out the production refs above and
apply [the identical harness patch](reproduce/identical-harness.patch) to each.
The patch changes only the driver, module and README. Alternatively use the
recorded build refs where available. Compare the archived source hashes and
lockfile before building. The archived runner has original absolute paths/refs;
adapt those to the reconstructed clean trees, an available matching SDK and a
fresh cohort directory, recording new configuration digests. Hold the actual
shared host lock for the entire new study; never recreate it from archived
metadata. The analyzer takes `null/` or `comparison/`, not the aggregate root.
Keep all qualification failures and do not rerun based on the sign of a result.

The scope remains a small CPU Session boundary. It does not establish model
memory/RSS savings, behavior under concurrent admission to the same authority,
all group/shape sizes, or future GroupedMatMul performance.
