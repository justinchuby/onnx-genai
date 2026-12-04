# Funded expert window comparison harness

The `expert_cost_calibration` release benchmark has a `--scenario funded-window`
mode for comparing two pinned production implementations using the **same
benchmark source and settings**. It measures synchronous whole-Session wall
latency and process CPU. It does not measure GPU kernel time, resident weight
bytes, hard RSS, or generic expert cost coefficients. Historical calibration
results retain their original configuration and scope.

```text
--scenario funded-window --rows 64 --hidden 1024 --intermediate 16
--owner same --route sparse --prime-rows 512 --arm mlx
--warmup 2 --iterations 10 --arena-mib 64
--plugin /absolute/pinned/production.dylib --output /fresh/result.json
```

`--trace /fresh/qualification.json` additionally executes the same sequence on
an independent fresh Session with local Full tracing. Timing Sessions explicitly
use `TraceContext::noop()`. Qualification durations are discarded, and its
resource/fragment observations remain separate from timing samples. No build or
measurement result is implied by this example.

For a separate per-cell native execution witness, use `--qualification-only`
with `--trace /fresh/root-qualification.json`. This skips every timing owner and
runs only the same existing qualification sequence. It requires Root Full trace
and emits `execution_role=qualification_only` with empty `samples` and
`transition_samples`; qualification owner2 records its own real six-bank
manifest and cold setup. Only this mode permits externally supplied
`ONNXRUNTIME_EP_MLX_TRACE` for the private plugin's actual compute/eval evidence.
Ordinary `execution_role=measurement` still refuses that environment variable;
never change it dynamically inside a process. The outer runner must match
owner2 and timed-owner0 bank manifests and check actual MLX compute0 for the
forced-CPU control versus nonzero compute for the MLX cells.

The model form is `serialized_dynamic_routed_node_from_production_fusion`.
During cold fixture construction, the existing production fusion passes lower
the standard fixture to one Routed node; that node is exported with a registered
symbolic token axis. The loaded Session executes this serialized node. This is
not evidence that Session claim matched a fully dynamic standard graph. The
ordinary `--scenario standard` mode retains standard-graph loading and explicitly
labels its alternating clustered/sparse routes; dense is admitted only in the
fixed-route funded-window mode.

Exactly six original packed/scales/zero-point banks remain external initializers.
Cold manifests record their dtype, shape, actual file extent, exact view offset
and length, and separate whole-file and exact-view SHA256 hashes. Paired
comparisons must match both hashes per bank; neither is a physical owner identity. Separate unfused standard oracles are constructed for
measured and prime row counts, using identical bank bytes. They validate TopK
population, finite/nontrivial output, rejection of an all-zero alternative, and
independently distinguishable X variants. In funded-window A/B/A, only X changes;
router values stay fixed for each declared route.

Each timing Session runs:

1. First measured-shape A run, reported separately with lazy work included.
2. Measured-shape clustered A/B/A, then current-route A/B/A, outside warm samples.
3. Optional real same-Session `--prime-rows` run and its independent oracle check.
4. First measured-shape post-prime run, reported separately.
5. At least two complete current-route A/B/A warm-up rounds.
6. Requested trace-off warm A/B/A samples, checking output after each timer ends.

Files, Session load/compile, first run, prime and transition samples have separate
fields. `samples` contains only warm timing; `transition_samples` must not be
combined with it. Numerical comparison, resource snapshots and JSON serialization
occur outside timers. Prime rows change genuine inputs, never arena hints,
manual pool credits or production dispatch policy.

The Host buffer allocator and explicit governed Host workspace pool share the
same manager and real forwarding LedgerGovernor. Benchmark-only issuer
observations record actual range requests and granted bytes. After-run manager
snapshots record live pool AllocationIdentity, physical size and charge. The
Step workspace loan returns to its original pool each Run; there is no
Session-private retained-loan-slot claim. Warm shrink must preserve the live
pool owner and issue no additional workspace request. Native scope capacities
remain the three explicit cold arenas, with no per-expert quota.

Use four predeclared cells with identical fixture bytes and explicit capacities:

| Cell | arm | route | prime rows |
|---|---|---|---:|
| Fresh control | mlx | sparse | 0 |
| Sparse retained | mlx | sparse | 512 |
| Dense retained | mlx | dense | 512 |
| Forced CPU control | cpu | sparse | 512 |

Both arms keep eligible expert1 and the same foreign provider/resources; zero
versus nonzero explicit cost coefficients force the selected placement. They are
not fitted measurements. Full qualification records one decision per active
complete group and checks its row/fragment totals against actual successful
fragment spans. Interpret the observed histogram, not `ceil(rows/tile)` or a
requested-capacity estimate. Expected batch changes are geometry-specific and
must be confirmed before attributing a comparison.

An outer comparison runner must pin baseline/candidate source and executable
hashes, the identical harness patch, canonical MLX/SDK images, commands and bank
manifests. It holds the original cooperating host lock across each full cohort,
uses independent interleaved A/B cohorts with planned A/A and B/B repeats, and
keeps all raw samples and incomplete receipts. Keep the existing disk floor,
growth and archive guards; a guard stop is an incomplete cohort, not a pass.
Report same-arm drift and unaffected Fresh behavior alongside any sparse result;
no speedup follows merely from fewer foreign calls.
