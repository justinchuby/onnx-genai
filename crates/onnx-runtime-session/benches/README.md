# Governed Session workspace measurements

Hold the shared host lock across compilation, warmup and measurement:

```bash
scripts/hostlock.sh run --owner session-workspace-loan --reason "same-owner workspace checkout and Session run measurement" -- \
  cargo bench -p onnx-runtime-session --bench workspace_loan
```

The harness compares live refinement plus compute with an owner checked out
before timing against live refinement, checkout, compute and successful return
inside timing. Both use the same kernel, governor, physical owner, tensor origins
and constant proofs. Control owners are returned before loan windows begin.
A third interval measures checkout/return alone. Complete numerical checks,
owner identity, exact charges and issuer counters are checked outside timing.
Declined weights may still attempt admission; their counters are separate from
workspace claims. All owners and charges must settle to zero at teardown.

Separate single-node Session cases time `run` and output destruction. They
include graph binding, output allocation and executor work. Their difference
from the provider probe must not be attributed entirely to borrowing. The CPU
currently returns Step backing through the provider each run; its Host pool
retains the original physical owner and funded charge between runs.

Use one Rayon/decode/BLAS thread for the initial probe. The harness sets the
decode budget to one; the invoking runner must also constrain Rayon and BLAS.
Formal cases prewarm for at least 200 ms. Timed windows run batches until at
least 20 ms, with one clock check per batch. Independent scalar controls bracket
each case's windows. `--rotation=0` and `--rotation=1` alternate ABBA/BAAB windows. `--smoke` uses tiny
iteration counts for checking invariants and supplies no performance evidence.
Unix builds report process CPU and wall time; other platforms report CPU time
as unavailable. Formal evidence must retain every sample, controls and host
activity snapshots and distinguish within-arm spread from a measured effect.

For the first formal study, use eight processes with rotations
0/1/1/0/1/0/0/1. Preserve all processes and samples. Percentage attribution for a
case requires every process's scalar before/after medians within 10%, the full
range of scalar process medians within 10%, and each process's two preborrow
repetition medians within 5%. Compare the observed effect with both arms' own
spread as well; a smaller effect remains unresolved. A failing control marks the
whole case unqualified rather than selecting favourable processes. Record host
process CPU snapshots outside each process and reject an isolation claim if
foreign benchmark/build activity is observed. Report CPU and wall separately;
this protocol does not turn provider-loop differences into Session overhead.

`--session-policy` runs a second diagnostic protocol using the same owned-input
Session for both policies. Pinned is the retained-lane control; returned is the
ordinary CPU release policy. The setter and one successful settling run are
outside timing. Both arms include `run` and output drop, with exact owner,
charge, output and warm-issuer checks. Unpin and run once before final teardown.
No scoped `run_host_inputs` path is used. This comparison includes all related
release-boundary bookkeeping; it is not a pure Mutex or quota-callback timer.
Pinned backing is unavailable to idle pressure reclamation, so this experiment
is not a recommendation to pin workspaces by default.

Predeclared policy-study rules: use eight processes with the same rotation
sequence and five ABBA/BAAB samples per case. Preserve all samples. Apply the
same 10% scalar gates and 5% repeat-median gates to both policy arms. Compute each
sample's returned-minus-pinned mean, then each process's median paired contrast.
Report the full process-contrast range; attribute a policy difference only when
all process contrasts have the same sign and its median magnitude exceeds the
largest process median absolute A/A or B/B repeat difference. Keep the raw arm
ranges alongside paired results. Source/identity/counter and host-activity checks
remain mandatory, with no selection of favourable processes.

`--layout-only` is a separate constructor mechanism probe: sparse, all-nonempty,
and mixed-alignment eight-region banks. It checks size/alignment against the
standard `Layout::extend` fold, warms each case, then times two repetitions per
sample with scalar controls before/after. It includes black-boxed input/output
copies and is not provider or Session latency. `--smoke --layout-only` checks
all three cases without supplying performance evidence. In this mode the TSV
`k` column is the case index (0/1/2) and `n` is the region count (8), rather than
matrix dimensions.

For a two-build layout candidate study, freeze identical harness sources and
runtime base; vary only the constructor candidate. Hold the shared host lock
across both builds, smoke and the entire cohort. Run eight cohort positions in the
predeclared order baseline/candidate/candidate/baseline/candidate/baseline/
baseline/candidate, with rotations 0/0/1/1/0/0/1/1 so rotation is balanced
within each build and matched within each adjacent pair. Each position launches
one fresh default-protocol process and one fresh layout-only process (16 actual
processes total, four per build for each protocol).
Retain every sample and before/after host CPU snapshot. Require scalar control
medians within 10% before/after and across processes; each repeated arm's process
median ratio must be within 5%. Compare per-process medians for each named
interval, pairing adjacent baseline/candidate processes. Attribute a change only
if all four paired contrasts agree in sign and the median effect exceeds both
builds' own full process-median spreads. Report failing controls as unqualified
and smaller effects as unresolved. A local constructor win alone does not justify
adopting a production change; inspect the real provider/Session results and the
all-nonempty counterexample as well. No quota, retention, worker width or cache
configuration changes belong in this comparison.

`--input-presence` measures real Session `run` and output drop for seven synthetic
input/output-only cases: 1/8/64 required inputs; one required plus 128 defaults
with either none or all defaults overridden. The 64-required and 129-supplied
cases also run a fixed permuted input order. Every declared input is an output,
so none can be eliminated as unused. These isolate binding/validation/collection;
they are not decoder or model throughput. The TSV `k`/`n` columns hold required
and default counts; the case label also records the override count. They check
all outputs, stable manager/issuer charges and workspace identities (which may
honestly be empty), zero warm issuer changes and zero teardown balance. Fixture
tensors and general Session metadata are outside the workspace/derived-weight
budget. Repeated run windows are bracketed by scalar controls. Existing NBits
Session cases still require nonempty workspace identities.

For an input-presence implementation comparison, use the same eight-position
baseline/candidate order and balanced rotations specified above, running one
fresh default process and one fresh input-presence process per position. Freeze
identical harness sources before either build; vary only Session's input-presence
implementation. Each case uses five samples and two run repetitions. Apply the
same predeclared 10% scalar, 5% repetition and own-arm-spread/sign attribution
rules. Preserve every observation, source identity and before/after host snapshot.
No allocator/retention/worker/cache policy changes belong in this cohort.

`--qmoe-transient=1` and `--qmoe-transient=4` time a real QMoE Session
from the checked-in four-token/four-expert fixture. Also explicitly select
`--qmoe-source=mmap` with `ONNX_GENAI_WEIGHT_OFFLOAD=1`, or
`--qmoe-source=inline` with `ONNX_GENAI_WEIGHT_OFFLOAD=0`. Both require
`ONNX_GENAI_WEIGHT_OFFLOAD_PREFETCH=0`. Inline mode converts the same fixture
bytes into immutable inline banks before constructing the timed session; it
exercises the uncached transient path rather than mmap offload bookkeeping.
The first expert case selects one group (non-window control); the second selects
four. TSV k/n mean selected experts/tokens. Timed labels distinguish
`qmoe_serial_run_and_output_drop` (mmap) from
`qmoe_inline_run_and_output_drop` (inline); the case contract also records source.
Each invocation includes Session run, decoding, computation and output drop.
Mapping, source conversion, immutable inputs, authority creation and warmup are
outside timing. A resident run with unlimited headroom provides reference bits;
in inline mode this is the same storage/arithmetic path, not an independent
arithmetic oracle. Emitted output bits must also agree across implementation builds.

The timed governor is the production LedgerGovernor, without observer atomics.
The pool's discovered retained physical workspace is funded alongside exactly
one complete 2,048-byte expert payload. Constant source/shape and stable pool
owners/charges are checked outside timing. Mmap mode additionally checks route
counts, source traffic, zero retained cache and the single-payload residency
bound. Inline mode instead rejects any change to offload traffic/cache/residency
bookkeeping (excluding independent OS process counters). These metrics do not
observe every inline payload: source eligibility and callback counts require
separate behavior tests. Teardown must return all observed charges.

For a quick validation, build `workspace_loan` and run its executable with
`--smoke --qmoe-transient=4 --qmoe-source=inline` under the matching environment.
Smoke is not timing evidence. These fixture measurements do not establish full
model throughput or isolate quota/Mutex costs from decoded backing reuse. Use
identical harness bytes in distinct verified parent and candidate builds,
two repetitions per sample, scalar brackets and the same eight-position paired
protocol; retain all samples and unresolved results.


## Cached expert calibration

Hold the shared host lock across compilation, warmup and measurement on Linux
(with `OUTPUT` set to a fresh output path and `PLUGIN` pointing to a compatible
resource-enabled plugin library):

```bash
scripts/hostlock.sh run --owner session-expert-cost-calibration --reason "governed expert cost calibration measurement" -- \
  cargo bench -p onnx-runtime-session --features expert-cost-calibration --bench expert_cost_calibration -- \
  --output "$OUTPUT" --plugin "$PLUGIN"
```

`expert_cost_calibration` also accepts `--cache-mib N` (positive). Omitting it
uses the original estimated-cost forcing policy. Supplying it selects the
production Cached policy: MLX gets the declared encoded-source byte budget,
zero CPU miss share and the maximum requested current/prime row count; CPU uses
a one-byte effective budget (too small for any complete fixture expert) as an
explicit all-CPU control. The default eligible set is `[1]`.
Use `--eligible-experts 0,1,2` for every source expert, or another distinct
ascending comma-separated subset. Out-of-range IDs are rejected against the
actual source bank before model execution. This is a fixture calibration knob, not a fitted placement model or
a physical device-memory cap. The plugin's existing Weights arena is separate.

Build with `--features expert-cost-calibration --bench expert_cost_calibration`.
Use independent `--qualification-only --trace PATH --output PATH` processes for
CPU/MLX and estimated/cached paths before interpreting any trace-off timings.
Each Full qualification requires actual group decisions to name the requested
policy, exact target selection, synchronous completed fragments, original
nonzero arithmetic and A/B/A oracle agreement. A too-small cache that routes
an active eligible expert to CPU fails MLX qualification. No benchmark label alone
proves a cache hit, physical residency, transfer overlap or throughput benefit.
Results record declared/effective cache budgets, maximum rows, actual policy,
`eligible_experts` and independent A/B `route_populations`. Every active expert's
row count is checked against the independent TopK oracle; an eligible expert
absent from the route contributes zero rows and does not imply GPU execution.

For the dynamic source-owner/rebinding case, use `--scenario funded-window
--prime-rows 16 --rows 8 --warmup 3 --cache-mib 1`. Qualification-only deliberately
emits no latency/transition samples. Formal timings retain the existing shared
lock, environment controls, executable/source provenance, independent cohorts
and planned same-arm repetitions. On Darwin use the shared stable fcntl lock;
`hostlock.sh` deliberately requires Linux `/proc` and must not be treated as an
acquired lock when it exits unsupported.


For a fixed-route complete-layer comparison, use `--scenario funded-window
--rows 64 --hidden 512 --intermediate 512 --eligible-experts 0,1,2 --cache-mib 8`
with no prime rows. Both A/B variants change X while preserving the router.
Compare Cached and estimated-cost forcing with the same eligible set and source
form; do not compare absolute timings against an alternating-route/subset study.
