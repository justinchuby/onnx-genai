# Apple placement for nxrt

This opt-in Apple Silicon adapter connects calibrated ANE regions and a Drift
host to the engine's `HostPlacement` contract. It owns the Apple deployment
file, device options, program sharing checks and binding to engine policies.

## Planning and replay

1. The [checkpoint probe](../nxrt-bench/examples/native_checkpoint_probe.rs)
   collects graph dependencies and provider estimates. It measures competing
   cuts under the requested workload before exporting a plan.
2. [Scheduler fleet policy](../nxrt-scheduler/src/fleet.rs) accepts ordered
   boundaries, resident bytes, estimated savings and a trial budget. Explicit
   cuts anchor the search. A caller with only aggregate estimates can opt into
   uniform sampling. The [workload scorer](../nxrt-scheduler/src/fleet/workload.rs)
   assigns cases to compatible measured routes and charges each retained
   executor once. Proposals alone never authorize a deployment.
3. `FleetPlan::validate` checks the Apple resource and sharing constraints.
   `FleetPlan::configure` translates assignments into engine policies.
   The Apple guard binds each entry in `prefixes` to the same primary
   program pool. Each depth serves a disjoint group of calibrated lengths.
4. `FixedPipeline::add_prefill_route` registers disjoint groups of measured
   lengths. A group shares one partition per worker. A missing length stays
   on the primary path, subject to the caller's admission policy. All routes
   use the caller's KV and append journal.

## Joint calibration across decoder architectures

Set `dynamic_attention: true` on a serving-probe model whose decoder
uses native state growth. Whole Drift then exports as `dynamic_drift`
and reopens without fixed attention. The default keeps the fixed
attention contract for Drift. A Host-only candidate already uses the
model's native state. An automatic split search skips models using
dynamic attention. Explicit pipeline cuts, guarded or adaptive prefill
on those models fail before loading because they need fixed KV sharing.
Other models in the same search keep their own choices.

For an LFM3 text backbone with attention and short convolutions, omit
`dynamic_attention` to compare a full prefill split with whole Drift.
The explicit fixed profile uses the effective context (1 to 131072)
for full and local KV, preserves the local visibility mask, and carries
convolution history as separate replacement state. Budget for full
capacity even on local layers. Keep `dynamic_attention: true` to skip
the split. This handoff applies to token-only input, without a companion
model. Layer cuts have separate state and topology requirements.

For example, start with three entries in a serving plan, all with HTTP
IDs and positive decode steps. Give the third decoder dynamic state.
Use the same prompt per model across all candidates. Without additional
tile or weight alternatives the first two models each have two routes,
so the search needs four slots.

```python
for model in plan["models"][:2]:
    model.update(ane_linear=True, ane_direct_input=True)
plan["models"][2].update(dynamic_attention=True)
plan["drift_search"] = dict(
    library="target/release/libnxrt_ep_drift_plugin.dylib",
    eligible=[0, 1, 2], max_sessions=3, max_candidates=4,
    include_split=True, require_drift_decode=True, whole_reference=True,
)
```

The whole reference checks every model's greedy predictions. Run the
exported plan through the server with the same catalog and verify client
outputs separately. A shared weight budget can change the precise set
of regions in a split as soon as a second model also uses the ANE.

For faster offline search with `whole_reference=True`, set
`plan["drift_search"]["prune_calibration"] = True`. The default measures
every round. After a strict majority of `runs`, the lowest cost observed
per schedule bounds its final median from below. The probe prices these
bounds with the usual arrival weights and setup cost, assuming all
latency checks pass. It can stop a trial that cannot enter the configured
validation shortlist or meet the pipeline gain requirement. Look for
`pruned_after_rounds`, `score_floor_ms` and `ceiling_ms` in the log.
Pruned trials have no final median. Reference, weighted prompt and guard
trials still run in full, as do uncut trials with split retries enabled.
Use full calibration for reporting all candidate timings.

To test a single split without enumerating combinations, use the same
configuration with a smaller search budget.

```python
plan["drift_search"].update(split_probes=1, max_candidates=2)
```

With `include_split`, `require_drift_decode` and `whole_reference` enabled,
`split_probes` picks up to that many models for separate full prefill
trials. Each trial leaves all peers on whole Drift. In each warm round
the search prices a model's prefill time plus the portion of its
`first_token_cost` and `completion_cost` that removing prefill could save.
For each target, multiply the smaller of the latency excess and the
prefill duration by `weight_percent / 100`. Decode gaps do not include
prefill. Without these costs the price equals prefill time.

The search takes the median price per schedule and averages those medians
with `arrival_mix` weights or equal weights. Ties follow `eligible` order.
Inspect `ranked_prefill_cost_ms` for the shortlist order and
`ranked_prefill_ms` for the raw duration ranking. The price estimates
which work is worth testing. Measured joint latency, setup charges,
admission limits and prediction checks still decide which plan to export.

The planner reserves room for the largest possible set of selected
models' tile, staging and weight variants before loading any checkpoint.
Explicit layer cuts and guards keep their own candidate slots. Use the
default exhaustive mode for weighted guard prompts or to cover every
combination. A shortlist can miss a faster combination.

### Bounded joint prefill search

To test shared use after measuring independent handoffs, add a positive
`joint_split_probes` budget. With three eligible fixed-attention models
and no variants or retries, the following reserves one whole reference,
three independent splits, two pairs and one triple.

```python
plan["drift_search"].update(
    split_probes=3, joint_split_probes=3, max_candidates=7,
)
```

Each round extends the lowest-cost successful placement of the previous
size. The next model choices follow independent **fleet** scores including
setup charges and latency costs. Only the best measured variant per model
participates. Look for `joint_split_anchor` and `additional_split`. The
probe carries the chosen tile and input options into the new trial, then
replans residency under the shared byte and region limits. It measures
the combined workload and checks the whole reference again. An independent
score never authorizes a combined route.

For a shortlist of n eligible models reserve up to the smaller of
`joint_split_probes` and n(n−1)/2 extra candidates. The budget counts
attempts, including rejected combinations. Failed trials, retries with a
different fleet limit, guarded routes and pipeline cuts cannot seed a
combination. Joint trials do not spawn variants or retries. Calibration
pruning stays off for full splits in this mode so slower owners remain
available for combinations. Omit the field for independent trials only.

Set `drift_search.split_retries` to a positive count to retry a shortlisted
split when its own predictions differ from whole Drift or ANE denies a
program load due to resource pressure. Reserve that many
extra candidates per split variant, including proposed tiles. For example,
one whole reference and one split with two retries need `max_candidates=4`,
or 7 with an additional tile. Each retry targets half the funded region
count, preferring the nearest boundary between distinct estimated net
savings. Admission runs again under the same byte budget. Inspect
`recovery.region_limit` and `recovery.attempt` in the calibration log.
Fewer regions do not guarantee agreement. Every retry must pass the same
checks, and the search stops retrying at one funded region or fewer.

To compare shorter prefill prefixes on a shortlisted model, set
`plan["models"][0]["split_cut_probes"] = 2` in an ANE probe build. This
reserves up to two additional trials per full split variant, including
any proposed tile. For one shortlisted model, one width, two prefix
trials and one mismatch retry, reserve five candidates including whole
Drift. Retries and prefix trials do not trigger one another.

The probe estimates region depths from fixed state dependencies in the
optimized graph and samples interior residual boundaries by cumulative
net savings. It uses the admission estimates for traffic and per-region
setup. Regions with no net benefit consume neither bytes nor slots in
this estimate. Sampling stops before the first boundary whose profitable
regions would exceed the full split's funded bytes or the configured
region limit. This avoids proposing a deep prefix on the strength of
small projections beyond an unfunded large projection. Use explicit
cuts to measure such partial placements. Inspect
`split_cut_model`, `offer_depths` and `suggested_cuts`. Explicit
`prefill_cuts` are excluded. A single token, no funded regions or
incomplete depth information yields no inferred cuts. Full prefill
handoff remains eligible even when the graph lacks a single aliasable
state group with layer metadata.

Each cut gets fresh admission. The prefix uses Host and ANE for prefill,
while Drift runs the suffix and all decode steps. The normal prediction
checks, latency limits and pipeline gain threshold apply before export.

To search tile widths for a shortlisted split, set
`plan["models"][0]["ane_tile_search_max"] = 256`. Use a positive multiple
of 32 within signed 32-bit range, fixed attention, positive decode steps
and `split_probes`. Omit `ane_tile_candidates` for that model.

By default the search measures at most one extra width per split variant.
Set `ane_tile_probes` above one to measure more widths when
dispatch count and padding alone are poor predictors of device throughput.
Reserve that many extra candidates per variant in `max_candidates`, including
the associated retries and prefix trials. For example, a whole reference,
one eligible split and three extra widths need five slots without retries
or prefix trials.

For a budget that only fits the whole reference and one split, set
`ane_tile_probes` to zero alongside `ane_tile_search_max`. The provider
uses the token count measured by the whole reference to pick one width
before opening the split. It only replaces the baseline when neither
launch count nor padded work increases and at least one decreases.
It prefers fewer launches and keeps the same width for all variants
of the split. For example, 150 tokens at a baseline of 128 rows can use
one 150-row launch instead of two launches totaling 160 rows. Inspect
`tile_choice_model` for the decision. Admission and replay still apply,
but the baseline width is not separately measured in this mode.

When the prompt fits under the cap, the provider considers its exact
length for a single launch. This width is fixed for the calibrated plan.
A new width can incur cold compilation cost. Admission still requires
each selected projection to fit a dense output surface at that width.
For multiple launches the provider searches multiples of 32 and prefers
smaller widths on ties. For example, a 480-token
prompt takes two launches at both 256 and 288 rows. The former executes
256 + 256 rows and the latter executes 288 + 192. The configured baseline
remains eligible even above the cap.

For each candidate width the probe re-estimates the optimized graph and
reruns shared residency planning with the same traffic, setup costs and
capacity limits. A cheaper dispatch schedule can admit regions even if
the baseline funded none. Inspect `tile_probe_model` for the predicted
fleet savings and region counts. Only strict improvements reach the
shortlist, ranked by predicted fleet savings with narrower tiles first
on ties. Each shortlisted width gets a new session, fresh admission,
workload measurement and prediction checks.

For example, 460 tokens with a 128-row baseline, a 480-row cap and
three probes can try 460, 288 and 160 rows. The first executes 460 rows
in one launch. The others execute 480 rows in two and three launches
respectively. The provider keeps one
minimum-padding width per launch count and skips a width when enough
alternatives already cover the prompt with fewer launches and no more
padding. Calibration selects by measured workload cost. The exported
plan retains only the chosen width.

For deployments constrained by resident program count, set a positive
`ane_max_regions` alongside `ane_weight_bytes` in the `--serve-plan` input.
For example, `plan["ane_max_regions"] = 64` admits at most 64 regions
across the entire fleet. Omit it for byte-only admission. The planner
compares savings per byte, per region and relative to the larger share
of the two budgets. Inspect `assigned_regions` and `region_limit` in the
search log. Replay checks both limits and charges shared banks once across
phases, workers and guard prefixes. One region may require multiple programs,
so calibrate the cap on the target device and workload. If ANE reports
a program load failure due to resource exhaustion, lower
`ane_max_regions` and repeat calibration. A joint trial can exhaust
program slots even when both single-owner trials fit.

With `whole_reference`, a confirmed ANE program capacity denial during
calibration rejects the affected alternative. Inspect `ane_program_capacity`
and the underlying error in the probe log. Joint trials release their sessions
and consume their trial slot. They never inherit either model's single-owner
retry budget. On reopening, `max_validation_candidates` bounds how many
already qualified alternatives the probe can try after a denial.
The probe exports only a successfully reopened deployment. Unknown failures
and failures of the reference still abort the search.

## Startup warmup

For a split or adaptive deployment with funded regions, the adapter supplies
the calibrated `prompt_rows` to the Host prefill worker. During plugin
startup the worker exercises that shape directly if it meets the route
minimum. This moves compilation and allocation ahead of readiness. Include
time to readiness when comparing cold deployments. A different request
shape can still trigger specialization.

Guarded routes keep their own list of prompt lengths. Warmup resets the
worker, skips the handoff to the live decoder and leaves adaptive trials
untouched. Forward failures are logged. Reset failures stop startup.
Whole Drift and unfunded splits receive no additional warmup request.
`ONNX_GENAI_SKIP_WARMUP=1` disables plugin warmup, including the Host worker.

## Selecting prefill projections

Set `ane_linear: true` on a model in the serving probe to include standalone
and shared-input packed projections alongside SwiGLU. The default is false.
The EP prices each eligible region for the actual prompt shape. All models
compete under the same resident weight budget. Single-row decode retains its
existing policy.

Set `compare_swiglu_only: true` inside `drift_search` to measure both policies
for each opted-in model. This requires at least one model with `ane_linear`.
Each such model doubles its Host-capable alternatives, including tile and
pipeline variants. Whole Drift keeps one alternative per model. Check
`max_candidates` before expanding the search. The `swiglu_only` list in the
candidate log identifies model indices with linear prefill disabled for
that trial. Each exported assignment records the resolved `ane_linear`
value for replay. Whole Drift requires false.

For two models, keep Drift decode on both and try two tile widths on
the second model. This yields ten candidates. The first model has two
routes. The second has one whole Drift route and four split routes.

```python
plan["models"][1].update(ane_linear=True, ane_tile_candidates=[192])
plan["drift_search"].update(
    eligible=[0, 1], max_sessions=2, include_split=True,
    require_drift_decode=True, whole_reference=True,
    compare_swiglu_only=True, max_candidates=10,
)
```

With no other alternatives, both models need positive decode steps and
the baseline width must differ from 192. For short-lived deployments,
enable `amortize_setup` and supply realistic request counts to charge
first-use compilation and loading in the score.

See the [ANE guide](../nxrt-ep-ane/README.md) for calibration and serving commands.
