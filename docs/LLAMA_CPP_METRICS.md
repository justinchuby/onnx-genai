# Prometheus compatibility

`GET /metrics` preserves the existing `onnx_genai_*` counters and adds the
`llamacpp:*` family names from llama.cpp b12843, fixed upstream commit
`918fe468dbaae80bcdaf975c1b368023f2578ead`. These are separate execution observations,
not renamed HTTP admission, result, prefix-hit-request or session counters.

`--metrics` / `--no-metrics` control the endpoint at runtime; the last explicit
switch wins. `LLAMA_ARG_ENDPOINT_METRICS` supplies the enabled setting. Existing
metrics-enabled builds keep their enabled default. Disabled endpoints and builds
without the `metrics` feature return actionable HTTP501. `/props.endpoint_metrics`
reflects both the build and runtime switch. The enabled response has Prometheus
0.0.4 text content type and a stable `Process-Start-Time-Unix` header, in **Unix
seconds for this server authority**. Upstream emits a raw `ggml_time_us()` value;
its identically spelled header does not establish identical units.

## Measurement authority

Each `ServerConfig` owns an independent execution collector. Model loads and
worker threads share that authority; unloading an engine cannot erase its
cumulative observations. Independent servers/tests do not share compatibility
counters or scrape windows. Ordinary Engine and CLI generation defaults to
`ExecutionObservation::Disabled`, so no Server worker context is required.

Enabled request owners begin queued. A real worker starts the same owner after
checking its authority, and the owner releases exactly once on cancellation,
error or completion. A continuous-batch row starts at actual row assignment,
not manager enqueue. Its non-owning runtime ticket cannot keep a request alive.
Missing/foreign enabled context is typed and marks coverage incomplete; it never
creates a replacement worker counter. Observations of a forward capture authority,
phase and occupancy before the real provider call and are thread affine.

Native CPU and explicit ORT ordinary decode calls report completed provider work
before fallible output parsing and HTTP publication. Prompt work/cache reuse are
separate. The first sampled token counts as a prediction but contributes zero to
the generation throughput numerator, matching the upstream convention. A provider
call that never completed does not fabricate a completed forward. Later sampling,
publication or cancellation failures do not roll completed compute back.

The reference executor can execute an additional forward after selecting the last
output token to materialize the committed sequence's trailing KV. That consumes
already-selected **generated** tokens: it contributes actual generation duration,
decode-call occupancy and context high water, while adding neither prompt input
tokens nor another prediction. Both ordinary and prioritized completion paths use
the committed prompt/output boundary to classify this finalization. A one-token
prediction still contributes zero to the generation-throughput numerator even
when this physical KV-finalization work is required. Native CPU does not perform
that reference-tail materialization, so identical requests can have different
real forward counts without changing token-count semantics.

Continuous batching records one forward/timer for its actual backend call. The
scheduler's real active-request set is distinct from the rows advancing in that
call. Mixed batches count prompt duration once when prompt rows advance and count
generation duration once when generation rows advance; the same physical interval
may serve both phases. Per-row output/cache counters are not substituted for calls.
Speculative proposal, completed target verification and actual acceptance are
observed at their respective execution boundaries. Verification counts at the
last successful provider call for the declared draft tokens, before KV append,
mirror/sliding-window bookkeeping or logits extraction can fail; failed output
handling cannot erase a completed verification. Special speculative forwards
are excluded from ordinary decode-call totals.

Proposal provenance distinguishes target-guaranteed seed inputs from actual draft
candidates. NgramSimple, MTP and EAGLE-3 return that property with their payload;
no model identity determines the count. Proposed/accepted totals and positional
series exclude guaranteed seeds; physical verification retains every input row.
The internal execution snapshot records successful verification input rows for
source-bound checks; this does not add another `llamacpp:*` family.
A fresh verification emits positions starting at zero for the first actual draft.
Proposal observations occur before `AfterProposer` cancellation. Cancellation at
`AfterVerifier` retains completed provider work but adds no acceptance because
matching has not run. Once matching ran, EOS/stop/publication failure does not
trim matched acceptance to delivered output. Generic and Native per-turn
speculative statistics use the same provenance, and generic speculative timing
retains one active-work clock across blocks and token callbacks.

## Exported families and clock definitions

The renderer emits ten counters:

- `prompt_tokens_total`, `prompt_tokens_cached_total`, `prompt_seconds_total`;
- `tokens_predicted_total`, `tokens_predicted_seconds_total`;
- `n_decode_total`, `n_tokens_max` (upstream declares the high watermark a counter);
- `spec_decode_num_draft_tokens_total`,
  `spec_decode_num_accepted_tokens_total`, `spec_decode_num_drafts_total`.

It emits five gauges:

- `prompt_tokens_seconds`, `predicted_tokens_seconds`;
- `requests_processing`, `requests_deferred`, `n_busy_slots_per_decode`.

Actual speculative draft positions add the optional counter family
`spec_decode_num_accepted_tokens_per_pos_total{position="N"}`. No position is
invented from an aggregate acceptance ratio. Cardinality has an explicit 4096-series
telemetry policy: exceeding it makes coverage unavailable rather than truncating
and presenting a partial series as complete. This does not change model execution.

All names above have prefix `llamacpp:`. Cumulative counters survive scrapes.
Each forward/selection transaction owns its rate observation across workflow
scheduler yields. Completed work enters lifetime counters immediately; its rate
duration and selected-token count enter the scrape window together when the
transaction ends. A scrape between the second forward and sampling sees neither
half of that pending rate pair. Batch pending rows share one owner until all rows
select or abort; speculative blocks likewise own their full verification and
selection work. Cancellation or sampling failure flushes the actual completed
duration with zero outputs, rather than erasing the cost or moving a later
request's tokens into it. Thread-local bindings are detached between nodes, so
interleaved requests do not inherit another pending transaction. Window reset is
one scrape linearization point; concurrent scrapes cannot count the same window
twice. Zero-work windows report zero throughput; values are finite/nonnegative.

Durations are **active logical provider-step execution**, measured around actual decoder runs,
not HTTP request walltime or time spent waiting in queues or publication callbacks.
Native CPU hooks surround session execution. The exposed ORT step boundary also
includes its required binding and readback; an ORT step failure whose completed
provider work cannot be established makes coverage unavailable. Each static-cache
step is observed separately even when a caller submits multiple tokens.
The generation throughput numerator sums `max(selected_tokens_per_request - 1, 0)`;
it is never used to infer physical forwards. Upstream uses its own synchronized
prompt windows and per-slot generation phase timings. In overlapping/batched
execution these clocks and their numeric throughput values are not promised to be
identical to nxrt's provider-work measurements. They share names/units and the
explicit definitions above, not an invented numerical equivalence.

## Explicit coverage limits

`onnx_genai_llama_metrics_complete` is1 only when all work observed by this server
has the required phase/authority/occupancy evidence. Unclassified real forwards or
incomplete observations expose their independent diagnostic counters and omit the
`llamacpp:*` compatibility families. Existing `onnx_genai_*` exposition remains.
The incomplete state is sticky: missing lifetime work cannot be repaired by
resetting counters or by subsequently running a supported request.

The linked complete-path implementation targets runtime-owned Native CPU and
explicit ORT decode executors, including the real continuous-batch path. Arbitrary
non-decoder profiles/raw workflow outputs do not necessarily map to one logical
decoder forward; their execution is explicitly marked unavailable instead of
counting every ONNX component as a model decode. Native CUDA device-loop forward
telemetry is not claimed by these CPU/reference tests. A registered provider or
workflow is not assigned false zero counters merely because it lacks a hook.

Test definitions in `crates/onnx-genai-server/tests/metrics_contract.rs` cover actual
model requests, prefill, first-token windows, live cancel, delivery/sampling failure,
queue ownership, actual speculation, model retirement,
cache reuse, isolated authorities and explicit unsupported-profile disclosure.
`metrics_disabled_build.rs` covers the build gate. Engine observer tests separately
exercise thread affinity, wrong/missing authority, exact capture, disabled ordinary
Engine execution, bounded position telemetry and concurrent window arithmetic.
These source links are not a claim that a particular revision/test filter has run.

The two hardware-only definitions `cuda_prefill_only_marks_compatibility_metrics_unavailable`
and `cuda_verification_only_marks_compatibility_metrics_unavailable` explicitly require
a real CUDA device and remain ignored in ordinary CPU runs. Their guards live at
the direct CUDA execution entries, covering prefill and verification paths that
bypass the ordinary Native loop adapter. Neither test returns success by skipping
a missing device. These CUDA definitions have not been executed for this revision.

The real reference co-batch HTTP case lives in
`tests::metrics_batch_contract::actual_reference_co_batch_reports_real_forwards_and_active_slots`
inside the server library tests so it can reuse the existing private worker gate.
It releases the worker only after two actual commands occupy its queue, then
checks four physical forwards/eight busy-row observations for eight predictions.
Queued owners remain distinct from executing rows; output length or host speed
is not used to establish overlap. The integration fixture preserves declared EOS
metadata, and embeddings supply the required request model field.
