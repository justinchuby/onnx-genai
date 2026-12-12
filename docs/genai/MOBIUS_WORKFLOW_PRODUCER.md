# ONNX GenAI workflow metadata

This document records the Mobius producer contract and its measured
cross-repository evidence. The runtime-wide source of truth is
[`INFERENCE_METADATA_DECISIONS.md`](INFERENCE_METADATA_DECISIONS.md), and the
general producer surface is
[`WORKFLOW_POLICY_COMPONENTS.md`](../WORKFLOW_POLICY_COMPONENTS.md).

Mobius emits the concise public workflow source form. The only control primitives are
`sequence`/`steps`, `invoke`, `loop`, `branch`, and `emit`.

## One representation

`pipeline.workflow` is where a package describes itself, and it is the only
place. That is true of a three-graph vision-language package, and it is equally
true of a bare single-file decoder — the single-file case is a one-component
workflow, not a different kind of document with its own top-level keys. `model`
carries package-wide geometry and capabilities; it never carries a port ABI.

The reason is not tidiness. Two writable statements of the same fact are a
defect whatever they contain, because nothing forces them to agree and a reader
of one never learns that the other said something else. A runtime that wants an
optimized single-graph path gets it by *lowering* the one-component workflow,
which is a derivation and cannot disagree with its source.

For that to work the workflow carries what the ONNX artifact cannot say.
Every ONNX component declares:

* `ports.roles` — what the component *does* with a value bound to a port. An
  invocation records which SSA value reaches a port, not whether that port is
  tokens, a mask or logits, and recovering the difference from spelling is the
  name-guessing this format refuses everywhere else. Mobius mints these port
  names in its own task builders, so it states the mapping rather than infers
  it: `input_ids`→`token_ids`, `inputs_embeds`→`inputs_embeds`,
  `attention_mask`→`attention_mask`, `position_ids`→`position_ids`,
  `logits`→`logits`, `last_hidden_state`→`hidden_states`,
  `encoder_hidden_states`→`encoder_hidden_states`,
  `audio_features`→`audio_features`. A port outside that vocabulary carries no
  role, because a workflow that guesses is worse than one that stays silent.

The artifact remains authoritative for port names, dtype, rank, shape, and
opset imports. An ONNX-backed component therefore omits duplicated
`ports.inputs` / `ports.outputs` contracts. Native adapters and policy
components still declare contracts when those contracts type workflow SSA
values and no ONNX artifact exists to supply them.

State ports need no role entry — the group that carries them already names each
`(input, output)` pair — but they do carry two facts nothing else can recover:

* `role` (`key` / `value` / `combined`) — a layer's key buffer and its value
  buffer are semantically distinct even when their names, dtype, or shape do
  not reveal which is which.
* `layer` — a cell's label is producer-chosen and sorts lexicographically, so
  `cache_10` precedes `cache_2`; pairing per-layer buffers positionally would
  silently transpose two layers' caches.

When a group has several aliases of one role, every alias declares `layer`;
the same layer number on its key and value aliases pairs them. Geometry remains
per-port: different layers may have different KV head counts, and a layer may
have different K and V head counts. The runtime reads each actual ONNX port
independently; `layer` orders aliases but never asserts equal shapes. A
recurrent or convolution cache has no key/value halves and does not invent
those roles.

The top-level `schema_version` also versions workflow syntax. The workflow
manifest contains only non-artifact facts such as adapter ABI versions and
capabilities: it does not duplicate an `ir_version`, and it does not copy a
package-wide ONNX opset map when every component artifact already carries its
own exact imports.

Mobius
[`tests/canonical_workflow_contract_test.py`](https://github.com/onnxruntime/mobius/blob/main/tests/canonical_workflow_contract_test.py)
holds this invariant: it asks the
same shape-agnostic questions of dynamic, static-cache, FP8, heterogeneous and
composite packages, and of every checked-in fixture, so a new feature cannot
grow a private top-level block unnoticed.

## Structural execution frequency

- Root `steps` run once per invocation.
- `loop.setup` runs once whenever the loop is entered.
- `loop.steps` run once per iteration.
- Root suffix steps run once after the loop.
- A session-state initializer runs once when that session cell is created.
- Artifact loading and session restoration are runtime lifecycle operations.

There are no phases, strategies, `run_once`, or execution-frequency flags.

## Surface and lowered forms

Serialized metadata uses logical names and concise carries:

```yaml
state:
  cache:
    contract: { dtype: float16, shape: [batch, heads, cache_sequence, width] }
    scope: invocation
    initializer: cache.initial
    recurrence: { kind: bounded, axis: 2, max: max_context }
steps:
  - kind: loop
    setup: []
    steps:
      - kind: invoke
        component: decoder
        inputs: { past_key: cache }
        outputs: { present_key: cache.next }
    condition: continue
    max_iterations: max_output_tokens
    carried: [{ cell: cache, next: cache.next }]
```

The loader compiles this source form to lexical SSA, branch phi values, loop read/write
versions, and linear effect tokens. Compiler-generated names are not serialized.

Pure ONNX components have no effect declaration. RNG, caches, counters, and policy state
are ordinary explicit tensors. Effects are reserved for external mutation such as streams,
session mutation, telemetry, and stateful adapter ABIs. The loader threads and joins those
effects through structured control flow.

ONNX artifacts are authoritative for component input/output names, dtypes, ranks, and
shapes. Mobius declares ports only for adapters or constraints not represented by ONNX.
Resource placement normally determines transfers; workflows do not author transfer steps.

Versioned component contracts add semantic role mappings without changing execution:

```yaml
contract:
  id: onnx-genai.token-sampler
  version: "1"
  bindings: { logits: logits, token: token_ids }
  parameters: { mode: greedy }
```

## Execution islands and graph capture

Serialized component boundaries preserve policy modularity; they do not require separate ORT
sessions, kernel launches, host round trips, or CUDA Graphs. After artifact loading, override
selection, validation, and SSA lowering, the generic planner may link adjacent pure ONNX invokes
on the same device into an execution island (or equivalent linked composite session). Intermediate
SSA values stay device-resident and optimizer-visible. Decoder logits processors, sampler,
state-update math, and termination predicates can therefore execute as one island.

Island formation is derived rather than serialized. It ends at structured host control, device
changes, explicit external effects, or stateful host adapters such as grammar clone/commit.
Application overrides are resolved before planning; a selected pure same-device ONNX replacement
remains eligible under the same rules.

CUDA Graph capture is evaluated per island and concrete shape signature. Eligibility requires:

- static or bounded runtime-specialized shapes;
- stable device-resident input, output, and state addresses;
- no host data-dependent allocation or control;
- execution-provider support for every selected kernel; and
- explicit tensor-threaded counter RNG seed/offset state.

The runtime should warm up bindings, capture an eligible equal-shape execution, and replay later
matches. Shape changes, unsupported kernels, allocator instability, or capture errors fall back
to ordinary island execution without changing workflow semantics. Diagnostics should identify
the island's component list and device, eligibility decision, capture/replay counters, and exact
fallback reason.

Release benchmarking and the native-equivalence acceptance gate are defined in
[`WORKFLOW_PERFORMANCE_CONFORMANCE.md`](../WORKFLOW_PERFORMANCE_CONFORMANCE.md).

### Decoder KV boundary

Normal decode carries each decoder `present` tensor directly to the corresponding
next-iteration `past` input. Mobius does not emit a generic `kv_update.onnx`. Physical
shared/paged allocation, slots, append, compaction, and in-place mutation belong to the
runtime's model-agnostic KV service. An ONNX state-update component is used only when
semantic tensor math is required, such as accepted-prefix truncation, dense gather,
rollback, or format conversion.

### Request-parameterized sampling

The stochastic sampler ABI accepts `temperature`, `top_k`, `top_p`, `min_p`, `seed`, RNG
offset, and a grammar-allow mask as typed inputs. They are request/workflow values rather
than artifact constants, so ordinary option changes do not rebuild the sampler. After grammar
masking and temperature scaling, positive min-p is evaluated as
`scaled_logit >= max_scaled_logit + log(min_p)`; a non-positive value disables the filter.
This preserves fixed `[B,V]` shapes. The generated component is marked
`application_overridable`; an application may
replace it with another implementation of the same versioned port ABI for fundamentally
custom sampling.

## Fixed-capacity (static) KV cache

A static-cache export does not grow its KV tensors. Each layer owns a
preallocated `[batch, capacity, kv_hidden]` buffer, and every step writes into
it at a per-row cursor with `TensorScatter` on axis 1. Two integer control
ports drive that write:

| port | shape | meaning |
| --- | --- | --- |
| `write_indices` | `[batch]` int64 | first slot this step writes, per row |
| `nonpad_kv_seqlen` | `[batch]` int64 | number of valid slots **after** the write |

The buffers themselves are `key_cache.{layer}` / `value_cache.{layer}` in and
`updated_key_cache.{layer}` / `updated_value_cache.{layer}` out. None of this is
published in a second place: the workflow declares it operationally and that is
the only declaration. The buffers are loop cells with
`recurrence: {kind: invariant}` (they do not grow), the capacity is a
`package.cache_capacity` literal workflow input, and the state service publishes
an `indexed_scatter` update discipline naming the write cursor, the capacity,
the per-component port that carries the cursor (`write_indices_ports`) and the
per-component port that carries the valid length (`kv_length_ports`). The
component those ports belong to declares both, so a consumer resolves the whole
scatter ABI without opening the artifact.

Because the write cursor and the logical length are the same quantity, both name
the single carried `cache_lengths` cell rather than introducing a second
never-consumed carry. A finished row's length stops advancing, so the slot it
last wrote falls outside its valid prefix and is reclaimed by its next write.
That is deliberate: it is what makes a fixed-capacity buffer safe to keep
serving a batch in which rows finish at different times.

**Not claimed:** ragged prefill. ONNX leaves the region between
`nonpad_kv_seqlen` and the query length undefined, and the workflow scatters one
same-length chunk per row, so a prefill in which rows have different prompt
lengths is outside the contract. Per-row cursor divergence during *decode* is
fully supported.

### Heterogeneous caches

A model may mix disciplines. Gemma 4 keeps its sliding-window layers on a
growing rank-4 BNSH cache while its full-attention layers use a fixed-capacity
rank-3 buffer, and its KV-shared suffix owns no buffer at all. These surface as
separate state-service groups with their own sequence axis, layout, aliasing
rule and update discipline, and only the layers that actually own a buffer bind
ports in a group. Collapsing them into one group would invite a runtime to apply
sliding-window eviction to the global layers, or to allocate caches for layers
that borrow one.

### Live capacity changes in Native Host

For fixed attention exported as invariant `replace` state, the prepared graph
owns the buffer shape. That contract does not identify a portable history
prefix: there is no declared sequence axis or logical length for replacement
ports. A new capacity can also change graph constants, attention lowering,
and dependent state such as pooled records. Matching dtypes, layout names,
or fresh-run logits are not evidence that the replacement tensors can be
transferred. Unlike CUDA's elastic KV buffers, resizing storage alone does not
leave this graph's binding contract intact.

Native Host forwards (including embedding extraction and fused-batch probes)
refuse work beyond the declared prepared context for these groups before
executing any chunk. The last slot remains usable. Ordinary Engine
conversations keep this behavior; preparing a new decoder and replaying
history is not live migration.

To opt in before decoding, open `PreparedModel::open_fixed_capacity_host_decoder`
with the initial and larger capacities on an admitted, token-only Native CPU
GGUF source. Both capacities must fit within the prepared context ceiling:
prepare for at least 16 to request 8→16. A destination beyond this ceiling
is refused before reserving decoder resources. The returned
`FixedCapacityHostDecoder` is an exclusive owner,
separate from the reusable Engine decoder and all of its conversations. It
binds both all-visible logical-prefix executors to the same admitted weights,
Host memory authority and arithmetic profile, with FP16 K/V storage
independently of the default prepared graph's cache choice. After at least one
token is committed, call `grow()` once to activate the already prepared larger
capacity without replay. Both executors and the temporary copied state must
fit on that authority; failure leaves the current executor intact, and
unused transitions can be retried. Other physical owners retain their
original checkpoints. The replacement will reject old-owner checkpoints.

A live migration needs an explicit capacity family with a shared semantic
identity and a transfer contract for every carried state port. Prefix ports
must declare the layout, axis, logical lengths, and recurrence bounds;
capacity-dependent auxiliary ports must declare how to translate or rebuild
their state. Prepare and admit the target graph and storage while the original
session still owns committed state. Copy only valid rows using both layouts'
strides, initialize the new tail from the target contract, and preserve cursor,
conditioning and invariant carries. Swapping the executor and state is one
commit after all copies complete; failures leave the original owner intact.
Snapshots and captured bindings must remain associated with the capacity
family member that created them. Qualification requires bitwise continuation
against a fresh larger run and fault injection before publication.

The producer qualifies all-visible pairs from one admitted weight source.
In particular, it rejects Qwen4 2051→2052 because the smaller graph never
produced the sparse indexer's pooled history or raw tail. The only issuer is
the exclusive owner constructor; callers cannot attach a transfer plan to
arbitrary graphs or import a checkpoint from another owner. Adapters,
conditioned inputs, semantic node state and proposers are outside this
contract.

For the opt-in original-checkpoint qualification, set `NXRT_REAL_QWEN4_GGUF`
to the directory of the three pinned Q4_K_M shards in
[`validation.json`](../validation/2026-12-05-qwen4-full-native/validation.json)
and `NXRT_REAL_QWEN4_HOST_BYTES` to an explicit Host admission budget in bytes.
Run the exact ignored test under the shared host lock and the local task
queue, holding both across model load and execution:

```sh
cargo test --offline -p onnx-genai-engine --no-default-features \
  --features native-backend --lib \
  native_decode::fixed_capacity_import::real_qwen4_fixed_capacity_import_8_to_16_logical_prefix \
  -- --exact --ignored --nocapture
```

At cursor 8 the test compares exact hashes of the source, imported, and
independently replayed K/V prefixes, whole carries, and last hidden row,
excluding unused capacity. It compares all logits and the final cursor
against the fresh 16-slot executor. A failed gate leaves live migration
unqualified even when the import preserved the source bytes.

As a negative control, `real_qwen4_fixed_capacity_import_8_to_16` binds the
unmodified full-capacity graphs. On Apple Silicon with the pinned Q4_K_M
checkpoint, staging preserved all 83 source hashes. Independent 16-slot
replay differed on 73 hashes, first at `past_state.4.gdn_conv`. At positions
8 and 9 respectively, 247,727 and 247,730 of 248,320 logits differed bitwise,
despite both cursors reaching 10. The full-capacity graph does not qualify
this pair.

The separate `real_qwen4_fixed_capacity_import_8_to_16_qk_control` test uses the
same protocol but requests the optional QK output from each Attention op so
both graphs use scalar CPU attention arithmetic. It matched all 83 committed
hashes and all 248,320 logits at each continuation position. This isolates the
capacity-sensitive attention path from the transfer; it does not qualify the
ordinary full-capacity graph.

The `real_qwen4_fixed_capacity_import_8_to_16_logical_prefix` gate exercises the
exclusive owner with the ordinary Attention op and its arithmetic dispatch. It
proves that the fixed K/V writes and causal mask use the same positions and
that the mask enumerates the physical slots in order. It reads the updated
K/V only through the greatest live position (before the FP32 casts) and slices
the mask to the same extent; the state port outputs retain their full
capacities. Native decode admits contiguous, capacity-checked positions, and
the causal mask still limits each query row independently even when several
positions are submitted in one chunk. An empty positions tensor yields a
zero-length prefix. With the pinned checkpoint on Apple Silicon, the 8→16
import preserved all 83 committed state hashes and matched the independent
16-slot replay. Every one of the 248,320 logits matched bitwise at all eight
prefill and two continuation positions; both final cursors were 10. The
destination did not replay the prefix. The gate injects a staging failure,
checks the original committed state, and exercises refusal of the old owner's
checkpoint after activation. Opt-in growth does not replace existing producer
defaults or fusion patterns, expose generic checkpoint import, or replace a
shared Engine conversation executor.

## FP8 KV cache

FP8 KV storage is a property of the *attention operator*, not of the cache
tensor alone: the scales that dequantize the cache on read are node inputs
(`k_scale`/`v_scale` at `GroupQueryAttention` slots 12 and 13). The published
contracts therefore repeat whatever dtype the graph declares — `float8_e4m3fn`
— because a runtime sizes the buffers from them, and reporting the model's
compute dtype instead would allocate twice the bytes the model reads.

Two consequences:

* `--features static-cache,fp8-kv-cache` is refused at build time. A
  static-cache graph scatters into buffers read by `ai.onnx` `Attention`, which
  has no scale inputs, so there is no operator that could dequantize an FP8
  buffer. Emitting one anyway would declare FP8 over bytes read as float16.
* A package whose cache is FP8 is valid even where no local kernel can execute
  it. The dtype describes the exported graph; kernel availability is a property
  of the runtime that happens to be installed.

## Streaming audio

`onnx-genai.streaming-audio@1` provides atomic host operations for ordinary
workflow components. It never loads or invokes an encoder, backbone,
depthformer, feedback head or codec. Those are separate graph components with
explicit ports and state carries; branches and loops author their execution.

The adapter contract's `action` selects the operation. Analysis declares its
sample rate, FFT/hop/window, mel bins, encoder alignment, log floor and
normalization. Synthesis declares its FFT/hop/window, boundary trims and maximum
spectral frames. `log_mel` carries pending PCM and analysis status; `istft`
carries the unnormalized overlap, squared-window envelope and boundary status.
Their `reset` and `finalize` inputs are explicit. An empty final chunk flushes
pending samples exactly once, including a speech block ending with an EOS frame.
Neural recurrent/KV state and sequence positions remain independent carries.

`mask_init` produces a random codebook order and masked codes. A bounded loop
invokes the depthformer and `mask_sample` according to an explicit reveal
schedule. Codebooks, vocabulary, temperature, optional top-k, repetition
penalty and bounded per-book history are declared, not inferred from a model
name. RNG is an integer tensor carry. `text_sample` is greedy and consumes the
optional vocabulary admission mask and explicit `suppressed_tokens` IDs before
selection. Source builders suppress raw media placeholders and unrequested
mode transitions; requested speech/mixed modes are selected by their authored
response prefixes. Invalid or exhausted
sampling inputs fail rather than selecting a default token.

`begin`, `text`, `audio` and `cancel` implement explicit interleaving state.
`quantum` and `finish` enforce operation admission and bounded output slots.
Audio EOS goes through feedback but not the codec; it ends a speech block,
not necessarily the assistant turn. Cancellation drops unfinished output;
subsequent response/utterance branches reset their declared audio state.
`layout`, `scalar_add` and `not` supply position, last-row and scalar controls.
Bounded `append` collects a quantum's PCM and final synthesis tail in
invocation-scoped buffers before one publication binds each public output shape.
All persistent data is visible in workflow tensor state; no transport-owned
neural cache or hidden model-generation loop is introduced.

The original LFM3-Omni source builder uses these primitives for turn-based
realtime audio: incremental input prefill, then response generation after
commit. Its backbone publishes hidden/state outputs; a structurally extracted
vocabulary graph runs only before a text sample. Both graphs retain their
original immutable weight owners, without duplicating packed payloads.
Assistant-open/ended cells author the next turn's closing delimiter, including
budget and cancellation boundaries; an unfinished audio-input wrapper is
closed before admitting a subsequent turn.

That is not a full-duplex capability declaration. See
[`BARE_GGUF_IMPORT.md`](../BARE_GGUF_IMPORT.md) for admission of original
companion sources and explicitly supplied math constants.

## Compact examples

### Encoder embeddings

A bidirectional encoder — BERT, ESM-2, ProtBert — is not generative. It reads
the whole sequence once and returns one hidden vector per position, so its
workflow has no loop, no carried state, no KV cache and no sampler.

```yaml
profiles:
  embedding:
    kind: embedding
    outputs: { last_hidden_state: last_hidden_state }
    pooling: { kind: mean, source: last_hidden_state,
               mask: request.attention_mask, time_axis: 1, feature_axis: 2 }
steps:
  - kind: invoke
    component: encoder
    inputs: { input_ids: request.input_ids, attention_mask: request.attention_mask }
    outputs: { last_hidden_state: encoder.last_hidden_state }
  - kind: emit
    value: encoder.last_hidden_state
    output: last_hidden_state
    mode: replace
```

The declared inputs are read from the artifact, not from the task signature:
ESM-2 has no token-type embedding, so its graph exposes only `input_ids` and
`attention_mask`, while ProtBert's also exposes `token_type_ids`.

The encoder declares `batch_capacity` only after grouped-versus-solo parity is
established for the graph. Consuming the attention mask is necessary for this
example but is not by itself proof. `pooling.kind: mean` uses the same mask so a
reader reduces each row over its valid region rather than the padded extent.

### Decoder

```yaml
steps:
  - kind: invoke
    component: initialize_decoder
    inputs: { tokens: prompt_tokens }
    outputs: { cache: cache.initial, mask: mask.initial }
  - kind: loop
    setup: []
    steps:
      - kind: invoke
        component: decoder
        inputs: { tokens: token, cache: cache, attention_mask: mask }
        outputs: { logits: logits, present: cache.next }
      - kind: invoke
        component: sampler
        inputs: { logits: logits }
        outputs: { token: token.next }
      - kind: invoke
        component: update_mask
        inputs: { current: mask }
        outputs: { next: mask.next }
      - kind: emit
        value: token.next
        output: tokens
        mode: append
    condition: continue
    max_iterations: max_output_tokens
    carried:
      - { cell: cache, next: cache.next }
      - { cell: mask, next: mask.next }
      - { cell: token, next: token.next }
```

### Vision-language

```yaml
steps:
  - kind: invoke
    component: image_preprocess
    inputs: { encoded: image }
    outputs: { pixel_values: pixels, grid: grid }
  - kind: invoke
    component: vision_encoder
    inputs: { pixel_values: pixels, grid: grid }
    outputs: { features: image_features }
  - kind: invoke
    component: embedding
    inputs: { tokens: prompt_tokens, image_features: image_features }
    outputs: { embeddings: prompt_embeddings }
  - kind: loop
    setup: []
    steps:
      - kind: invoke
        component: decoder
        inputs: { embeddings: prompt_embeddings, cache: cache }
        outputs: { logits: logits, present: cache.next }
    condition: continue
    max_iterations: max_output_tokens
    carried: [{ cell: cache, next: cache.next }]
```

Preprocessing, vision, and initial embedding are root-prefix steps and therefore run once.
Only the decoder body runs per generated token.

### Diffusion

```yaml
steps:
  - kind: loop
    setup:
      # Schedule, timesteps, and scalar scales are ONNX constant components, so
      # the solver reads its sigmas from the graph instead of runtime config.
      - { kind: invoke, component: diffusion_schedule, inputs: {},
          outputs: { schedule: diffusion.schedule } }
      - { kind: invoke, component: diffusion_timesteps, inputs: {},
          outputs: { schedule: diffusion.timesteps } }
      - { kind: invoke, component: latent_row_shape, inputs: {},
          outputs: { shape: diffusion.latent_row_shape } }
      # Counter-based RNG: one private stream per row, seeded by the request.
      - { kind: invoke, component: latent_noise,
          inputs: { seed: request.seed, offset: package.rng_offset,
                    row_shape: diffusion.latent_row_shape },
          outputs: { noise: diffusion.noise, next_offset: diffusion.rng_offset } }
      - { kind: invoke, component: text_encoder,
          inputs: { input_ids: request.input_ids },
          outputs: { encoder_hidden_states: conditioning.hidden_states } }
      - { kind: invoke, component: text_encoder,
          inputs: { input_ids: request.negative_input_ids },
          outputs: { encoder_hidden_states: conditioning.unconditional } }
      - { kind: invoke, component: history_initializer,
          inputs: { reference: diffusion.noise },
          outputs: { zeros: diffusion.initial_history } }
    steps:
      - { kind: invoke, component: schedule_lookup,
          inputs: { schedule: diffusion.timesteps, step: loop.iteration },
          outputs: { timestep: diffusion.timestep } }
      # Classifier-free guidance is two denoiser invocations, not a doubled batch.
      - { kind: invoke, component: denoiser,
          inputs: { sample: latent_state, timestep: diffusion.timestep,
                    encoder_hidden_states: conditioning.unconditional },
          outputs: { noise_pred: denoiser.unconditional } }
      - { kind: invoke, component: denoiser,
          inputs: { sample: latent_state, timestep: diffusion.timestep,
                    encoder_hidden_states: conditioning.hidden_states },
          outputs: { noise_pred: denoiser.conditional } }
      - { kind: invoke, component: guidance_combine,
          inputs: { unconditional: denoiser.unconditional,
                    conditional: denoiser.conditional,
                    scale: request.guidance_scale },
          outputs: { estimate: denoiser.estimate } }
      - { kind: invoke, component: solver_step,
          inputs: { sample: latent_state, step: loop.iteration,
                    schedule: diffusion.schedule, estimate: denoiser.estimate,
                    history: history },
          outputs: { next_state: latent.body, next_history: history.body } }
      - { kind: emit, value: denoiser.estimate, output: noise_estimate, mode: append }
      - { kind: emit, value: latent.body, output: latent_trajectory, mode: append }
    max_iterations: request.max_iterations
    iteration:
      value: loop.iteration
      contract: { dtype: int64, shape: [batch] }
    carried:
      - { cell: latent_state, next: latent.body }
      - { cell: history, next: history.body }
  - { kind: invoke, component: tensor_scale,
      inputs: { tensor: latent_state, scale: diffusion.decoder_scale },
      outputs: { scaled: diffusion.decoder_input } }
  - { kind: invoke, component: vae_decoder,
      inputs: { latent: diffusion.decoder_input },
      outputs: { image: vae.image } }
  - { kind: emit, value: latent_state, output: latent, mode: replace }
  - { kind: emit, value: vae.image, output: image, mode: replace }
  - { kind: emit, value: diffusion.rng_offset, output: rng_offset, mode: replace }
```

Conditioning, latent sampling, and VAE decoding are structural: they sit outside the
loop body and therefore run once. Only the denoiser, guidance, and solver run per step.

Carried state is declared under `state`, where each cell names the value that
initializes it (`latent_state` ← `diffusion.noise`, `history` ←
`diffusion.initial_history`). Nothing about the loop is expressed as a phase or a
strategy; frequency falls out of where a step is nested.

#### Policy components

The producer emits the non-network parts of the pipeline as real ONNX graphs so the
runtime never has to reimplement scheduler math:

| Component | Ports | Purpose |
|---|---|---|
| `diffusion_schedule` / `diffusion_timesteps` | → `schedule` | Sigma schedule and timestep table baked in as initializers, so the solver reads its constants from the graph rather than from runtime config. |
| `decoder_input_scale` | → `value` | Build-time scalar such as `1 / vae_scaling_factor`. |
| `latent_row_shape` | → `shape` | Per-row latent shape consumed by the noise sampler. |
| `schedule_lookup` | `schedule`, `step` → `timestep` | Gathers this step's timestep from the table. |
| `latent_noise` (`onnx-genai.counter-rng@1`) | `seed`, `offset`, `row_shape` → `noise`, `next_offset` | Counter-based Box–Muller normals. Each row draws only from its own seed, so a row's noise does not depend on its batch position, and the advanced counter is returned so the caller can persist it. |
| `history_initializer` | `reference` → `zeros` | Shape-following zero initializer for solver history. |
| `guidance_combine` (`onnx-genai.guidance-combine@1`) | `unconditional`, `conditional`, `scale` → `estimate` | `uncond + scale * (cond - uncond)` with a per-row scale. |
| `tensor_scale` | `tensor`, `scale` → `scaled` | Applies `init_noise_sigma` or the VAE scale. Emitted only when the factor is not 1.0, so no identity multiplies appear in the graph. |
| `solver_step` (`onnx-genai.solver-step@1`) | `sample`, `estimate`, `history`, `step`, `schedule` → `next_state`, `next_history` | The scheduler update. Euler binds `estimate` to its `derivative` port and leaves the history ports unbound; DPM++ 2M carries the previous `x0` estimate as ordinary loop state and masks itself down to first order on the first and last steps. |

Only components with a stable cross-runtime meaning carry a `contract` id; the constant
and reshaping helpers are plain ONNX graphs identified structurally by their ports.

#### Why guidance is two invocations

Classifier-free guidance is conventionally implemented by concatenating the
conditional and unconditional batches and running the denoiser once. The workflow IR
declares batch semantics through `batch_layout`, which has no kind meaning "k rows per
request", so a doubled batch cannot be described truthfully — the runtime would be
unable to attribute a row to a request. Two invocations of the same component plus an
explicit `guidance_combine` keeps every tensor `request_aligned` and leaves batching
decisions to the runtime.

#### Append-mode outputs

`mode: append` concatenates chunks along the last axis, so an accumulating output must
name that axis with a symbol of its own (`noise_estimate_width`, not `width`).
Reusing the per-step symbol would bind the same symbol to both the chunk width and the
accumulated width and fail validation.
