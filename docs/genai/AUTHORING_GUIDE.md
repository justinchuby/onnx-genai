# Inference Metadata Authoring Guide (`v1`)

This guide shows how to author or programmatically generate self-contained,
validated `inference_metadata.yaml` (or `.json`) documents for every major model
archetype: single-pass encoders, autoregressive LLMs (full KV, hybrid
sliding-window + attention sinks, SSM/recurrent, compressed attention, quantized
KV), edge/static-shape accelerators, multimodal/audio/video/diffusion pipelines,
and speculative decoding.

For the normative contract, see
[`INFERENCE_METADATA_DECISIONS.md`](INFERENCE_METADATA_DECISIONS.md).
For the JSON Schema, see
[`schema/inference_metadata.schema.json`](../../schema/inference_metadata.schema.json).

---

## Core principles

1. **Single unified `v1` schema**: Stamp `schema_version: v1`. Every core struct
   enforces `deny_unknown_fields`, so typos and unsupported fields fail closed at
   load time.
2. **Self-contained documents**: Semantic fields (`scope`, `recurrence`, `stage`,
   `role`, `source`) are emitted explicitly so a package never depends on
   implicit runtime defaults.
3. **One graph ABI (`pipeline.workflow`)**: Component ports, state groups, and
   steps are the sole source of truth. Use canonical ONNX dtype names (`float16`,
   `bfloat16`, `float32`, `float8_e4m3fn`, `int64`, `bool`, ...).
4. **Zero per-layer boilerplate**: Author layer-indexed state once with
   `port_templates`, `Invoke.state_groups`, and `Loop.carried_groups`. At load
   time, `WorkflowSpec::expand_state_groups()` deterministically expands them
   into canonical explicit ports, state cells, zero-literal seeds, and loop
   carries, and runtimes compile the expanded graph once into a zero-overhead
   execution index.
5. **No runtime policy in metadata**: Memory budgets, execution providers, cache
   eviction capacities, chunked-prefill schedules, and lease TTLs belong to the
   runtime, never the package.

---

## 1. Single-Component Model (Encoder / Embedding / Classifier / Reranker)

```yaml
schema_version: v1
pipeline:
  workflow:
    inputs:
      input_ids:
        contract: { dtype: int64, shape: [batch, sequence], batch_layout: { kind: request_aligned, axis: 0 } }
        role: { kind: runtime, version: "1.0", role: prompt_tokens }
        source: { kind: request }
    outputs:
      embeddings:
        contract: { dtype: float32, shape: [batch, sequence, 768], batch_layout: { kind: request_aligned, axis: 0 } }
        role: tensor
        stage: pre_adapter
    components:
      encoder:
        implementation: { kind: onnx, artifact: encoder.onnx }
        ports:
          inputs:
            input_ids: { dtype: int64, shape: [batch, sequence], batch_layout: { kind: request_aligned, axis: 0 } }
          outputs:
            embeddings: { dtype: float32, shape: [batch, sequence, 768], batch_layout: { kind: request_aligned, axis: 0 } }
    steps:
      - kind: invoke
        component: encoder
        inputs: { input_ids: input_ids }
        outputs: { embeddings: out.embeddings }
      - kind: emit
        value: out.embeddings
        output: embeddings
        mode: replace
```

---

## 2. Autoregressive Decoder LLM (Compact `port_templates` + Hybrid / Quantized State)

Use `port_templates` with `layers: { kind: range, start, count }` or
`{ kind: explicit, indices: [...] }`, omit `initializer` to auto-synthesize
typed zero seeds, and wire entire groups with `state_groups` and
`carried_groups`.

This single 75-line document defines a hybrid 32-layer model combining
full-attention FP8-quantized KV layers, per-group sliding-window attention with
attention sinks (StreamingLLM), and recurrent/SSM layers:

```yaml
schema_version: v1
hardware_requirements:
  weight_memory_mb: 1800
  max_activation_memory_mb: 192
  static_shapes_only: false
  required_dtypes: [float16]
  beneficial_dtypes: [float8_e4m3fn]
pipeline:
  workflow:
    inputs:
      request.input_ids:
        contract: { dtype: int64, shape: [batch, sequence], batch_layout: { kind: request_aligned, axis: 0 } }
        role: { kind: runtime, version: "1.0", role: prompt_tokens }
        source: { kind: request }
      request.max_iterations:
        contract: { dtype: int64, shape: [1] }
        role: { kind: runtime, version: "1.0", role: max_iterations }
        source: { kind: request }
        required: false
        default: 256
      package.sequence_capacity:
        contract: { dtype: int64, shape: [1] }
        role: { kind: opaque }
        source: { kind: literal }
        required: false
        default: 4096
      package.active:
        contract: { dtype: bool, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
        role: { kind: opaque }
        source: { kind: literal }
        required: false
        default: true
      package.done:
        contract: { dtype: bool, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
        role: { kind: opaque }
        source: { kind: literal }
        required: false
        default: false
      package.accepted_len:
        contract: { dtype: int64, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
        role: { kind: opaque }
        source: { kind: literal }
        required: false
        default: 0
    outputs:
      tokens:
        contract: { dtype: int64, shape: [batch, sequence], batch_layout: { kind: request_aligned, axis: 0 } }
        role: tokens
        stage: pre_adapter
    components:
      decoder:
        implementation: { kind: onnx, artifact: decoder.onnx }
        contract: { id: onnx-genai.autoregressive-decode, version: "1.0" }
        ports:
          inputs:
            input_ids: { dtype: int64, shape: [batch, sequence], batch_layout: { kind: request_aligned, axis: 0 } }
          outputs:
            logits: { dtype: float16, shape: [batch, sequence, vocab], batch_layout: { kind: request_aligned, axis: 0 } }
          roles: { input_ids: token_ids, logits: logits }
      token_policy:
        implementation: { kind: binding }
        contract: { id: onnx-genai.token-policy, version: "1.0" }
        ports:
          inputs:
            logits: { dtype: float16, shape: [batch, sequence, vocab], batch_layout: { kind: request_aligned, axis: 0 } }
          outputs:
            token: { dtype: int64, shape: [batch, sequence], batch_layout: { kind: request_aligned, axis: 0 } }
            active: { dtype: bool, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
            done: { dtype: bool, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
            accepted_len: { dtype: int64, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
    state:
      sequence:     { contract: { dtype: int64, shape: [batch, sequence], batch_layout: { kind: request_aligned, axis: 0 } }, scope: invocation, initializer: request.input_ids, recurrence: { kind: bounded, axis: 1, max: package.sequence_capacity } }
      active:       { contract: { dtype: bool,  shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }, scope: invocation, initializer: package.active,       recurrence: { kind: invariant } }
      done:         { contract: { dtype: bool,  shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }, scope: invocation, initializer: package.done,         recurrence: { kind: invariant } }
      accepted_len: { contract: { dtype: int64, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }, scope: invocation, initializer: package.accepted_len, recurrence: { kind: invariant } }
    serving:
      active: active
      done: done
      accepted_len: accepted_len
      state_service:
        groups:
          full_kv:
            kind: full_attention
            sequence_axis: 2
            layout: bnsh
            aliasing: permitted
            quantization: { dtype: float8_e4m3fn, group_size: 64, symmetric: true }
            port_templates:
              decoder:
                - input: "past_key_values.{layer}.key"
                  output: "present.{layer}.key"
                  role: key
                  contract: { dtype: float16, shape: [batch, 8, sequence, 128], batch_layout: { kind: request_aligned, axis: 0 } }
                  recurrence: { kind: invariant }
                  layers: { kind: explicit, indices: [3, 7, 11, 15] }
                - input: "past_key_values.{layer}.value"
                  output: "present.{layer}.value"
                  role: value
                  contract: { dtype: float16, shape: [batch, 8, sequence, 128], batch_layout: { kind: request_aligned, axis: 0 } }
                  recurrence: { kind: invariant }
                  layers: { kind: explicit, indices: [3, 7, 11, 15] }
          sliding_kv:
            kind: sliding_attention
            properties: { kind: sliding_attention, window_size: 4096, sink_tokens: 4 }
            sequence_axis: 2
            layout: bnsh
            aliasing: permitted
            port_templates:
              decoder:
                - input: "past_key_values.{layer}.key"
                  output: "present.{layer}.key"
                  role: key
                  contract: { dtype: float16, shape: [batch, 8, sequence, 128], batch_layout: { kind: request_aligned, axis: 0 } }
                  recurrence: { kind: invariant }
                  layers: { kind: explicit, indices: [0, 1, 2, 4, 5, 6] }
                - input: "past_key_values.{layer}.value"
                  output: "present.{layer}.value"
                  role: value
                  contract: { dtype: float16, shape: [batch, 8, sequence, 128], batch_layout: { kind: request_aligned, axis: 0 } }
                  recurrence: { kind: invariant }
                  layers: { kind: explicit, indices: [0, 1, 2, 4, 5, 6] }
    steps:
      - kind: loop
        continue_when: active
        max_iterations: request.max_iterations
        termination: generation_eos
        carried:
          - { cell: sequence, next: step.token }
          - { cell: active, next: body.active }
          - { cell: done, next: body.done }
          - { cell: accepted_len, next: body.accepted_len }
        carried_groups: [full_kv, sliding_kv]
        steps:
          - kind: invoke
            component: decoder
            inputs: { input_ids: sequence }
            outputs: { logits: step.logits }
            state_groups: [full_kv, sliding_kv]
          - kind: invoke
            component: token_policy
            inputs: { logits: step.logits }
            outputs: { token: step.token, active: body.active, done: body.done, accepted_len: body.accepted_len }
          - kind: emit
            value: step.token
            when: active
            output: tokens
            mode: append
```

---

## 3. Edge Serving, NPU Static Specialization, & Keyed Weight Containers

**Prefer one symbolic ONNX graph for all EPs.** Portable packages should keep
symbolic dimensions (`batch`, `sequence`, `past_seq`) and `state_service` KV
contracts so dynamic EPs (CPU, CUDA, Metal) get continuous batching and paged
KV while static-only EPs (Qualcomm QNN, Intel NPU, Apple ANE) specialize the
same symbolic graph into fixed shape buckets and static KV buffers at EP compile
time (see [`EP_PLUGIN_ABI.md`](../architecture/EP_PLUGIN_ABI.md#2-shape-specialization--one-model-for-all-eps-rule)).

When shipping an explicitly pre-specialized static-shape or edge package:

- Declare fixed-capacity KV buffers via `update: { kind: indexed_scatter, write_indices: ..., capacity: ..., write_indices_ports: ... }` (see `examples/inference_metadata/catalogue/18-static-cache-indexed-scatter.yaml`) and `PortRole::ValidTokens` / `padding.valid_lengths` for bucketed sequence inputs.
- Declare static footprint bounds in `hardware_requirements`:
  - `weight_memory_mb`: static parameter footprint in MiB.
  - `max_activation_memory_mb`: static peak scratch/activation bound in MiB.
  - `static_shapes_only: true`: optional distribution hint when every graph is already exported with fixed extents or fixed-capacity buffers.
- Bind external GGUF or SafeTensors weight containers directly via top-level `graph_weights`:
  ```yaml
  graph_weights:
    decoder.onnx:
      - path: weights/model.gguf
        format: gguf
  ```
- For compressed-attention architectures (MLA / CSA), use `kind: compressed_attention` with open integer `ratio` and explicit `indexed: true | false`:
  ```yaml
  properties:
    kind: compressed_attention
    ratio: 4
    record_format: fp8_e4m3_block64
    indexed: true
  ```

---

## 4. Multimodal, Audio, Video, Diffusion, & World Models

All modalities share the same workflow IR:

- **Vision / VLM / Video**: Declare typed `preprocessing.image` / `preprocessing.video` programs and bind inputs with `role: { kind: runtime, version: "1.0", role: media }` or `video_media`, `num_frames`, `fps`. Use `batch_layout: { kind: token_packed, axis: 0, levels: [...] }` for ragged patch/frame sequences without padding waste, and `value_range: zero_to_one | negative_one_to_one | zero_to_255` on image/video outputs.
- **Audio / Speech / Realtime**: Declare `preprocessing.audio` and `outputs.<name>.media` (`container: wav | raw`, `encoding: pcm_s16_le | pcm_f32_le`, `sample_rate_hz`, `channels`, `delivery: buffered | streaming`). For duplex/realtime models, attach a `profiles.<name>.realtime` contract.
- **Diffusion / Flow Matching**: Use `batch_layout: { kind: request_expanded, axis: 0, factor: 2 }` for classifier-free guidance (CFG) and a `kind: loop` over the denoiser component with `iteration` induction values.
- **Action / World Models**: Use `RuntimeInputRole` (`action_input`, `action_domain_id`, `action_chunk_size`, `condition_frame_indices`) and `WorkflowOutputRole::Action` / `Video`.

See the 25 runnable reference packages in [`examples/inference_metadata/catalogue/`](../../examples/inference_metadata/catalogue/README.md).

---

## 5. Speculative Decoding

Top-level `speculative:` declares the exact proposer/verifier ABI without
model-family heuristics. Supported `proposal_execution` shapes:

| `proposal_execution.kind` | Technique |
| --- | --- |
| `block` | Independent draft model or self-speculative parallel block |
| `chained` | Autoregressive drafter / EAGLE-3 (with `recurrent` or `folded_carry_output` + `token_embedding`) |
| `mtp` | Multi-Token Prediction heads (`bsh` / `bshc`, `weights`, `ProposalLocal` / `AcceptedPrefix` state) |
| `dflash_flat_block` | DFlash parallel block diffusion drafter (`version: "1"` / `"2"`) |
| `candidate_tree` | Branching tree speculation (Medusa / EAGLE-2 / Sequoia via parent pointers or ancestor mask) |

Always list every state cell that must roll back together in `rollback_state`
and link coupled hybrid groups (e.g., attention KV + SSM + causal conv) via
`capabilities.cascade`.

### Supporting Continuous Batching & Speculative Decoding ON/OFF in One Package

One ONNX artifact and one `inference_metadata.yaml` can run with both features
enabled or disabled at runtime (including per request):

- **Continuous batching (ON / OFF)**: Declare symbolic `batch` dimensions with
  `batch_layout: { kind: request_aligned, axis: 0 }` and a `serving` block
  (`active`, `done`, `accepted_len`, `state_service.groups`). Never encode
  batching enablement in metadata — the runtime switches the same loop between
  `IterationPolicy::SingleToken` (off) and `IterationPolicy::ContinuousBatch`
  (on).
- **Speculative decoding (ON / OFF)**: Keep `pipeline.workflow` as the ordinary
  target autoregressive decoder loop (with `capabilities.rollback_positions`,
  `snapshot`, and `cascade` on its `state_service` groups), register the
  proposer under `components`, and declare compatibility under top-level
  `speculative:`. Because `speculative:` declares compatibility and rollback
  bounds rather than mandatory enablement, the runtime runs plain decoding
  (`SpeculativeMode::None` / `IterationPolicy::SingleToken`) when off and
  speculative verification (`IterationPolicy::SpeculativeBlock`) when on.
- **Avoid hardwiring `proposer -> verifier` into root `steps`** if you want
  speculation toggleable off; keep the root workflow as the standard target loop
  (or expose the standalone target loop under `pipeline.additional_workflows`).

---

## 6. Generating Metadata Programmatically (Rust Builder API)

Exporters and model-packaging tools should use `onnx_genai_metadata::builder`
instead of assembling untyped YAML/JSON maps by hand. Every document emitted by
`MetadataBuilder` is self-contained, expands templates, and passes
`validate_metadata` before serialization:

```rust
use std::num::NonZeroUsize;
use onnx_genai_metadata::{
    HardwareRequirements, LayerIndices, MetadataBuilder, ShapeRecurrence,
    StateAliasing, StateGroupBuilder, StateQuantizationContract,
    StateQuantizationDType, TensorContract, WorkflowBuilder, dim_fixed, dim_sym,
};

let kv_contract = TensorContract::new(
    "float16",
    [dim_sym("batch"), dim_fixed(8), dim_sym("sequence"), dim_fixed(128)],
)
.request_aligned(0);

let full_kv = StateGroupBuilder::full_attention("bnsh")
    .aliasing(StateAliasing::Permitted)
    .quantization(StateQuantizationContract {
        dtype: StateQuantizationDType::Float8E4m3fn,
        group_size: NonZeroUsize::new(64),
        symmetric: true,
    })
    .kv_pair_templates(
        "decoder",
        LayerIndices::Range { start: 0, count: 32 },
        "past_key_values.{layer}.key",
        "present.{layer}.key",
        "past_key_values.{layer}.value",
        "present.{layer}.value",
        kv_contract,
        ShapeRecurrence::Invariant,
    )
    .build();

let workflow = WorkflowBuilder::autoregressive_decoder(
    "decoder.onnx",
    "float16",
    [("full_kv".into(), full_kv)],
)
.build()?;

let yaml = MetadataBuilder::new()
    .hardware_requirements(HardwareRequirements {
        weight_memory_mb: Some(1800.0),
        max_activation_memory_mb: Some(192.0),
        static_shapes_only: Some(false),
        ..Default::default()
    })
    .workflow(workflow)
    .to_yaml()?;
```

---

## 7. Forward Evolution & Custom Extensions

Core `v1` enforces `deny_unknown_fields` on every core struct so typos fail
immediately. To introduce new domain features, accelerator hints, or future
algorithms **without** breaking older readers or bumping a linear core minor
version, attach reverse-DNS extensions (`org.onnx.*` or `com.<vendor>.*`) with
explicit `requirement: required | ignorable`:

- **`requirement: ignorable`**: Advisory hints (for example edge NPU/CoreML
  compilation hints or future optional task profiles). Older readers safely skip
  them and compute the exact same `semantic_identity`.
- **`requirement: required`**: Mandatory semantics. Readers that do not
  explicitly admit the exact `(id, version)` pair fail closed with an actionable
  diagnostic before allocating sessions or buffers.

```yaml
schema_version: v1
extensions:
  com.example.edge-metadata:
    version: "1.0"
    requirement: ignorable
    config:
      target_npu: hexagon_v79
profiles:
  future_task:
    kind: spatial_audio
    version: "1.0"
    requirement: ignorable
    config:
      ambisonic_order: 3
pipeline:
  workflow:
    inputs:
      input_ids:
        contract: { dtype: int64, shape: [batch, sequence], batch_layout: { kind: request_aligned, axis: 0 } }
        role: { kind: runtime, version: "1.0", role: prompt_tokens }
        source: { kind: request }
    outputs:
      embeddings:
        contract: { dtype: float32, shape: [batch, sequence, 768], batch_layout: { kind: request_aligned, axis: 0 } }
        role: tensor
        stage: pre_adapter
    components:
      encoder:
        implementation: { kind: onnx, artifact: encoder.onnx }
        extensions:
          com.apple.ane-hint:
            version: "1"
            requirement: ignorable
            config:
              compute_units: cpu_and_ne
        ports:
          inputs:
            input_ids: { dtype: int64, shape: [batch, sequence], batch_layout: { kind: request_aligned, axis: 0 } }
          outputs:
            embeddings: { dtype: float32, shape: [batch, sequence, 768], batch_layout: { kind: request_aligned, axis: 0 } }
    steps:
      - kind: invoke
        component: encoder
        inputs: { input_ids: input_ids }
        outputs: { embeddings: out.embeddings }
      - kind: emit
        value: out.embeddings
        output: embeddings
        mode: replace
```

For future state-group or speculative algorithms that need custom structured
parameters under a `required` runtime contract, use
`StateGroupProperties::Extension` (`kind: extension, identity, version, config`)
or `SpeculativeProposalExecution::Extension` (`kind: extension, identity,
version, config`).

