# The canonical single-decoder package

A single decoder is **not a special package shape**. It is a
`pipeline.workflow` with one ONNX component, declared with exactly the
constructs a multi-component workflow uses. There is no `model.io`, no
runtime lowering, and no compatibility path: a package that does not declare a
workflow does not load.

This page is the authoring reference for producing such a package — including
for republishing packages already on a model hub.

## The shape, in one picture

```yaml
schema_version: v1
model:
  max_sequence_length: 4096      # optional; model facts, never port names
pipeline:
  workflow:
    manifest: {}

    inputs:
      request.input_ids:          # the prompt
        contract: {dtype: int64, shape: [batch, sequence],
                   batch_layout: {kind: request_aligned, axis: 0}}
        role: {kind: runtime, version: '1.0', role: prompt_tokens}
        source: {kind: request}
        required: true
      request.max_iterations:     # generation bound
        contract: {dtype: int64, shape: [1]}
        role: {kind: runtime, version: '1.0', role: max_iterations}
        source: {kind: request}
        required: false
        default: 4096             # an optional input MUST carry a default

    outputs:
      tokens:
        contract: {dtype: int64, shape: [batch, sequence],
                   batch_layout: {kind: request_aligned, axis: 0}}
        role: tokens
        family: { kind: materialized }
        stage: pre_adapter

    components:
      decoder:                    # the name is yours; recognition is structural
        implementation: {kind: onnx, artifact: model.onnx}
        ports:
          inputs:  {input_ids: {...}, attention_mask: {...}, position_ids: {...},
                    past_key_values.0.key: {...}, past_key_values.0.value: {...}}
          outputs: {logits: {...}, present.0.key: {...}, present.0.value: {...}}
          roles:                  # what each port MEANS
            input_ids: token_ids
            attention_mask: attention_mask
            position_ids: position_ids
            logits: logits
      token_policy:               # implemented by the runtime, not by a graph
        implementation: {kind: binding}
        contract: {id: onnx-genai.token-policy, version: '1.0'}
        ports:
          inputs:  {logits: {...}}
          outputs: {token: {...}, active: {...}, done: {...}, accepted_len: {...}}

    state: {...}                  # one cell per graph state tensor
    serving:
      active: active
      done: done
      accepted_len: accepted_len
      state_service:
        groups:
          decoder_kv:             # the cache, and the aliases that reach it
            kind: full_attention
            sequence_axis: 2
            layout: head_major_bnsh
            aliasing: permitted   # or forbidden / required
            ports:
              decoder:
                decoder_kv.0000: {input: past_key_values.0.key,
                                  output: present.0.key, role: key, layer: 0}
                decoder_kv.0001: {input: past_key_values.0.value,
                                  output: present.0.value, role: value, layer: 0}

    steps:
      - kind: loop
        termination: generation_eos
        continue_when: active
        max_iterations: request.max_iterations
        steps:
          - {kind: invoke, component: decoder, inputs: {...}, outputs: {...}}
          - {kind: invoke, component: token_policy, inputs: {...}, outputs: {...}}
          - {kind: emit, value: step.token, output: tokens, mode: append, when: active}
        carried: [...]
```

Do not hand-write this. See [Converting a package](#converting-a-package).

## The five rules

1. **Roles name ports; the graph owns their shapes.** A runtime never guesses a
   port from its spelling. `ports.roles` maps a port to what it *means*
   (`token_ids`, `inputs_embeds`, `attention_mask`, `position_ids`, `logits`,
   `hidden_states`, `encoder_hidden_states`, `audio_features`). A package may
   name its ports anything — `tests/fixtures/tiny-llm-explicit-io/` exists to
   prove exactly that.

2. **State lives in a `state_service` group, once.** The group's per-component
   aliases carry `input` (the `past` port), `output` (the `present` port),
   a typed `role` and `layer`. Dense caches use `key|value|combined`;
   compressed attention uses `compressed_kv|compression_carry|index_key|
   index_carry`. The `layer` index is what preserves the
   graph's own layer order — port names live in a map whose key order is
   lexicographic, which would otherwise place layer 10 between layers 1 and 2.

3. **A fixed-capacity cache is declared once, as a fixed-capacity cache.** Use
   `update: {kind: indexed_scatter, write_indices_ports, kv_length_ports,
   capacity}`. Do **not** also describe its buffers as growing past/present
   pairs — the runtime reads the absence of growing pairs as "this cache does
   not grow", and a package claiming both gets a paged cache addressed with the
   wrong discipline.

4. **The token policy is a `binding`.** Sampling, stopping, logprobs and KV
   commit are the runtime's, and the workflow says so by declaring a component
   with the contract `onnx-genai.token-policy` and no artifact. This is what
   lets a single decoder keep the rich Rust sampler, paged KV, sessions and
   speculative decode — none of which has an in-graph representation.

5. **Declare semantics once, where they belong.** The schema version selects
   core workflow conformance. An optional semantic module names its exact
   identity and version at its typed declaration; there is no manifest
   capability list to keep in sync.

## Compressed attention state

Packages using the following vocabulary declare `schema_version: v1.8` or
newer. This fail-closed floor is core conformance, not a model/vendor capability
flag; packages without compressed state need not opt in.

Compressed records and fixed compressor carries are separate groups because
they have different update disciplines:

```yaml
compressed_records.2:
  kind: compressed_attention
  properties: {kind: compressed_attention, ratio: ratio4,
               record_format: fp8_e4m3_block64, recurrence: standard}
  sequence_axis: 1
  layout: batch_record_feature
  update: {kind: append}
  ports:
    decoder:
      kv:    {input: past_compressed_kv.2, output: present_compressed_kv.2,
              role: compressed_kv, layer: 2}
      index: {input: past_index_key.2, output: present_index_key.2,
              role: index_key, layer: 2}
compressed_carries.2:
  kind: compressed_attention
  properties: {kind: compressed_attention, ratio: ratio4,
               record_format: fp8_e4m3_block64, recurrence: standard}
  layout: batch_carry_slot_stream_feature
  update: {kind: replace}
  ports:
    decoder:
      kv:    {input: past_compression_carry.2, output: present_compression_carry.2,
              role: compression_carry, layer: 2}
      index: {input: past_index_carry.2, output: present_index_carry.2,
              role: index_carry, layer: 2}
```

Ratio-128 uses `record_format: f32` and omits both index roles. Record state is
governed at `floor(max_context / ratio)` using the declared record axis; carries
are charged at their fixed graph shape. Each state cell declares its request
batch axis. Carries have no sequence axis and are copied/restored atomically:
rank-1 and higher tensors are never prefix-sliced, rank-0 state is rejected as
non-row-scoped, and unsupported strided storage fails closed. Snapshot,
rollback, fork, and non-zero rewind are legal only when every involved group
declares the capability.
Native CPU validates each past→present record transition against that same
descriptor before committing it: batch, dtype, record layout/width, layer axis,
monotonic cursor, and exact `floor(token_length / ratio)` must all agree. A
typed rejection preserves the prior session state. Native CUDA exposes the same
refusal type publicly and declines before provider/VMM construction until the
draft child loader implements the device-owned state lifecycle.

## Conversations

A package's turns are a conversation only if the package says so. Declare it
once, in `pipeline.workflow.state`:

```yaml
    state:
      conversation:
        contract: {dtype: int64, shape: [batch, conversation_length],
                   batch_layout: {kind: request_aligned, axis: 0}}
        class: semantic
        scope: session
        initializer: request.input_ids
        recurrence: {kind: bounded, axis: 1, max: package.max_context}
        management: runtime
        release_boundary: session
        session:
          policy: exclusive
          continuation:
            kind: prompt_prefix
            prompt_input: request.input_ids
            tokens_output: tokens
```

Each turn's prompt becomes the conversation followed by the caller's tokens, and
the conversation then absorbs both that prompt and what the turn published. Every
input derived from the prompt — its length, the mask the state initializer builds
from it — is derived from the whole conversation, so a package whose prefill
starts from empty state needs no new graph to continue one. The `recurrence`
bound is the package's context limit and is enforced: a turn that would carry the
conversation past it is refused, naming the bound, rather than failing inside the
decoder graph. `session_state_lease` belongs in the manifest; §12.5a of
[the metadata decisions](INFERENCE_METADATA_DECISIONS.md) states the rules the
validator enforces.

**Which packages need it.** Only those the interpreter drives. A package
declaring the `binding` token policy of rule 4 is executed by the fused decode
core, whose paged KV sequence *is* the conversation. A native package declaring
that binding policy continues a conversation through the core's state owner. A package that ships ONNX policy
graphs instead has no such core, and without this declaration every turn of a
session restarts from its own prompt.

That is not hypothetical: it is what every migrated eleven-component decoder
package on the hub looked like. `Engine::create_session` now refuses a package
that publishes a token stream and declares no session state, so the omission
surfaces at the call that cannot be honoured rather than at the third turn — and
the refusal is typed, so a server answers it 409 rather than 500.

A `prompt_prefix` conversation is carried as tokens, so turn *N* re-prefills
every earlier turn: O(N²) over the conversation, against O(N) for a decode core
whose paged KV survives the turn. §12.5b of the metadata decisions states why a
package whose prefill starts from an empty cache has no cheaper option.

## End-of-generation tokens

A model may end a turn with one token and a message with another. Both stop it,
so tokenizer package facts declare an ordered set:

```yaml
schema_version: v1.2
package:
  tokenizer:
    special_tokens:
      eos_token_id: [200002, 200012] # e.g. <|eot|> and <|eom|>
```

Numeric ids are package/model facts. Token spellings, added-token mappings, and
chat templates remain in tokenizer assets; a runtime never rediscovers ids from
those assets.

Three things follow from declaring it here:

* **The package states its own stop values.** A package that ships no generation
  side files still stops correctly because metadata owns the numeric facts.
* **Every declared id terminates.** Not just the first. Keeping only one means
  generation runs past its end and emits control tokens as ordinary text — a
  silent failure that reads like the model rambling.
* **An explicit request value is an override, not another default.** When a
  request supplies `eos_token_id` or `eos_token_ids`, that set replaces the
  package default for that request. Workflow inputs with the `eos_token_ids`
  role receive the same effective set.

The runtime-bound `onnx-genai.token-policy` component implements termination
semantics for this package shape. A package that ships an ONNX termination
graph instead declares runtime-role EOS inputs for that graph; the graph
computes done/active state but does not own the ids.

## What "single decoder" means to the runtime

A package is a single decoder when its workflow has **exactly one ONNX
component** (components the runtime implements — `binding` — do not count) and
that component is structurally recognizable as a decoder: it consumes the
autoregressive sequence and either produces logits or owns attention state.

This is narrower than "has a decoder". A vision-language package has a
recognizable decoder among its encoder, projector and decoder components, and
is **not** a single decoder — it is a composite package driven by the generic
interpreter. Both execute a declared `pipeline.workflow`; what differs is which
executor implements the decode step, which is a backend choice beneath one
representation.

### One classification, two layers

`onnx_genai_metadata::classify_workflow` is the only place that question is
answered, for every caller. It reads the workflow once and reports two nested
layers:

| Layer | Accessor | Question | Evidence | Asked by |
|---|---|---|---|---|
| 1 | `is_single_decoder()` | does this workflow execute exactly one ONNX graph, and is that graph a decoder? | declared port `roles` | metadata `--shape`, server, CLI |
| 2 | `contracted_single_decoder()` | …*and* does that graph name the step this runtime registered an executor for? | layer 1 **plus** `onnx-genai.autoregressive-decode` | the engine loader |

Layer 2 is *defined* as layer 1 plus the contract, so "the loader chose the
fused decode core for a package the metadata layer calls composite" is not a
state the code can reach. Requiring layer 1 is not an extra safety gate: the
fused executor is driven by the resolved `DecoderAbi`, which is derived from
the declared roles and from nothing else, so a component naming the decode step
without them has no ABI to drive it.

`is_single_decoder_workflow` and `sole_decoder_component` remain as named views
onto the same classification. `decoder_recognizer_agreement.rs` pins all of it:
an exhaustive matrix over every workflow-declaring document in the repository —
top-level fixtures, catalogue examples and crate-local fixtures alike — a
coverage guard that walks the tree so a new fixture cannot skip the matrix, and
the adversarial shapes no fixture has: extra policy bindings, two decoders, a
contract with no roles, a binding wearing the decoder's roles, a composite whose
text head is decoder-shaped, and a 187-component package. `engine/load.rs`
asserts the same from the loader side, on the shapes where the loader's previous
scan disagreed with the metadata layer.

## Converting a package

```bash
# Rewrite a retired `model.io` block as the canonical workflow, in place.
cargo run -p onnx-genai-engine --bin migrate_model_io -- <package-dir>

# Report what would change, write nothing.
cargo run -p onnx-genai-engine --bin migrate_model_io -- --check <package-dir>

# A package whose ports were previously guessed from the graph: state them once.
cargo run -p onnx-genai-engine --bin migrate_model_io -- --abi ports.yaml <package-dir>
```

The tool reads the package's ONNX graph for its real port dtypes and ranks
rather than assuming them — a state tensor's rank differs by cache discipline,
and a contract that disagrees with the graph is rejected at load. It validates
the result before writing, so it never produces a package the runtime would
refuse.

It is deliberately **offline**. A runtime that repaired packages in memory would
mean the package on disk said one thing and the runtime executed another, which
is the second authoritative answer this design exists to prevent.

## Validating a package

```bash
# Full check: the document is valid AND every artifact it names is present.
cargo run -p onnx-genai-metadata --bin validate_metadata -- <package-dir>

# Document only — for checking metadata without downloading weights.
cargo run -p onnx-genai-metadata --bin validate_metadata -- \
    --metadata-only --shape <metadata.yaml>
```

`--metadata-only` is what a publisher needs: a hub package can be hundreds of
gigabytes, and requiring its weights before its metadata could be checked would
mean nobody checks metadata before uploading it.

`--shape` reports both layers of the shared classification. It has seven
possible answers, and the triage verdict for each. A *graph component* is one
the package ships an artifact for — an `onnx` component or an `adapter`; a
`binding` is a step the runtime implements and is not counted.

| Reported shape | What it means | Action |
|---|---|---|
| `single-decoder workflow` | one graph, recognized as a decoder by its roles, naming the decode contract | already canonical; the fused decode core covers it |
| `single-decoder workflow, no decode contract` | one graph, recognized as a decoder by its roles, but no component names `onnx-genai.autoregressive-decode` | already canonical, and it generates: the interpreter runs the declared loop as-is. Adding the contract only opts the package into the fused decode core |
| `composite workflow (N graph components)` | several graphs, executed by the interpreter | already canonical; confirm `N` is the number you expect |
| `one graph component, not a decoder` | one graph that decodes nothing: it consumes no autoregressive sequence, or it consumes one but produces no logits and owns no attention state — an encoder, a CTC head, a rollout step | already canonical for what it is; it is not a generation package and no decode step applies |
| `one graph component declaring the decode contract but no port roles` | contradictory: the step is named, but nothing says how to drive it | a producer error; declare the port roles |
| `workflow with no graph component` | a workflow whose every component is a `binding` | there is no artifact to execute; check this is really the package you meant to publish |
| `no workflow` | the document declares no `pipeline.workflow` | needs conversion |

## Republishing a hub package

1. `validate_metadata --metadata-only --shape` the *current* published
   `inference_metadata.yaml`. It answers three of the four questions at once:
   does it still parse, does it still validate, and what shape is it. Look the
   reported shape up in the table above.
2. If it needs conversion (`no workflow`, or a `model.io` rejection), run
   `migrate_model_io` against a local checkout of the package. The tool needs
   the ONNX artifact present to read port contracts, but not the weights of
   every variant — a single decoder's graph is enough.
3. Re-run `validate_metadata --metadata-only` on the result, then upload the
   metadata file as a new revision. Nothing else in the package changes:
   conversion rewrites how the graph ABI is *stated*, not the graph.
4. Pin the old revision in your release notes. The retired form does not load,
   so consumers on the old revision need a reason to move.

## Reference material

- `docs/genai/INFERENCE_METADATA_DECISIONS.md` §18.1 — why the block was
  removed and what replaced each key.
- `examples/inference_metadata/catalogue/` — 20 worked examples covering text
  decoders, VLMs, encoder-decoder, diffusion, hybrid state and speculative
  decoding.
- `tests/fixtures/tiny-llm/inference_metadata.yaml` — the smallest complete
  converted single decoder.
- `tests/fixtures/tiny-llm-scatter/` — the fixed-capacity variant.
- `crates/onnx-genai-metadata/tests/decoder_workflow_roundtrip.rs` — the
  property every converted package must satisfy.

## Published-package audit

Run against every package this repository references, on 2026-08-23. Reproduce
with:

```bash
curl -sSL "https://huggingface.co/api/models/<repo>" |
  python3 -c "import json,sys; d=json.load(sys.stdin); print(d['sha']); \
print([s['rfilename'] for s in d['siblings'] if 'inference_metadata' in s['rfilename'] \
or s['rfilename'].endswith('genai_config.json')])"
curl -sS "https://huggingface.co/<repo>/raw/<rev>/inference_metadata.yaml" -o meta.yaml
cargo run -p onnx-genai-metadata --bin validate_metadata -- --metadata-only --shape meta.yaml
```

| Repo | Revision audited | Metadata | Status |
|---|---|---|---|
| `justinchuby/sensenova-u1.5-8b-mot-onnx-canonical` | `541afaea12e85222766b694cccc30153ea6dd3c1` | `inference_metadata.yaml` | **Already canonical.** Declares `pipeline.workflow`, no `model.io`. Validates against this branch. Classified `composite workflow (186 graph components)`. **No action.** |
| `justinchuby/gemma-4-e2b-it-onnx` | `9bcf2cb1c2878b1c68a5f94db037272dfb278384` | 13 × `genai_config.json` (NF4, Q4_K_M, bf16, f16, openvino × cpu/cuda/webgpu) | **Re-export required for current nxrt.** This historical revision ships only foreign configuration; current nxrt has no GenAI-config importer or loading fallback. Publish native inference metadata with explicit workflow contracts. |

The table records the inspected historical revisions. Canonical packages remain
native; foreign-config-only revisions require a new native export. The retired
`model.io` fixture conversion does not establish support for foreign formats.

Third-party models this repository *consumes* (`Qwen/*`, `deepseek-ai/*`,
`moonshotai/*`, `zai-org/*`, `Microsoft/*` Foundry packages) are not ours to
republish. Where they ship only `genai_config.json` or HuggingFace checkpoints,
they need a native export before nxrt can load them; the old survey is not a
current compatibility promise.

### What this audit caught

Auditing the sensenova package surfaced a real defect, not just a clean bill of
health. Its 187-component workflow has exactly one component carrying
`token_ids`/`logits` roles — its text head — so a predicate that asked "does
this package have a recognizable decoder?" answered *yes* and would have routed
a 186-graph package to the fused single-graph executor, which cannot run the
other 185. Every vision-language package classified the same way.

The predicate now asks the question the phrase actually means: does this
workflow execute **one** ONNX graph? That reading lives in
`classify_workflow`, which every caller — metadata validation, the CLI, the
server and the engine loader — reads instead of scanning the components itself.
It is pinned by `decoder_workflow_roundtrip::a_multi_component_package_is_not_a_single_decoder`
and, exhaustively, by `decoder_recognizer_agreement.rs`, whose
`a_187_component_package_with_one_text_head_is_composite` reconstructs this
package's shape so the defect is covered in-repo. A published package was the
only place it would otherwise have shown up — no in-repo fixture has that shape.
