# Inference metadata

Inference metadata is a declarative package IR. Every package — including one that
ships a single ONNX file — expresses its executable graph ABI in exactly one place:
`pipeline.workflow`. Component ports and their roles, `invoke` bindings, state cells,
and `state_service` groups are the sole serialized truth about which port carries
what. `model:` holds package-wide baked facts (attention geometry, vocabulary and
length limits, MoE structure, sharding), not port names.

The flattened decode ABI a single-graph fast path wants is *derived* from that one
representation by `InferenceMetadata::decoder_io()`, never serialized separately.
The retired top-level `model.io` block no longer exists: a package declaring it is
refused at load with an error naming `migrate_model_io`, the offline conversion.
A single decoder is a workflow with one ONNX component, not a second package shape.

## Workflow boundary

`workflow.inputs` and `workflow.outputs` are named, typed package values. Every value
has a `TensorContract` with `dtype` and a required complete `shape`; the shape length
is the tensor rank. `shape: []` is a scalar. Fixed extents and named symbols constrain
dimensions, while each `Any` occurrence is independently unconstrained and never
implies equality with another `Any`. Serialized `rank` is rejected rather than
inferred or migrated. Inputs identify a versioned runtime role or remain opaque
application values. Outputs identify their role and whether they are pre- or
post-adapter.

## Components and graph

All packages declare `schema_version: v1` (the single unified `v1.0` core
contract; every core struct enforces `deny_unknown_fields`). `graph_weights`
declares an explicit mapping from package-relative ONNX graph paths to immutable
GGUF or SafeTensors containers:

```yaml
schema_version: v1
graph_weights:
  decoder.onnx:
    - path: weights/decoder.gguf
      format: gguf
      renames:
        container.parameter: decoder.parameter
```

Use `format: safetensors` for SafeTensors. Container keys retain their names
unless `renames` maps them to ONNX initializer names. The ONNX graph declares
external initializers with an omitted or empty `external_data.location`; their
dtype and shape must match the container exactly. An optional external length
must also match. Loading does not cast, transpose, reshape, or infer an architecture.
Packed quantized tensors require the graph's declared storage representation and
supported operators. A container alone does not supply an executable ONNX graph.

These bindings require the Native backend; explicit ORT selection is rejected.
All declared paths must resolve to regular files beneath the package root.
Bindings apply to decoder graphs, workflow components and MTP heads. Native
portable session state includes the declared containers' contents in its model
identity: relocating an unchanged package preserves identity, while changing a
container invalidates saved state.

`workflow.components` declares ONNX artifacts, native implementations, runtime bindings,
or manifest-pinned adapter ABIs with typed ports. Each contract declares an equivalence
class (`bitwise | distribution_preserving | semantic`, defaulting to `semantic`) that
decides whether the runtime may substitute an equivalent implementation on its own. The graph is recursive SSA control flow:

- `invoke` binds named values to component ports;
- `sequence` orders nodes;
- `loop` declares setup, body, condition, maximum iterations, induction value, and
  carried state;
- `branch` selects one case and exports only declared phi results/effect joins;
- `emit` publishes streaming or final package outputs.

`transfer` is internal lowered IR only: the planner introduces it when it assigns
placement, and metadata must not serialize one.

There are no strategies or phases. Control-flow location defines lifecycle. Policy
math—sampling, termination, scheduler/solver steps, masked updates, speculative
acceptance, and state updates—is supplied as ONNX components.

## Effects, state, and serving

State cells have typed contracts, invocation/session scope, an initializer ValueRef,
and explicit loop recurrence. A cell bound to a runtime state service group declares
`management: runtime` and a `release_boundary`; ordinary tensors use SSA liveness.
To eliminate per-layer KV boilerplate, a state group may declare `port_templates`
(with `layers: { kind: range, start, count }` or `{ kind: explicit, indices }`)
and wire them concisely via `Invoke.state_groups` and `Loop.carried_groups`;
`WorkflowSpec::expand_state_groups()` materializes the canonical explicit ports,
state cells, bindings, and loop carries idempotently at load time.
Reads, writes, RNG, and emits thread linear effect tokens through declared effect
domains, each carrying an independent `retry` class and `speculation_safety` bound.
Session state is lease-protected. Serving contracts declare generic admission,
compaction, row activity, and accepted length without model-family logic and without
any serialized row identity — state groups declare semantic kind, geometry, graph ABI
`aliasing`, reuse, and rollback/snapshot/fork bounds, never a storage mode or
runtime policy (cache eviction capacities, chunked-prefill schedules, and lease TTLs
live on the runtime). Parameterized state properties such as
`compressed_attention.compression_ratio` accept any positive integer alongside an
explicit `indexed: bool` flag.

Top-level `adapters` migrates the durable `InferenceMetadata.adapters` and
`LoraTargetManifest` contracts from LoRA PRs #318/#374 into
`onnx-genai.adapters@1`. It supports PEFT+safetensors and ORT `.onnx_adapter`
sources, an authoritative architecture-neutral target manifest, Phase-1 optional
graph inputs, Phase-2 segment routing generalized to ordered composition, exact
SHA-256 verification, and identity-free request-aligned selection that compacts with
every other row-scoped value. The
normative ABI and reuse/adapt/retire matrix are specified in
[WORKFLOW_POLICY_COMPONENTS.md](../WORKFLOW_POLICY_COMPONENTS.md#parameter-adapters-lora).

## Manifest and validation

The required manifest pins IR, ONNX opset, adapter ABI, and capability
versions. Capabilities are derived from used features and checked at load. Unknown,
unsupported, unresolved, unordered, or ill-typed documents fail before execution.

Policy artifact port contracts and minimal workflows are specified in
[WORKFLOW_POLICY_COMPONENTS.md](../WORKFLOW_POLICY_COMPONENTS.md). The normative contract
is [INFERENCE_METADATA_DECISIONS.md](INFERENCE_METADATA_DECISIONS.md), and the
practical model-author & builder guide is [AUTHORING_GUIDE.md](AUTHORING_GUIDE.md).

## Non-generative decision profiles (v1.10)

`profiles.<name>.decision` declares the prompt, option bound, variant ensemble,
confidence formulas and score policy for a `kind: decision`, `version: '1'`
profile. This core field requires schema v1.10; unknown required profiles and
unsupported versions fail before execution. The workflow supplies calibrated
floating probabilities, independent of model architecture or execution provider.
See [the SystemOne contract](../SYSTEMONE.md) and the executable
`tests/fixtures/onnx_genai_workflows/decision` package for precise input/output
roles, shape/resource admission, and remaining multimodal/entry-point work.

### Explicit infill context (core schema v1.18)

`package.infill` declares exact tokenizer control spellings and ordering.
`extra_context_template` is optional; omit it when extra file context is not
part of the model's prompt format. Budgets remain server configuration.

```yaml
schema_version: "1.18"
package:
  infill:
    prefix_token: "<model-prefix>"
    middle_token: "<model-middle>"
    suffix_token: "<model-suffix>"
    order: psm
    additional_stop_tokens: []
    extra_context_template: "{% for file in input_extra %}{{ file.filename }}\n{{ file.text }}\n{% endfor %}"
```

The example spellings are placeholders for exact registered package tokens,
not defaults. The authored template receives ordered filename/text strings and
renders only text; filenames never authorize filesystem access. Rendered context
is prepended before either PSM or SPM framing on native `/infill`. A declared
template renders the ordered file-context list even when that list is empty.
Without a declared template, an absent or empty list preserves ordinary framing;
a nonempty list requires an authored template.

Explicit infill control roles terminate generated FIM output. Extra terminators
come only from `additional_stop_tokens` and the package EOS facts; token spellings
such as file separators have no implicit stopping meaning in this declaration.

`extra_context_template` serializes the native `/infill` file-context list,
including an empty list. OpenAI completion `suffix` and engine FIM convenience
methods use the declared control roles without this wire-specific template.
Prepared-token FIM execution can carry the already rendered context.

## Per-factor GGUF adapter storage

Schema `v1.20` adds `adapters.artifacts.<name>.bindings[].factor_storage`.
An authored pair names both A and B saved encodings (`float32`, `float16`,
`bfloat16`, `gguf:q4_0`, `gguf:q4_1`, `gguf:q5_0`, `gguf:q5_1`, `gguf:q8_0`, `gguf:q2_k`, `gguf:q3_k`, `gguf:q4_k`, `gguf:q5_k`, or `gguf:q6_k`); absence keeps the artifact's uniform storage dtype.
The field is supported only for GGUF-only artifacts under the one canonical
`onnx-genai.adapters.gguf@1` loader. Original decoded dimensions and saved
encodings are checked before normalization; packed UINT8 byte shape is not a
logical matrix shape. See [GGUF LoRA](../GGUF_LORA.md) for block layout, mixed
storage, scale rules, limits and the remaining quantized-format gaps.


Schema v1.21 introduces signed nonzero adapter alpha semantics. Negative values
in artifact `alpha`, binding overrides, target policies or output-slice policies
require that explicit reader floor in both raw parsing and typed validation.
All alpha policies remain finite and nonzero; ordinary application preserves
`request_scale * alpha / rank`, without source-factor rewriting. Positive
legacy declarations still work. GGUF zero/missing header alpha still requires
explicit `scale_encoding: baked` unity; it never makes a zero manifest marker
valid. GGUF and HF PEFT retain their existing loader identities.

## Tokenizer source representations

Schema `v1.23` adds an explicit `format` to `package.tokenizer.artifacts`.
A standalone Hugging Face tokenizer JSON uses `hugging_face_json`; omission
retains that representation for existing packages. The path extension does
not select a parser.

To load Hugging Face JSON embedded in a GGUF container, declare exactly one
canonical tokenizer artifact:

```yaml
schema_version: v1.23
package:
  tokenizer:
    byte_level: false
    artifacts:
    - location: assets/weights.gguf
      format: gguf_hugging_face_json
```

This fragment describes the tokenizer source; the package must still declare
its executable workflow and all other required metadata. The loader resolves
the package-contained path, scans the GGUF header, and requires a STRING
`tokenizer.huggingface.json`. It constructs the tokenizer directly from those
bytes. Missing keys, other value types and invalid JSON fail with the source
path. No temporary `tokenizer.json` is written, and container-side legacy EOS
configuration files are not consulted. Declare numeric model/control token
facts in `package.tokenizer.special_tokens`.

The tokenizer owns its parsed model after loading. Header staging and opaque
third-party tokenizer construction do not yet provide complete Host/process
allocation accounting. Neither tokenizer source format infers an executable graph from GGUF weights.

For a raw byte-BPE vocabulary, use `format: gguf_vocabulary` instead. This
requires `tokenizer.ggml.model: gpt2`, the complete byte alphabet in
`tokenizer.ggml.tokens`, and `tokenizer.ggml.merges`. The declared
`tokenizer.ggml.pre` selects the explicitly registered algorithm profile.
The registry supports 46 upstream declarations, including GPT-2, Llama 3,
Qwen 2/3.5, digit-first, Falcon, Bloom, Viking, and DeepSeek Coder rules,
with the cleanup/BOS defaults of each declaration. Absent or empty pre uses
the upstream default profile.
Unregistered byte-BPE profiles fail explicitly. Token
attributes and Boolean prefix/BOS/EOS/cleanup metadata are honored; an enabled
BOS/EOS policy uses the declared in-range ID, or the byte-BPE algorithm default
ID 11 when absent. Explicit invalid IDs fail instead of using the default. Duplicate vocabulary
spellings or merge ranks are rejected. No model name or filename selects a
profile. The same tokenizer construction allocation boundary applies.


Byte-BPE decoding preserves declared token kinds across whole-text decoding,
streamed output, raw token-piece queries, and grammar constraints. NORMAL
spellings are inverted through the byte alphabet; USER_DEFINED, CONTROL and
UNKNOWN spellings remain literal; UNUSED tokens emit no bytes. Special-token
visibility and absolute BOS/EOS boundaries use the same token-event rules as
scored SentencePiece below. Unmapped NORMAL symbols follow the pinned
llama.cpp diagnostic, which embeds the complete original spelling for each
unmapped symbol; checked expansion bounds participate in decoder workspace
admission.

Byte-BPE `metaspace.prepend_scheme: first` inserts a literal `▁` before the
absolute first input fragment when it is raw text and needs a prefix, before
regex splitting and byte encoding.
`always` inserts it into each already byte-encoded word before merges.
`add_space_prefix` controls removal during decoding independently of encoding.
The Jina-v2 German/Spanish algorithm profiles declare ASCII whitespace stripping
for `<mask>`; other explicit added-token rules can select the same six-byte
ASCII whitespace domain. Standard HF JSON keeps Unicode whitespace semantics.
Whitespace behavior is never inferred from `general.name`.

The same `gguf_vocabulary` format imports scored SentencePiece BPE when
`tokenizer.ggml.model` is `llama`. It requires the full vocabulary, a canonical
`<0xNN>` entry for each byte, and an aligned `tokenizer.ggml.token_type` array.
Declared token types determine decoding: a NORMAL token spelled `<0x41>`
remains literal text, while a BYTE token emits its byte. USER_DEFINED tokens
retain their spelling and UNUSED tokens emit no bytes. Empty vocabulary
spellings use the upstream `[EMPTY_id]` representation.

`tokenizer.ggml.scores` accepts FLOAT32 or INT32 arrays with at least one score
per token; trailing entries are ignored and an absent array supplies zero
scores. Scores must be finite. Merges select the highest score, resolving ties
from left to right. Prefix handling follows `tokenizer.ggml.add_space_prefix`
and `tokenizer.ggml.metaspace.prepend_scheme`; BOS/EOS policies require explicit
in-range IDs. Boundary removal applies only to the absolute first BOS and
absolute last EOS, independently of their lexical token types; matching IDs
inside the sequence still render according to their declared type. Hidden and
empty token events still affect those sequence boundaries. Full decoding
preserves byte runs before its UTF-8 projection and applies declared whitespace
cleanup. Other vocabulary algorithms fail
explicitly. This imports tokenizer facts; executable graph loading and complete
constructor allocation accounting retain the boundaries described above.
