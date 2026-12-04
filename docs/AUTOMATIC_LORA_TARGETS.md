# Automatic linear LoRA targets

Schema 1.22 separates an authored discovery request from a resolved executable
adapter service. An ordinary Native CPU decoder can discover saved adapter
pairs and resolve them against its actual ONNX graph. It does not need a
handwritten per-layer target manifest or an adapter-aware replacement workflow.
The existing `/lora-adapters` and per-request `lora` interfaces are unchanged.

```yaml
schema_version: v1.22
adapters:
  targets:
    kind: discover
    component: decoder
    source_identity:
      kind: original_parameter_names
      metadata_property: exporter.original_parameter
    source_storage:
      kind: metadata_property
      metadata_property: exporter.lora_storage_axes
  selection: {kind: request, max_adapters: 2}
  application_capability: onnx-genai.adapters@1
  artifacts:
    example:
      index: 0
      identity: example
      version: '1'
      rank: 4
      alpha: 8
      dtype: float32
      weights:
        - format: hf_peft
          location: adapters/example/adapter_model.safetensors
          config_location: adapters/example/adapter_config.json
          loader_capability: onnx-genai.adapters.hf-peft@1
          scale_encoding: alpha_over_rank
  cache: {max_entries: 2}
```

`decoder` names an actual declared ONNX component. The package must already
provide its complete decoder I/O, tokenization and workflow contract; adapter
files do not supply missing model architecture. Loading a bare model GGUF is a
separate, unfinished import capability.

For original identities, each initializer's named ONNX metadata property carries
its exact original parameter name. If that property is absent, its physical
initializer name is eligible; a different annotation never falls back to the
physical spelling. `exact_initializer_names` instead selects literal physical
names directly. Ambiguous names reject. Unicode and case are preserved; layer
numbers, model families, dimensions and suffix similarity do not choose a target.

Physical storage is independently declared as `out_in`, `in_out`, or a named
initializer metadata property whose value is exactly one of those two strings.
This proves the relationship between source A/B feature axes and stored W axes.
A square shape alone never proves orientation. The graph must independently
validate the actual immutable coefficient source and its consumers: rank-two
floating storage or an explicitly proved packed projection.

## Sources and graph proof

Portable JSON remains F32-only. Saved PEFT factors support F32/F16/BF16 with the
existing strict configuration, rank/alpha pattern, shape and finite-value rules.
The PEFT checkpoint wrapper and `.lora_A.weight`/`.lora_B.weight` spellings follow
the checkpoint format; they do not introduce architecture-specific graph name
rules. Each PEFT artifact must contain one saved pair per canonical original
parameter: wrapped and unwrapped names identifying the same parameter reject
with both saved prefixes and a repair instruction. Distinct artifacts may still
compose on the same target. GGUF factors use exact `.lora_a`/`.lora_b` pairs and canonical scalar or
implemented GGML packed storage facts, including independently typed A and B.
See [PEFT loading](PEFT_LORA.md) and [GGUF loading](GGUF_LORA.md).

Discovery inspects bounded canonical headers rather than materializing all
factors. It retains source configuration/header identities and revalidates the
actual materialized source before publishing bindings. JSON inspection counts
flat numeric elements and hashes the complete source. It does not execute the
adapter, infer a base graph, or turn an unvalidated discovery request into an
interpreted workflow service.

The first declared representation with implemented format and dtype is selected.
An unsupported half-precision JSON representation can precede a declared typed
PEFT representation. Once a representation is selected, malformed data does not
cause a retry through another format. Catalog advertisement and materialization
use the same selector.

The generic IR proof follows ordinary MatMul/Gemm consumers, operand side,
Identity/Transpose views and actual Gemm attributes. It also proves the logical
coefficient matrix of `com.microsoft::MatMulNBits` v1: declared `K`/`N`, block
encoding and immutable scale/zero-point/group-index inputs establish decoded
`[N,K]` coefficients independently of the packed blob's physical dimensions.
Identity aliases preserve that source. Uses sharing a packed initializer must
agree on its coefficient type, geometry and complete decode contract. Dynamic
quantization operands or inconsistent calibration/encoding sources fail before
lowering. Bias and the original projection's accuracy policy remain unchanged. Omitted
`bits` and explicit `bits: 4` share the documented encoding. `block_size` must
remain explicit for provider admission. Unpublished encoding extensions retain
exact attribute presence/value identity; the proof does not guess that an
omitted extension is equivalent to an explicit provider-specific default.
Weight-rounding extensions participate in coefficient identity, while
`accuracy_level` governs the unchanged base activation arithmetic.

Low-rank activation paths apply the proven coefficient orientation, including
projection coefficients. A packed source requires explicit `out_in` coefficient
axes, including square matrices; blob shape and artifact names never supply an
orientation guess. F16/BF16 computation retains F32 factors/intermediates.
Unselected consumers keep the original immutable source bytes. Overlay lowering
adds no dense delta-W or reconstructed combined W. The unchanged provider may
independently decode or prepack its original quantized base; this is not a claim
that every base kernel avoids a dense weight cache. Inactive branches retain the
original computation. Concrete bit widths, dtype and prepacking still require
independent provider admission; the mathematical proof does not create a new
kernel implementation.

Other fused/composite, embedding/Conv, packed formats or unproved consumers need
an explicit implemented contract; no model-name allowlist fills the gap. This
increment does not implement bare-GGUF model graph import or claim all devices.

The resolved worker retains capabilities tied to that actual Native owner.
Multiple source lookups share one admitted borrowed index; the single-parameter
case requires no index allocation. Saved factors normalize into a governed F32
cache, and request-owned low-rank tensors are admitted before installation.
Temporary reference storage is admitted from the actual cached factor count,
including sparse compositions whose artifacts target different projections;
a refused request refunds its temporary credit before a corrected retry.
F16/BF16 base computations retain F32 low-rank intermediates; F64 computations
preserve F64 packing/arithmetic and request-scale range. Unsupported finite-range
conversions fail before publishing a frame. This does not add F64 saved factors
or remove existing canonical source-scale representability checks.

## Request, cache and worker ownership

Every real Native worker resolves its own factory capabilities. Defaults and
per-request overrides produce immutable selections, including `lora: []` for the
base model. A successful selection is consumed into physical bindings once;
the hosted workflow does not reinterpret it as authored SSA adapter ports.
Changing defaults does not mutate an admitted request.

Public media tensors and private LoRA tensors share a scoped request frame.
Their actual immutable owners remain live through execution and cancellation;
static payloads are not copied on every token. Combined conditioning identity
uses names, dtype, shape and bytes, rather than a reusable naked pointer. A
conditioning change invalidates incompatible prompt/KV reuse. Existing Native
state-file conditioning rules remain in force across owner reload.

Explicit workflows still use `targets: {kind: explicit, manifest: ...}` and
`selection: {kind: workflow_ports, ...}` with their declared parameter-overlay
application contract. Automatic discovery/request selection is not an alias for
that workflow API. Automatic ordinary-core LoRA is a Native CPU generation
capability; explicit ORT reference, unsupported EPs and uninterpreted composite
paths refuse it rather than emitting unadapted base output. Embedding LoRA still
requires its separately admitted explicit embedding workflow.

## Evidence and remaining scope

Source-linked packed-base conformance IDs `lora_packed_scalar`,
`lora_packed_contract`, `lora_packed_half`, `lora_packed_decode_alias`,
`lora_packed_native`, `lora_packed_axes`, `lora_packed_admission` and
`lora_packed_http` name their exact test definitions. They distinguish the
Engine Host ledger used for saved factor admission from the separate process
manager used by provider backing. These are not interchangeable budget proofs.

The revision-bound Native numerical cohort covers both physical axes, F32,
F16/BF16 and F64 base computations, half-source preservation, extreme F64
request scales, multiple targets, exact provenance, wrong-owner/shadowing
refusal, source changes and governed refusal/retry. Real HTTP covers selected
IDs, signed defaults/overrides, empty selection, two owners, one SSE terminal and
media/LoRA composition against independent fresh owners. Test definitions and
receipts must be read at their tested revision; this document does not claim an
unexecuted cross-product passed.

External ordinary GGUF adapters can be registered at Native CPU server startup
through `nxrt serve` and the standalone server; see [startup files](LORA_SERVING.md#startup-files).
Broader model/device/storage combinations and unsupported graph semantics require
separately declared capabilities. Training-only or altered
adapter algorithms, full Python regex matching and architecture reconstruction
are not supplied by this ordinary-linear discovery contract.

The ordinary Native CPU path composes with the typed `ngram-map-k` and
`ngram-map-k4v` strategies. Proposals remain untrusted: the actual conditioned
Native decoder verifies them under the request-owned adapter frame. Changing
selection or strength must retain the same conditioning/KV rules as ordinary
decoding; a map checkpoint cannot replace that physical verification. The
HTTP combination case covers both map kinds, two owners, buffered/SSE and
signed/empty selection changes against a no-speculation oracle.

### Consumer-proved coefficient axes

`source_storage: {kind: graph_uses}` asks the Native factory to prove coefficient
orientation from every admitted linear use: actual operand side, source-view
transpose and Gemm transpose attributes. All uses must agree, including any
packed-source decoded-axis requirement. Shapes validate this result and never
select it. This is the default for explicit startup GGUF files when a contracted
single decoder has no authored adapter service; source identities remain exact
initializer names. An authored source identity/storage contract takes precedence.
