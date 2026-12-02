# Generation payload ownership

This document describes the implemented ownership boundaries, not a claim that
all engine allocations, process RSS, grammar execution or worker concurrency are
governed. Native is the default execution backend. Storage policy and execution
backend are separate decisions.

## Processor inputs and allocation scopes

[`ProcessorContext`](../../crates/onnx-genai-engine/src/logits.rs) borrows the
current prompt, generated tokens and text. Processors must not recreate an owned
history merely to inspect that view. Retained history has a separate owner.

[`ProcessorAllocationScope`](../../crates/onnx-genai-engine/src/processor_memory.rs)
selects one explicit storage policy:

- **Host** uses the Native session's host tensor allocator. Matching requires
  both the actual Host authority and the exact process manager. Already funded
  arrays retain that allocator's owner without another authority grant. A foreign
  allocator is not allowed to debit an unrelated domain; scope-owned staging
  receives admission from the engine's real Host/process domain instead.
- **ExternalHost** admits real Rust backing through the same engine Host books
  and process manager. This supports reference execution and Native workflows
  with no provider allocator, including primitive-only workflows. It is not an
  ORT fallback or a change to execution backend. Realtime operation without an
  ordinary decoder is also legitimate; scope discovery follows the actual
  workflow's available allocator rather than requiring a decoder session.
- **Standalone** requires an explicit finite byte budget for low-level callers.
  It does not claim to participate in an engine's process-wide manager.

`reserve_external` reserves capacity before an opaque backing allocates. The
caller must retain its admission with the actual object, bound its capacity,
and destroy the object before refunding admission. It must not allocate a dummy
array in place of funding the real String or object. Matching array funding does
not excuse an additional opaque allocation: the latter needs its own admission.

## Results, snapshots and publication

[`TokenIds`, `OwnedBytes` and `Utf8Text`](../../crates/onnx-genai-engine/src/generation_payload.rs)
are immutable shared payloads. Slicing retains the complete physical owner's
funding, including capacity outside the visible range; dropping a parent does
not invalidate a child or refund that backing. UTF-8 ranges validate character
boundaries. Builders expose fallible mutation and staged append proofs.

A shared snapshot can force copy-on-write. Prepare the replacement and its
capacity before changing live history, RNG, KV state or publication. Failed
admission leaves existing snapshots and live payloads intact. A successful
append must consume the corresponding preparation; a stale preparation is not a
license to mutate a changed owner. Immutable sharing is not a promise that
later mutation is allocation-free.

[`PreparedPublicationDecoder`](../../crates/onnx-genai-engine/src/publication_decoder.rs)
retains prepared decoding capability. Decoder snapshots use fallible
`TokenTextDecoder::try_clone`, admitting independent mutable state before
copying it. Shared immutable catalogues retain their owner. Publication and
canonical replay must use the prepared capability, rather than compiling a new
pipeline at the first emitted token. See also
[`canonical_decode_bound.rs`](../../crates/onnx-genai-engine/src/canonical_decode_bound.rs).

[`GenerationLogprobs`](../../crates/onnx-genai-engine/src/generation_probabilities.rs)
retains already prepared token-text fragments checked against the committed IDs,
so consumers do not rebuild token text decoding after generation. Its numeric records are still
Vec-backed: this increment does not deliver a numeric structure-of-arrays owner,
fully governed ranking scratch or complete logprob-history accounting.

The workflow's staged observer checks the whole incoming atomic token block
against its budget before observing a stopping prefix. Tool observation sees
only that observed prefix. This coexists with scoped history and prepared output
owners; neither an early stop nor a delayed callback removes the admission
obligation. See [`pipeline/generation.rs`](../../crates/onnx-genai-engine/src/pipeline/generation.rs).

## Compiled grammar scope

The [GBNF replay program](../../crates/onnx-genai-engine/src/gbnf/replay.rs)
admits its typed Node storage, scalar ranges and multi-edge payloads. Typed
objects are initialized and destroyed as their actual Rust types; enum layouts
are not cast into primitive arrays. Immutable program sharing retains its full
owner.

This is partial coverage. Source grammar/AST ownership, runtime frontiers,
closure queues, interning/compaction and all transient parser work are not made
fully governed by this program allocation. A preflight/no-grow runtime stack
contract requires its own implementation and proof; program admission alone
does not establish it or justify a new hidden grammar limit.

## Fixed sources and auxiliary weights

[`WeightRef::Inline`](../../crates/onnx-runtime-ir/src/lib.rs) shares an
`Arc<TensorData>`. `TensorBytes` retains immutable physical backing. Shape-only
metadata changes share that backing; a physical transpose, repack or conversion
must create a new byte owner. Standalone Vec-backed IR construction remains
available and does not imply pre-admission of protobuf parsing or graph rewrites.

The canonical WeightStore's named initializer handles retain their source store.
MTP projections reuse that store instead of retaining an original Graph or
rereading target initializers. External mappings reserve their full checked
backing capacity before payload open/map; aliases of the same store retain one
owner. Early CPU planning and final engine loading reuse the actual Host books
and process manager. Unsupported planning evidence remains available for final
validation; admission failures must not trigger an unfunded retry.

[`F32Weights`](../../crates/onnx-genai-engine/src/model_f32_weights.rs) retains
an immutable typed physical owner. Managed dense-file loading admits destination
capacity before opening the payload, checks geometry and actual length, and
streams little-endian values into initialized native-endian f32 storage with a
fixed-size scratch buffer. Standalone constructors remain explicit boundaries.
Half-scale widening writes directly into admitted CPU owned bytes. Actual Native
auxiliary projections use a retained auxiliary domain over the engine's real
Host authority and process manager, not an unrelated default allocator.

[`CpuOwnedBytes`](../../crates/onnx-runtime-ep-cpu/src/buffer_memory.rs) releases
its managed allocation through structured settlement while its domain remains
alive. Dropping a bare DeviceBuffer is not equivalent: unresolved ownership is
quarantined, not refunded. Failed or incomplete releases retain authoritative
accounting and diagnostics instead of pretending physical backing was freed.

Session initializer construction keeps allocated buffers in an armed owner from
allocation through upload and all fallible executor preparation. Failure drains
artifacts and synchronizes before structured release, then waits for deferred
releases. Cleanup errors preserve the original error and authoritative retained
charges. The owned-CPU failure matrix covers allocation, upload, pre-executor and
post-executor failures, unwind, abort/sync rejection and a partial release error.
This does not establish complete borrowed graph/weight, cache or shared-owner
backing retention when an asynchronous provider cannot drain or synchronize.

Native Host past maps and immutable tensors share their physical owners; new
copies admit their own descriptors before allocation. Snapshot-only CPU/node
metadata is distinct from live past ownership. CPU binding names/shapes retain
actual admissions across partial growth, and logical-axis updates reuse shape
storage. Snapshot funding and retained-boundary wrappers consume prepared typed
credits before publication rather than reserving after a live install.

## Remaining boundaries and evidence

This work does not close all ordinary activation allocations, opaque third-party
state, tokenizer/grammar source parsing, transport/DTO/reasoning/tool projections,
ABI copies, every mutable IR rewrite, or numeric sampler/logprob scratch. Existing
legacy Device/activation and snapshot estimates remain until their corresponding
physical owners have complete funding and reconciliation. CPU Host weight
ownership must not erase CUDA Device reservations. Sharing fixed sources alone
does not establish fully governed Native workers or slots, complete worker
allocation isolation, or a whole-process RSS bound.

The following are source-linked test definitions, not a claim that a particular
validation run passed:

- [Payload range, COW, UTF-8 and direct token materialization tests](../../crates/onnx-genai-engine/src/generation_payload.rs).
- [Scope matching, opaque admission and process-capacity tests](../../crates/onnx-genai-engine/src/processor_memory.rs).
- [External mapping/planning tests](../../crates/onnx-genai-engine/src/engine/fixed_weights.rs),
  [auxiliary-domain tests](../../crates/onnx-genai-engine/src/engine/governor.rs),
  and [MTP mapping lifetime tests](../../crates/onnx-genai-engine/src/pipeline/native_component.rs).
- [Dense-file admission tests](../../crates/onnx-genai-engine/src/model_f32_weights.rs),
  [half-scale and actual engine projection tests](../../crates/onnx-genai-engine/src/speculative/mod.rs),
  and [CPU owned-byte settlement tests](../../crates/onnx-runtime-ep-cpu/src/buffer_memory.rs).

See [Native workflow execution](../architecture/NATIVE_WORKFLOW_BACKEND.md) for
backend capability boundaries and [Native session state](../NATIVE_SESSION_STATE.md)
for persistence, identity and restore semantics. Those contracts do not imply
that unrelated payload categories have become governed.
