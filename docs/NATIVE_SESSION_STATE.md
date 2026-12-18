# Native session state files

The Native engine can save and restore its committed host-owned decoder state,
including across engine instances and server restarts. Enable
`EngineConfig.native_state_files = NativeStateFilePolicy::Required` when loading
the model. `WhenSupported` enables files only for supported decoder or ordinary Native CPU
workflow profiles and lets unsupported workflow/reference models load normally; `Disabled` is the default. This opts into a
load-time SHA-256 content identity; the default remains disabled and does not
hash model weights for this feature. Model package artifacts must remain
immutable during loading, as required by the runtime's weight mappings.

`Engine::write_native_session_state(session, writer, limits)` writes the active
conversation's complete executable cache and logical history.
`Engine::restore_native_session_state(destination, reader, limits)` verifies a
file and restores it into an existing destination. Both return
`NativeStateFileSummary` with separate logical and materialized token counts and
the encoded byte count. A selected final token can still be pending; loading a
file preserves that distinction and does not evaluate the saved prompt again.

Decoder session inputs have an explicit boundary. `GenerateOptions.session_prompt_mode`
defaults to `SessionPromptMode::Append`: the supplied prompt follows the session's
complete logical history, including a selected token that is still pending in the
physical decoder. Choose `SessionPromptMode::Full` when supplying an authoritative
complete history; shorter or divergent input then requests replacement rather than
an append. A matching token prefix never changes the selected mode. Stateless
requests and internal cached prompts already carry complete histories. The server
selects Full at its rendered-generation boundary. Authored workflow input/state
semantics remain defined by their metadata.

Full replacement belongs to the generation transaction: failure or cancellation
restores the previous committed session. Reuse requires the backend's actual
materialized state and rewind capability. Non-addressable recurrent state can
continue along its live prefix, but an unsupported rewind is refused rather than
replaying arbitrary state or pretending a logical token count restored execution.

`Engine::session_position(session)` reads a `SessionPosition`, a logical token
coordinate. It does not record token IDs, materialized KV, or an invocation
revision. `rewind_session_to(session, position)` or `rewind_session_by` truncates
the current history when supported; at the same coordinate, a divergent history
remains divergent. Hosted conversations report their declared prompt
continuation length. Other workflows report counted generated tokens, which may
stay unchanged across committed turns. Only supported Native hosted profiles can
truncate replayed decoder history while retaining frozen encoder state.

Use `checkpoint_native_session` and `restore_native_session_checkpoint` for a
supported exact Native boundary on its original live session and reset epoch.
`checkpoint_workflow_session` and `restore_workflow_session_checkpoint` capture
and restore declared semantic workflow cells under their own contract; they
are not generic snapshots of every execution participant. A token position
does not substitute for either checkpoint, an owner-affine snapshot, or a
portable state file.

The ordinary Native-core frame includes every loaded independent Native MTP,
Draft or CPU Eagle participant even when the request used explicit speculation
`None`. MTP kernels retain their declared proposal-local or session-retained
lifetime. Draft files preserve private prefix, KV, conditioning, cached logits
and semantic kernels. Eagle files preserve actual per-cache tensors, complete
head kernel state, materialized prefix, anchor tokens, fused/recycled hidden rows
and cached logits. Missing, foreign or extra proposer inventories fail before
the first target payload byte.

Eagle's load-time identity includes the actual loaded head, complete embedding
table (including input-only rows), token map, ordered feature ports and KV mode.
Each cache's sequence axis comes from its declared variable or initially-empty
dimension under the explicit leading-batch single-sequence ABI; remaining
non-batch input dimensions must be fixed. Missing or ambiguous geometry is
rejected. Cache layouts and floating types are validated separately per tensor.
Saving uses the admitted loaded identity and never re-reads changed asset files.

For shared payload owners, fallible snapshots and the remaining memory-accounting
boundaries, see [Generation payload ownership](memory/GENERATION_PAYLOAD_OWNERSHIP.md).
State-file support alone does not establish complete Host or worker governance.
Major Host past/tensor buffer copies retain the owning Engine governor and
allocator/process authority. Borrowed restore copies actual buffers; owned restore
moves their retained maps and tensor owners. In-place length updates preserve the
actual backing, and partial growth retains old or successfully replaced bindings
so a healthy retry can reuse completed growth. Eligibility follows graph/I/O
metadata and the declared storage policy.

Snapshot manifests, payload sizes, expansion and major allocations retain their
coarse limits. Ordinary keys, descriptor/header views and small wrappers use normal
ownership, with no separate per-object credits. Committed workflow tables retain
their actual payload owners across reset, failure and publication. These controls
preserve backing lifetimes and cancellation/commit semantics; they do not claim
exact accounting of allocator overhead, provider-private caches or process RSS.
See [resource-limit principles](architecture/RESOURCE_LIMITS.md).

The content identity covers the ONNX model, referenced external weight regions
(including nested graphs, sparse tensors and local functions), external compiled
context payloads resolved by the loader, semantic metadata, derived decoder I/O,
the loaded tokenizer and EOS facts, and decode precision. It is fixed when the
model loads. Saving never re-identifies an already-loaded model from subsequently
changed files. Equivalent tokenizer object key order does not change identity.
An incompatible model, tokenizer, metadata or precision is rejected before state
publication. Opaque in-memory `NativeSessionSnapshot` captures remain bound to
one engine ownership generation; verified files can cross those boundaries.

## Bounds and restore behavior

`NativeStateFileLimits` defaults to 4 GiB per file, 16 MiB per manifest, and
1,048,576 logical tokens. The engine also applies its model context ceiling.
Callers can choose explicit tighter or larger file bounds; host memory admission
still applies. Parsed manifests, captured snapshot descriptors, payload buffers
and decoded CPU-row inventories reserve memory before allocation. Imported payload, canonical/generated metadata and
parsed-manifest grants survive live restore, capture and retained-owner switches.
A fresh complete capture replaces the prior legacy snapshot quota with its own
quota; it does not build an unbounded chain of operation-history charges. Grants
are released after their backing and the last shared state owner. Insufficient headroom fails without changing live state.

A restore validates the complete tensor inventory, names, dtypes, ranks, static
geometry, KV cursors, declared compressed-record/carry contracts, hidden width
and token vocabulary. The payload checksum and exact file boundary must verify
before the engine installs any state. Existing state is captured under a
separate undo lease before physical writes. A failed restore rolls back the
previous physical owner; failed undo poisons affected conversations until reset.
CPU in-place KV storage can grow to fit saved live rows while preserving its
previous content. Unused capacity is not serialized.

The codec requires a host-state Native decoder on a little-endian machine.
Device-owned decoder state needs its explicit portable participant. Ordinary
interpreted Native CPU workflows use the separate workflow file API below. Enabling the flag for an unsupported executor fails at
load; it is never silently ignored. An inactive logical token history is not an
executable cache and cannot be exported through this API.

## File and transport ownership

The engine accepts `Read` and `Write`, not paths. The caller controls path
admission, storage quota, concurrent access and timeouts. Stage a temporary file,
finish the write and any required sync, then publish it atomically. An I/O error
can leave a partial writer output, while the live conversation is unchanged.
The reader must supply one finite file; trailing data is rejected.

The complete Native-core v1 encoding is `NXRTNC01`, a 32-byte model identity, little-endian u64 complete-manifest
and payload lengths, a strict JSON layout manifest, contiguous tensor/live-row
named conditioning offsets/values and semantic-node codec payloads, and a SHA-256 checksum over everything preceding the checksum. This is
an nxrt format; llama.cpp binary prompt-cache files are not interchangeable.
The checksum detects corruption; model identity checks compatibility, not an
artifact producer's identity.

The manifest also preserves the content identity of request-static decoder
inputs, such as audio features. Restoring under an active request with different
conditioning fails before tensor payload admission or live-state mutation.
Restoring outside a request retains that identity; the next request must bind
its inputs, and changed conditioning resets KV before prefix reuse. The file
does not contain the original media or request input payloads. Rebind those
inputs to continue the same conditioned conversation.

The server exposes `GET /slots` for profiles with an admitted Native
single-sequence cache participant. Each row identifies a physical owner; an
independent Native CPU owner pool can expose several slots. Queue capacity and
logical conversation count do not create additional slots. `is_processing`
follows that owner thread, and `n_past` is its last completed task's retained
physical cursor. `fail_on_no_slot=1` returns 503 while the selected executor is
busy. Unsupported profiles return 501 and advertise `endpoint_slots=false` in
model properties.

Start with `--slot-save-path DIRECTORY` to enable
`POST /slots/{id_slot}?action=save|restore|erase`. Save/restore take a JSON
`filename`; erase takes no filename. Actions queue on the selected model owner,
so a save waits for that owner's active generation to finish. Restores populate
the private cache used by stateless requests; named conversation histories
remain independent. The file codec remains nxrt-specific, not llama.cpp
binary-compatible.

Filenames must be plain names within the opened capability directory. Atomic
staging preserves an existing file on failure; files are private on Unix.
One server owns each directory through a process lock. Defaults bound each
file to 4 GiB, the directory to 16 GiB and entries to 128; configure these with
`--slot-save-max-file-bytes`, `--slot-save-max-total-bytes` and
`--slot-save-max-files`. Atomic replacements need space for both old and staged
files. These bounds include other directory entries, so use a dedicated
directory. A process crash may leave a staging file, counted against the bounds;
remove it while the server is stopped after checking its provenance.


## Logical kernel state in control-flow bodies

A semantic node belongs to its lexical graph scope, independently of the
shape-specialized kernel or `If`/`Loop`/`Scan` plan executing it. The root Session
retains the complete scope tree, including branches not yet executed. Changing
input widths, evicting a compiled child plan, or evicting an outer plan therefore
does not reset the inner node's stream. Provider factories declare participants
before concrete shapes are available. Compiled mutable nodes must preserve their
source node identity and codec schema; an undeclared mutable rewrite is rejected
with its node context rather than acquiring an unrelated state owner.

`NodeExecutionStatePath` contains ordered graph steps, each with an owning
`NodeId` and a typed `GraphAttribute` name/optional list index, followed by the
leaf `NodeId`. Repeated leaf IDs or names in sibling bodies are distinct.
`NodeExecutionStateGraphStep` and the Session visitor API expose that structure
without flattening it into strings. Native-core v1 manifests encode the graph steps
as `graphs: [{owner, attribute, index}, ...]` beside the leaf `node`, `schema` and
payload byte count. A literal attribute name containing brackets is not an
ordered `GRAPHS` element. The entire loaded participant list and path/schema
identity are checked before tensor or codec payload reads. Native import validates
codec payloads before live writes. Errors preserve the exact path and original cause.

The shared registry retains the complete owning `Arc<dyn NodeRunState>`, including
any provider funding wrapper. Compiled plans only borrow it; they do not detach
an inner `Any` value, reconstruct an allocator, or implicitly transfer device
state. Ordinary provider fallback can still occur before semantic state exists.
Mixed-provider child execution preserves its ordinary placement path and marks
the logical child unavailable for portable capture; the parent checks that marker
before lending any codecs. Changing the logical scope's provider does not certify
portable state on the new owner: mixed-provider transfer, opaque graph-kernel inventories and inline/verify
sibling provenance still need their explicit participants.

Initialized unseeded streams preserve their actual key and counter, without
re-seeding on a request or on restore. A not-yet-initialized unseeded branch still
has future OS entropy: these tests do not claim that two later cold executions
will draw the same future key. Explicitly seeded unseen branches have a stable
initial boundary. The maintained tests exercise actual CPU If/Loop/Scan
execution, multi-level plan eviction, same/fresh-Session continuation, initialized
unseeded continuation and a real Native nested-file decoder. These nested-kernel tests alone do not establish complete workflow files,
all devices, every model or global RSS accounting.

Native semantic codec payloads use `ProcessorArray<u8>` with an explicit
`ProcessorAllocationScope` from the decoder or workflow component governor's
actual Host authority and process manager. Admission happens before capture,
initial-state construction, cloning, or imported payload reads. The array retains
its original scope through owner changes and after its source Session is dropped;
fallible clones pay that same policy. This does not globally change ordinary
activation allocators or establish whole-worker/RSS accounting. Complete byte
reports still include codec bytes, while legacy outer snapshot/file leases omit
those separately funded bytes to avoid charging them twice.

Commit-only callback delivery uses a shared typed committed-output error. Its
count comes from the actual committed token output; conversation lengths use the
committed authored cell when present. A transport failure after semantic commit
keeps both executable kernel progression and the public logical position.

Every named workflow turn now binds a live incarnation and committed version,
including tensor/effect/component-only turns without authored session cells.
Generic and DFlash execution take the same exclusive named lease and prepare a
checked version advance before forwarding. Publication only updates an existing
slot. Failure/cancellation leaves that committed stamp unchanged. Reset advances
it; final close releases the slot, and a new raw binding receives a distinct
opaque origin so old zero-version plans cannot revive. Closing an exhausted
counter remains possible without retaining a per-closed-session tombstone.
Fork positions use actual committed token facts or the authored conversation;
they never substitute the turn version for a logical token count.

A replacement uses one pre-admitted version token shared by map installation and
its caller. The token owns the destination's named lease and fresh local origin;
all arithmetic, keys and table capacity are prepared before live publication.
An unpublished token drops only its own provisional slot and preserves an old
committed stamp. Reset and fork use this authority, and portable restore
consumes the same token without trusting an epoch from the input file.

## Generic Native CPU workflow files

An ordinary interpreted Native CPU workflow can opt into the same load policy,
using its separate `Engine::write_workflow_session_state(session, writer, limits)`
and `Engine::restore_workflow_session_state(destination, reader, limits)` APIs.
`WorkflowStateFileSummary.logical_tokens` comes from actual Engine accounting.
`materialized_tokens` is `None`: a workflow turn count, authored cell size, or
logical conversation length does not declare a physical cache cursor. This API
does not enable server slots or change `endpoint_slots`.

The finite `NXRTWF02` format contains every required committed semantic cell,
all declared effect domains, output stream heads/cursors/lineage/closure and
payloads, and the complete Native component semantic-node inventory. Lexical
node paths distinguish nested graph attributes and sibling bodies that reuse
local node identities; unexecuted branches remain in the inventory. Payloads
retain their actual Host/process allocation authority. Derived execution plans
are rebuilt locally rather than serialized as version or ownership authority.
`NXRTWF01` files are not accepted: start a new session and replay its inputs to
create a file with the current output cursor contract.

Identity is fixed at package load from every declared component's actual graph
artifacts and referenced weights/context payloads, semantic metadata, actual
loaded shared and component tokenizers and EOS facts, and the current Native CPU
Model precision profile. Changing files after loading cannot relabel that loaded
worker. A newly loaded incompatible package refuses the file immediately after
the header, before manifest/payload admission.

`WorkflowStateFileLimits` separately bounds total bytes (default 4 GiB), manifest
bytes (16 MiB), inventory entries (1,048,576), and logical tokens (1,048,576).
These are finite format bounds, not replacement memory quotas. The reader admits
manifest construction and aligned payloads against the actual Host/process
scope, checks unique complete inventories and declared tensor contracts, verifies
the checksum and exact EOF, and only then prepares local replacement authority.
A rejected file releases its admissions without publishing any participant.

A successful restore installs the imported component capsule as a dormant local
owner. Replacing the active target invalidates its former physical ownership;
the next turn materializes the imported capsule through the existing component
transaction. A different active conversation remains unchanged. The destination
receives the local checked next version and a fresh incarnation through the
single pre-admitted replacement token; no file epoch can authorize an old plan.
Reset and close release the removed session's imported metadata and payload
admissions. Shared table buckets remain admitted while the worker still owns
their allocation, including empty capacity after reset; replacing that allocation
or dropping the final worker releases its bucket admission.

Both APIs take streams rather than paths. Callers must stage writes, finish any
required synchronization, then atomically publish their file. Failed I/O can
leave partial writer output but does not change the live conversation. Target/proposer
`NXRTNC01` files and workflow `NXRTWF02` files have distinct participant contracts
and are not interchangeable with each other or llama.cpp binary prompt caches.

This profile requires complete ordinary Native CPU participants on a
little-endian host. Adapter services, speculative workflows, execution islands,
device-owned participants and other provider transfers remain unsupported until
their complete portable contracts exist. `Required` refuses unsupported packages
at load; `WhenSupported` leaves file operations unavailable while permitting
ordinary inference. These tests do not establish all models, devices, global
activation admission or whole-process RSS accounting.

Implicit legacy outputs can legitimately emit both events and materialized
values on the same stream. Their event sequence is independent of the
materialized head/cursor/lineage and survives files, fork and abort baselines.
Declared event and revision families retain their own canonical allocators.
Stored payloads are the actual committed publication heads, including append
chunks; the file is not a history of every previously delivered event or chunk.
The same loaded workflow's emit contracts validate chunk geometry. Per-turn SSA
append buffers reset with each turn; worker transaction identifiers remain local
authority and are not imported. The declared effect cursor is preserved; an
external harness remains responsible for external service state and effects.

## In-process Native core forks

`Engine::prepare_session_fork` takes a mutable engine borrow to capture an actual
committed Native boundary. `Engine::fork_session` publishes a new inactive logical
conversation from that plan. Preparation accepts the source's current logical
position, including a selected final token which is not yet KV-materialized;
historical token positions require a complete checkpoint and are rejected.
Neither operation executes saved tokens to approximate kernel state.

Host-state decoders retain complete dormant boundaries during owner switches.
Ordinary graphs without declared semantic node participants may discard that
advisory cache on an explicit Host-tier capacity refusal and keep their existing
ordinary replay path. Required semantic-owner capture is admitted before a cold
turn receives reset-on-abort authority. Refusing that capture leaves the old live
boundary intact; buffered and committed-stream requests emit no token, release
temporary Host ledger grants and can retry after headroom returns. This is ledger
admission behavior, not a claim about whole-process physical memory.
A new inactive fork then refuses the missing capsule; it
never replays tokens to manufacture a fork. An already prepared plan retains its
actual funded boundary independently. Other capture/codec failures propagate. A boundary contains the tensor/CPU KV rows,
recurrent or compressed carries, immutable hidden owner, typed semantic node
payloads and request-conditioning identity. Its physical decoder/provider origin
must match at publication and restore. Restoring copies into the live mutable
decoder. Multiple dormant children can share one immutable funded boundary: its
original lease and separately governed payload owners remain alive until the
last owner drops. Sharing does not duplicate the charge or alias mutable RNG/KV.

Each logical Native generation has an independent checked semantic commit
version. Actual physical commits advance it even for equal-length/no-emission
turns and before callback delivery. Reset/restore changes the logical generation.
Publication rejects changed, closed, poisoned or foreign sources and changed
provider ownership. Read-only captures and LRU touches do not advance that
semantic version. A full conversation limit refuses publication before a child
exists; forking never evicts its source or another existing conversation.

This participant covers the Native core, derived ngram caches (cold on the
child), and each loaded Native proposer's complete private boundary. Local
capture, restore, fork and owner switching retain the actual head state and its
original Host/process funding. By default, proposal-local MTP resets both its
private KV and its complete kernel state to the declared initial boundary on
every proposal outcome. Metadata can explicitly declare
`kernel_state_lifetime: session_retained` to preserve the successful kernel
attempt stream across that logical session; private KV still follows its own
`state` contract. Omission preserves accepted-prefix semantics when that state
is declared. Accepted-prefix alignment requires an explicit participant and is
not implemented by guessing one.

An explicit request mode `none` keeps the target's real warm prefix and executes
no head work. Reenabling a proposer preserves its own closed boundary; fork
copies that actual boundary even while it is behind the target. Only an
explicit `cold_start` forces full-prompt target recomputation.

Default Native target verification executes only successive actually selected
inputs. A selected final token remains pending, including at stop/output limits.
A package can declare `model.target_verification: prefix_equivalent` to admit
batched verification; absence of semantic node state alone is no such proof.
Unprojectable participants retain the sequential path. Provisional token events
remain funded and private until the verifier checkpoint succeeds.

Native CPU Draft and Eagle models participate in local capture, restore,
fork, cancellation and complete portable files. The complete frame uses one
manifest, payload checksum and EOF check for the target and every loaded
participant. Restored payloads bind to the actual destination provider; they do
not reconstruct KV or kernel state by replaying saved tokens. Other device or
auxiliary profiles require their own admitted complete codec. Whole-worker
memory accounting has the separate boundaries described above.


The HTTP `POST /v1/sessions/{source}/fork` route publishes a child without LRU
eviction. The worker retains the actual source lease while a typed publication
acknowledgement is pending. Committing it follows registry publication; dropping
it makes the worker close the unpublished child before releasing the source,
without depending on an async cleanup future that could be cancelled.
A full Engine or server session bound returns 429 and keeps existing
conversations. Registry refusal closes the unpublished worker child and refunds
its reservation, so closing an unused session permits a later retry.

### Unannotated ONNX control flow

Portable workflow support does not require extra intermediate ONNX `value_info` declarations. For example, explicit `Squeeze` axes can infer `Bool [batch]` to scalar `Bool []` even when `batch` is symbolic. The actual squeezed extent must still be one at execution: a zero retained dimension does not waive this requirement. Both ordinary execution and cross-worker file continuation are checked with the original unannotated seeded If fixture; deterministic If and Loop fixtures also have independent official ONNX checking, shape inference and reference values.

An unresolved element type now names the actual value and `Undefined` dtype and explains the type-inference remedy. It is distinct from an unrepresentable tensor size or storage geometry.

### MTP original physical-owner publication

A Native MTP Model prepares its funded original physical owner before the
Model is published. The head receives the target's actual Host/process scope
before that preparation. It creates only the declared initial kernel capsule,
empty private KV and cold fixed-cell backing; it does not forward the head or
execute a target conditioning seed. Import preflight, validation and restore
borrow this existing participant and cannot lazily allocate a replacement.

Consequently the loaded Model's actual budget includes this initial owner.
Proposal and import pressure tests must establish that real loaded baseline
before applying pressure, then preserve the original owner and exact ledger on
failure. This publication rule applies to Local and capability-validated
literal-initialized AcceptedPrefix profiles; both include the actual cold owner
in their load-time budget without executing a head step.

### MTP conditioning-state initialization

`target_hidden` seeds the first head input of each proposal when MTP retains
only its KV cells. KV retention alone does not retain conditioning across
proposal boundaries.

A recurrent binding that owns `target_hidden_input` must declare its one
conditioning owner and the cold/reset initialization event explicitly. This new
`conditioning` field requires `schema_version: v1.24` on the containing metadata
document; KV-only documents that omit it retain their original schema floor:

```yaml
state:
  kind: accepted_prefix
  recurrent:
    - state: mtp.conditioning
      input: hidden_states
      output: state.next
  conditioning:
    state: mtp.conditioning
    initialization: target_hidden_on_cold_or_reset
```

The workflow cell's literal initializer creates the declared cold/reset backing.
On the first actual head input after that event, its single conditioning owner
adopts the real target seed for that input position, even when the literal has a
different value. Subsequent aligned inputs consume that cell's actual output.
The runtime does not feed it a second time as an extra fixed-cell input. Reset
returns the owner to cold, so the next input again adopts its matching target
seed. Snapshots and accepted replay must preserve both the payload and this
phase. Catch-up obtains historical target seeds by actual target replay from a
retained anchor; the current final hidden row is not a seed for older positions.

The Native CPU constructor admits literal-initialized AcceptedPrefix only after checking
its actual target undo/replay capability, every loaded head input/cache binding,
and successful construction of the funded complete physical participant. The
result is bound to that target's physical origin, loaded identity and exact
Host/process scope; execution and portable preflight consume the same proof.
The complete participant owns private KV, fixed cells, conditioning/carry,
semantic kernels, accepted-input provenance and the complete target replay
anchor. Omitted lifetime metadata keeps its declared accepted-prefix meaning;
request mode `none` defers head work and reenabling catches up with actual
historical target seeds. Result errors and caught panics attempt both independent
undo participants; failed restoration poisons that generation instead of reusing
partial state. Portable import stages every participant through checksum, EOF
and installation before publication. Reference/standalone count-rewind execution
remains rejected. Native CPU additionally admits fixed single-row indexed-scatter
participants with literal cold seeds. Their actual declared buffer, destination
state and logical-length state are captured/restored together; the graph performs
the indexed update. Fixed capacity is not a token count, and the runtime never
substitutes its forward counter for a destination or valid length. Explicit state
ports take precedence over legacy append-cache name inference. Portable reads
validate the actual integer control payloads before installation. An exhausted
next destination equal to capacity is representable, but another forward refuses
until a complete legal state is restored/reset.

The initial indexed profile requires invariant fixed-width buffer/control geometry,
actual state-service cursor/length port bindings, and an immutable literal scalar
capacity. This first indexed profile derives its mask inside the graph from
those real length controls; an automatically generated legacy append-style
`attention_mask` is refused rather than built from the forward counter.
Multirow/dynamic indexed products and nonliteral Request/Application/
Artifact seeds still need their complete owned participants and real source
resolver. They remain explicit capability refusals, not zero-filled defaults.
Computed Native and public lifecycle test definitions describe this profile;
only revision-bound execution receipts establish acceptance.
