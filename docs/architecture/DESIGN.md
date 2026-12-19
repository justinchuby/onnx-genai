# nxrt inference architecture

nxrt is building an end-to-end inference stack: model import and preparation,
graph execution and device placement, workflow orchestration, and deployment.
Applications can run a single ONNX graph directly through the native session
API. Workflows compose components and describe the preprocessing, state, and
outputs around them. Generative AI uses these same foundations, alongside
workloads such as embeddings and speech recognition.

## Principles

- Workflow metadata declares how components fit together; model math lives in
  ONNX.
- Runtime behavior is selected by typed features and capabilities, never model names.
- Invalid or unsupported packages fail at load and document input cannot panic.
- Side effects, state, RNG, placement, and package boundaries are explicit.

## Execution architecture

An authored package workflow declares its typed inputs and outputs, component
registry, state, and control flow in `pipeline.workflow`. Component ports and
state groups define how graphs connect to each other. An execution path
specialized for a single decoder still uses the declared contract. A caller
running an ordinary ONNX graph directly uses the inputs and outputs of that graph.

The workflow interpreter executes SSA nodes (`invoke`, `sequence`, `loop`, `branch`,
`transfer`, `emit`). ONNX components implement sampling, predicates, solvers,
speculative acceptance, codecs, and state transforms. Versioned adapters cover only
stable tokenizer/media/request-binding ABIs, preferably implemented as ONNX custom
ops.

### Native CPU exact continuation

The admitted Native decoder turn can retain a private exact boundary for
materialized, replaceable CPU attention and recurrent state. The logical
prefix includes the pending sampled token, if any; the materialized cursor
does not. Continuation checks the full saved prefix and feeds only the suffix
starting at the materialized cursor. The exact path does not replay a missing
boundary. Its graph and conditioning roots retain their existing allocation
owners and are published together after validation. It is not a portable
checkpoint.

Named Native CPU sessions can capture an exact `NativeSessionCheckpoint` at their
committed boundary. Active capture and dormant capsule lookup use the same
planner as session fork; neither replays token history. A checkpoint stays
reusable on its original decoder and named session until reset, close,
eviction, or poison. Restoring advances the commit revision and invalidates
pending fork plans without changing the reset epoch. Portable state files
and logical rewind markers are separate from these owner-affine checkpoints.

Host append and conditioning-only rollback use the same state-group restore
preparation as exact restore. Their publication scopes differ: append rollback
restores the rewindable KV cut, while conditioning-only rollback leaves the KV
cursor unchanged.

Native CPU can compact an explicitly opted-in prefix-window Attention when the
graph proves exclusive ownership of its K/V and aligned absolute position
history. Publication and exact restore validate the retained positions and
commit the three tensors together. Graphs with shared or exposed history
remain dense; `sink_tokens` and `head_sink` alone do not establish visibility.

Eligible CUDA sessions can capture an independent, device-resident checkpoint
for the active owner when the entire reported physical KV extent is mapped.
Restore copies into the same live bindings after device
admission. A checkpoint can reactivate an eligible parked decoder only after
restore succeeds in that decoder's original physical generation. Retaining
device bytes alone cannot authorize reuse of retired capture bindings.

For static CUDA weights, a cold decoder candidate acquires its own device
claims from the same authority before construction. The original decoder
keeps its claims without re-reserving them, and a failed candidate cannot
change its bindings. Named turns can park one outgoing owner; an aborted
first turn reinstalls it without a reset. Resume a parked owner by restoring
its checkpoint, or release the parked decoder by resetting or closing the
session. Elastic weight-residency budgets are not transferable.

For materialized CPU attention, an append buffer proves retention only when
its token axis covers the entire cut. This includes global KV, MLA and
sliding attention that has not evicted rows; a shorter sliding buffer does
not identify its sink or window rows. Compressed records and their carries
share the cut but are checked in their own coordinates. Declared encoder
and cross-attention inputs must be frozen request bindings: decoder rewind
does not slice or reconstruct the source.

For hosted Native workflows, a session-scoped encoder or cross-attention
group can retain Host tensors bound directly as workflow inputs or produced by
the first unconditional Native graph invocation from workflow inputs. The
group's seed bindings must identify that invocation's outputs unambiguously.
The runtime checks their dtype, shape, contents, and declared frame extent
before exposing carried state to downstream consumers. Reset the named
session to switch sources. Decoder rewind truncates only an explicitly
replayable prompt history and leaves encoder frames unchanged. The hosted
path refuses ambiguous producers, padded, row-remapped, and device-owned
source state; portable state files do not encode source identity.

## Types and validation

Tensor contracts declare dtype, rank, and symbolic shape. ONNX shape inference owns
intra-component typing; metadata unifies cross-component symbols and checks bounded
state growth. Branch phi contracts must unify. Loop induction values are lexical.
Linear effect tokens order state and output effects.

The manifest pins IR, opset, adapter ABI, and capability versions. Required
capabilities are deterministically derived and checked before sessions are created.
Policy graphs use only standard ONNX operators. Wide last-axis `ArgMax`/`ArgMin`
nodes run directly when the loaded CUDA runtime includes the upstream parallel
reduction capability; older or unknown runtimes receive an equivalent tiled
standard-ONNX lowering. Native execution-provider sampling remains independent.

## Runtime services

Continuous batching, admission, compaction, KV paging/slot allocation, memory
resources, device placement, and concurrency are generic services. Workflow values
declare active/done/accepted-length/slot data. Transfers are explicit and host code
does not implement hidden reducers, scatter, append, scheduler, or sampler math.

Grouping several independent items into one component invocation is the same kind
of generic service, and is the gap in that list: the metadata vocabulary describes
a packed encoder result, and a component can now declare a batching capacity and
an item that nests — the frames of a video clip, the windows of an utterance —
but no runtime consumes a packed layout and nothing groups. The design of record
— encoder-motivated, modality-agnostic, with no model-specific booleans — is
[ENCODER_BATCHING.md](../genai/ENCODER_BATCHING.md).

## Session concurrency

Public session APIs are thread-safe, distinct sessions execute concurrently on a
bounded pool of session workers, and a session is owned by exactly one worker for
its whole life because backend handles are thread-affine. A second turn on a
session whose lease declares `policy: exclusive` is refused by type rather than
silently serialized, because a caller that asked to take a busy session should be
told so rather than parked behind a decode that may run for thousands of tokens.
Backend handles are never made `Sync` by wrapping raw handles in
locks: where a handle names a bound context or an owning stream, the design
supplies a thread. See [SESSION_CONCURRENCY.md](SESSION_CONCURRENCY.md), which
states what holds today and what the migration phases change.

## Representative lowerings

Autoregressive decoding, VLM, diffusion, masked diffusion, speculative decoding,
nested speech/codec generation, and world-model rollout all lower to the same nodes,
state cells, effects, and ONNX policy components. Adding a workload requires metadata
and artifacts; a runtime code change is justified only by a new generic capability.

See [MODEL_METADATA.md](../genai/MODEL_METADATA.md) and
[WORKFLOW_POLICY_COMPONENTS.md](../WORKFLOW_POLICY_COMPONENTS.md).
