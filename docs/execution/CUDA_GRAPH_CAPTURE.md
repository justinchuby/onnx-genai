# Native CUDA decode graph capture

CUDA Graph replay reduces CPU launch overhead when a decoder repeats the same
device work. Native decode tries it by default when the device is CUDA and the
decoder owns its KV state. `ONNX_GENAI_CUDA_GRAPH=0` disables the attempt;
`NativeDecodeCudaOptions::graph_capture` takes precedence for an individual
session. Requesting capture still requires compatible bindings and kernels.
Pointer-unstable weight offload prevents capture even with an explicit request.

The usual case is steady single-token decode. A compatible decoder keeps
working buffers and outputs at fixed addresses, writes the next token and
position into its input buffers, then replays the recorded work. Kernel and
buffer preparation happen before capture. Eligible speculative verification
can also use a separate graph with a fixed verify width.

Set `ONNX_GENAI_LOG_CAPTURE_SEGMENTS=1` to print each eager seam's structural
path kind (`host-seam` or `eager-device-seam`) alongside its existing detailed
capture-decline reason.

Capture eligibility is separate from device placement. A kernel that needs
allocation, compilation, or synchronization during execution may not be
safe to record. The selected executor can replay eligible contiguous regions
and run the intervening operations normally, preserving their order. If no
region qualifies or a graph-level binding requirement is not met, execution
continues without capture on the selected provider.

## Fixed-capacity attention

A KV cache can keep the same physical capacity while its valid prefix grows.
On the supported capacity-form CUDA `Attention` path, the kernel finds the
valid prefix from the attention mask on the device. It does not need the
past-KV input's shape to shrink or grow with the prefix.

Before capture, the executor can resolve the present-KV shape from the
matching past-KV binding. The capacity must already be pinned, and each
present-KV binding must accept a logical subshape of the same physical
capacity. The past-KV binding can expose that capacity directly; it does not
have to accept subshapes. This keeps eligible attention layers in the captured
region instead of making them eager simply because their output shape was
unresolved. Kernel warmup and the other capture checks still apply.

CUDA `StorageAttention` with narrow KV storage still needs logical-length KV
bindings and runs eagerly. If an attention layer splits the graph, look for
“data-dependent output shape was unresolved before capture” in the segment
log. Check the cache and mask bindings before treating the seam as a kernel
limitation. See the [fixed-capacity capture change](https://github.com/justinchuby/nxrt/pull/3881)
for the original regression and hardware results.

## Replay lifetime

Each installed executable is named by an immutable executor owner, graph slot,
and monotonically increasing installation generation. Models sharing a device
or provider can keep independent graphs for their own sessions and stages.
Replay, liveness checks, reset, and invalidation require the exact token.
Changes to captured bindings, including physical capacity, address, or a logical
shape that the captured kernels observe, invalidate replay. Advancing a valid
prefix inside an unchanged capacity binding does not by itself invalidate it.
Reset first retires the published generation and waits only for readers
already admitted to enqueue, so after reset returns no
stale generation can be newly submitted. The warmed replay path uses atomics,
not the capture/reset lifecycle mutex. Reset, rewind, multi-token/prefill shape
changes, incompatible bindings, and session drop destroy graphs before their
referenced buffers; repeated capture mints a fresh generation.

Deferred validation follows the same ownership discipline without sharing the
graph lifecycle lock. Each executor or persistent binding receives one
setup-allocated registration slot. A provider-wide atomic coordinator moves
through `Idle → Resetting → Preparing → Attaching → Active → Consuming → Idle`;
the successful `Active → Consuming` CAS is the cleanup linearization point.
Recipient slots form a setup-backed intrusive list, so warmed begin, attachment,
capture, replay, and consumption allocate nothing and acquire no registry lock.
The consumer release-publishes the full flags into every exact recipient slot;
competing consume or Drop paths acquire that sticky result and then retire their
own slots. The isolated test reset also requires `Idle → Resetting`, so it either
linearizes before a begin or fails closed without clearing active work.

## Multi-component / routed decoders (step-inputs capture, default-on)

A multi-component pipeline decoder (e.g. gemma-3n / gemma4-e2b, and the
GQA layers of the 35B-A3B class) consumes per-step `inputs_embeds` and/or routed
ports supplied by upstream components (the embedding model) each decode step.
The captured single-token fast path (`run_one_token`) writes those one-token
tensors into **persistent** device bindings instead of rebuilding owned uploads,
so the routed decode step reuses the captured graph exactly like a plain
token-id decode — recovering the graph-capture perf that the eager owned-input
path forfeits.

This path is **on by default** for capture-eligible decoders. The environment
variable `ONNX_GENAI_NATIVE_DECODER_CAPTURE_STEP_INPUTS` is an **opt-out escape
hatch**:

- unset (or any truthy/unrecognized value) — capture-on (the default);
- `0` / `false` / `no` / `off` — force the eager owned-input path.

The same eligibility checks apply to routed inputs. For example, exposing a
growing logical KV prefix or a mask that depends on a changing shape can make
the binding unsuitable for replay. Read the capture and replay counters rather
than inferring capture from the setting alone.

## Interaction with weight offload and VMM remap

Several measured facts constrain how capture composes with the memory system;
the full analysis and the audit table live in
[`MEMORY_ARCHITECTURE.md`](../memory/MEMORY_ARCHITECTURE.md), which is the single source
for KV geometry and residency. This section only summarises the results that
touch capture.

- **Offload and capture are no longer mutually exclusive (#796).** They were:
  the weight pager's alloc/copy/free operations are capture-illegal, so enabling
  offload used to disable capture, and the models that most needed offload lost
  the 154 → 34 graph-segment collapse landed by #708/#728/#757. #796 removed the
  exclusion by paging weights under a **stable virtual address** — a page-in
  remaps physical granules at the same VA instead of returning a new pointer that
  would invalidate the capture. Capture-under-offload is now gated on
  `weight_offload_enabled && !weight_offload_stable_va`, i.e. it is allowed on the
  stable-VA path and pinned by the #796 unit tests
  (`weight_offload_on_stable_va_path_keeps_graph_capture`).
- **Managed no-spill VMM is the default (#798).** On native CUDA the
  authority-governed VMM path is selected by default with automatic weight
  streaming when a model exceeds the resolved budget. A model that fits does
  **not** page: the default-flag run measures `FullResident`, offload off, **0
  page-ins**. Growth on this default path is in-place VMM at a stable base VA, so
  a captured decode graph survives KV bucket growth (below).
- **A captured graph survives a VMM remap at the same virtual address (#727).**
  A graph instantiated before `cuMemUnmap`/`cuMemCreate`/`cuMemMap` at the same
  VA replays correctly afterwards and writes into the **new** physical pages —
  sentinel-proven in
  `crates/nxrt-cuda-memory/tests/vmm_graph_remap_gpu.rs`; one physical
  handle mapped at two VAs is readable through either. **Not proven, treated as
  unsafe:** unmapping while a replay is in flight; and `cuMemMap` *during*
  capture returns `CUDA_SUCCESS` but is not proven replayable, so growth is
  issued outside the captured segment. This survivability is the premise under
  #796.
- **Growth invalidation is now conditional (#811).** The engine no longer
  invalidates the captured graph on every KV bucket growth. On the seq-major
  fixed full-context-stride path, growth commits token stripes on demand while
  device pointers and physical shapes stay unchanged, batch-0 addressing is
  capacity-independent, and the mask is fully committed — so the graph is
  **kept**, with a named keep reason listing those four checked dependencies, and
  growth-attributable invalidations fall **3 → 0**. Head-major still invalidates,
  correctly, because it re-strides every head stripe and moves 688,576 bytes per
  growth. A defense-in-depth signature check (device pointer + physical shape per
  binding, compared before/after the commit) forces invalidation if anything
  unexpectedly moved; a negative-oracle test fails if a graph is ever kept across
  a growth that genuinely moved bytes.

### A `captures=0` reading that was a process artifact, not a model gate (#804/#807)

The process-wide `RuntimeConfig` is a snapshot frozen on first read. A
capture-OFF phase that set `ONNX_GENAI_CUDA_GRAPH=0` *after* that snapshot was
already frozen had no effect, and a long-lived process then reported `captures=0`
— which #801 (and a merged PR body) misattributed to a model capture gate. #804
found the real cause was the cached, frozen env value; **two PRs drew wrong
conclusions from that number**. The lesson: anything that reads process-frozen
config must run in its own process, and capture counters must be read per
process. #807 added a debug-only freeze guard that panics if a variable feeding
the frozen snapshot is mutated after freeze.
