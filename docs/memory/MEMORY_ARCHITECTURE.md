# Memory Architecture: Unified Design

> Consolidates memory management design from
> [WEIGHT_OFFLOAD.md](WEIGHT_OFFLOAD.md),
> [DESIGN.md](../architecture/DESIGN.md) §26.11 & §43.2,
> [MOE_SUPPORT.md](../quantization/MOE_SUPPORT.md) §7,
> [MOE_EXPERT_PARALLELISM.md](../quantization/MOE_EXPERT_PARALLELISM.md) §8, and
> [DISTRIBUTED_RUNTIME.md](../distributed/DISTRIBUTED_RUNTIME.md) §3, §5, §12.

**Status:** Design — Consolidated
**Author:** Claw (with Justin)
**Date:** 2026-07-19

---

## Which memory document to read

There are several, and they are not peers. Read this table before trusting a
number from any of them — more than once a figure here has been superseded by a
measurement recorded elsewhere, and a reader with no map has no way to tell.

| Document | Role | Trust it for |
|---|---|---|
| **MEMORY_ARCHITECTURE.md** (this file) | **Authoritative for measured behaviour.** The single source for KV geometry, the §2.1 raw-allocation audit, residency-policy facts (§3.5), and the failure-mode lessons | What the code *does*, with the measurement behind it |
| [WEIGHT_OFFLOAD.md](WEIGHT_OFFLOAD.md) | The offload design plus its **north-star scorecard** (does it degrade into latency, present one number, beat the OS, keep one authority) | Whether offload is meeting its goals, and the WDDM comparison |
| [KV_INSERTION_DESIGN.md](KV_INSERTION_DESIGN.md) | KV insertion/commit design | The insertion contract; geometry lives here |
| [TOKEN_MAJOR_KV_INVESTIGATION.md](TOKEN_MAJOR_KV_INVESTIGATION.md), [SEQ_MAJOR_KV_INVESTIGATION.md](SEQ_MAJOR_KV_INVESTIGATION.md), [VMM_KV_CONTIGUOUS_VA.md](VMM_KV_CONTIGUOUS_VA.md), [GQA_KV_MATERIALIZATION_DESIGN.md](GQA_KV_MATERIALIZATION_DESIGN.md) | **Historical investigations.** Snapshots of what was believed when they were written | The reasoning and the falsifiers, **not** current numbers |
| `docs/research/*` | Sweep reports and feasibility probes | The protocol and the raw table for one experiment |

**Two standing rules, learned the hard way:**

**A design document is not evidence.** Where a design doc and a measurement
disagree, the measurement wins and the design doc is stale — including this one.
This file has been wrong at least three times (Phase-2a scores described as
fp16-sized when the code used `dtype.element_size()`; a stale #811 invalidation
claim; the `layers × 2 × kv_heads = 768` floor quoted as the engine's baseline
when head-major re-packs its bucket dense and never instantiates that geometry).
**The single source is not exempt from verification.**

**Numbers carry their conditions.** A figure without the platform, the model, the
budget and whether the run was solo is not reusable. Wall-clock on the
development box is not evidence at all — identical configurations have ranged
3.9–28 tok/s, much of it the OS paging our own memory (#863).

---

## Current source contracts and cleanup boundary

Resource limits follow [RULES.md §11](../../RULES.md#11-keep-resource-limits-proportional-to-their-purpose)
and [Resource limits](../architecture/RESOURCE_LIMITS.md). Admission and major
allocations use coarse capacity guardrails; ordinary views and small host
objects do not require individual credits. Exact buffer geometry, actual backing
ownership and asynchronous retirement remain correctness contracts. Allocator
accounting and phase estimates cover their stated domains and do not establish
a complete process RSS or CPU ceiling.

The current built-in CUDA allocator is `CudaVmmAllocator`. Disabling dynamic
KV/weight lending changes policy; it does not select the removed eager allocator.
A caller can supply another mechanism through `CudaProviderConfig::memory`.
Historical measurements below retain their original configurations and do not
establish that those configurations remain available today.

| Contract | Canonical owner | Responsibility |
|---|---|---|
| `DeviceAllocator`, `VirtualBacking`, `SharedMapping`, binding and release contracts | `onnx-runtime-memory-api` | Selected allocation mechanism and its independently discovered capabilities |
| `ReservationBacking` | `onnx-runtime-virtual-memory` | Reservation-level reserve/commit/decommit operations with an associated reservation type |
| `MemoryGovernor`, leases, mapped allowances and growth grants | `onnx-runtime-memory-governor` | Capacity policy and physical/mapped accounting |
| `ProcessMemoryManager` | `onnx-runtime-memory-governor` | Registration, allocation transactions and process quotas |
| `CudaVirtualBacking`, `CudaVmmAllocator`, physical-handle pool | `onnx-runtime-cuda-memory` | CUDA reservations, mappings, suballocation and retained physical ownership |
| Weight residency and deferred-release queue | `onnx-runtime-ep-cuda` | Cache policy and stream-ordered retirement |

`ReservationBacking` and the allocator's object-safe `VirtualBacking` capability
operate at different levels. The former implements reservation mechanics; the
latter is discovered from an already-selected allocator and operates on its
allocations. Mechanism contracts are imported directly from `memory-api`; the
governor does not retain compatibility export paths for them.

Physical ownership, mapped attribution and process reservation are different
quantities. Returning a handle to a pool ends a mapping without freeing the
physical bytes. Pending or quarantined releases retain ownership and cannot
refund physical capacity early. These distinctions and existing lifetime guards
must survive simplification.

The [cleanup plan](MEMORY_CLEANUP_PLAN.md) separates host-verifiable interface,
configuration and documentation cleanup from GPU-dependent changes. Compilation
and host tests do not validate CUDA mapping, stream ordering, capture/replay or
throughput. Adoption, pooling, lending and release behavior remain unchanged in
this cleanup.

### Shape evidence and metadata ownership

`KernelShapeFacts` separates positive graph evidence (`Stable`, `Growing`,
`Unknown`) from capture eligibility. A capture denylist can permit an unproven
symbol; that permission does not prove stability. Conversely, `Growing` means
an input or output depends on a growing symbol, not that every call changes its
concrete shape. Session computes these facts during construction and capacity
pinning, and includes them in kernel specialization and prebinding identity.
Changing facts cannot reuse a kernel prepared under the old configuration even
when concrete input shapes match.

Binary broadcast descriptors keep immutable native ownership. Repeated shapes
reuse the published descriptor without a new upload or quota admission; captured
graphs pin the actual owner. A shared workspace lane has unspecified contents
between dispatches, so using it for these descriptors would require uploading on
every call, including repeated growing shapes. Positive growth evidence alone
therefore does not select mutable metadata storage. Such a policy needs device
measurements of both changing and repeated shapes before changing the default.

Broadcast arithmetic, comparison/logical, integer bitwise/shift, PRelu and
TensorScatter kernels publish immutable metadata and the successful launch signature together.
Preparation and GPU submission use a private snapshot outside the shared state
lock; only successful submission replaces the published pair. A failed candidate
preserves the previous proof and owner. Replacement retirement happens after
unlocking, while captured graphs retain their own pins. This publication rule
does not provide concurrent execution lanes or change descriptor storage policy.

Gemm's N-D bias epilogue likewise prepares a private immutable descriptor and
publishes it only after successful submission, without holding its cache lock
over preparation or GPU work. An inactive bias (absent C or beta=0) does not
consult that cache, including on the K=0 empty-product path. Existing Gemm
synchronization and eager-only capture policy remain in place; this transaction
does not establish a cuBLASLt/bias capture contract.

TensorScatter uses this same one-record publication rule for its persistent
stride descriptor and exact dtype/cache/update/optional-index signature. It
snapshots only after ordinary input validation, checking the old proof and
cloning its immutable metadata owner under the same lock. The already-built
invocation signature moves into the private candidate, avoiding deep copies of
the old signature vectors. Both metadata staging and the
launch run outside the state lock, and successful eager submission publishes
one pair; capture only consumes its validated snapshot. A zero-update copy
publishes after the copy submission succeeds, while empty output publishes
without device work. These paths may retain an unused old descriptor but never
consume it under the new empty signature. Nonempty capture still validates the
actual graph-held allocation owner as well as the exact signature. Existing
exclusive kernel execution/capture contracts remain required; this is not a
new execution-concurrency authority.

The TensorScatter device regression covers linear/circular updates, optional
indices, A→failed B→A→B, stable warm allocation/transfer/drain counters, missing
capture-owner refusal, capture-signature mismatch, and independent A/B graph
replay after kernel destruction and old-graph reset. It also covers zero-update
copy and empty-output publication. On the CPU-only development host this test
is compiled/listed and default-ignored, not executed. No CUDA numerical,
lifetime or performance result is claimed from those checks. The CUDA source,
metadata format, physical owner, quota authority and allocation policy are
unchanged.

### Resource allocation granularity

Admission follows physical ownership and independent reclamation, not each
logical tensor or operation. Workspace is admitted per concurrent execution lane
at the graph's planned peak; sequential kernels borrow regions of that lane.
Prepared weights retain grants per independently published/reclaimed artifact
(or a jointly used expert group), and KV grows in capacity blocks or batches.
No per-row, per-tile, per-token or per-expert workspace quota API is needed.
The peak follows actual overlap: take the maximum across serial phases and
sum regions that must coexist, including nested control-flow execution. Concurrent
lanes need separate exclusive capacity. Retain per-artifact weight ownership so
reclaiming one artifact does not require retiring an entire session slab. KV
appends within funded blocks need no new grant; block growth may be batched
without charging the declared maximum context up front.

A warm workspace checkout that fits retained capacity makes zero issuer calls,
including zero-byte requests. Growth, backing creation and actual release are
accounting events. This does not promise zero locks, zero planning cost or zero
issuer calls for transient weight-cache admission. Returning a lane to idle
preserves the charge at its retained physical capacity; a smaller logical view
does not refund those bytes. Idle capacity can be reclaimed under pressure.
Pending asynchronous work, active readers and capture pins prevent reuse, and
quarantined backing retains its charge until physical release is settled.

Eager Host workspace admission can express a validated `CapacityRange` with
required minimum and optional preferred bytes. The pool first selects an
already funded minimum-fit owner, preferring one that also covers preferred.
It never replaces a fitting owner merely to chase the preference. When alignment
forces replacement, an old peak remains a preference and never becomes a new
correctness minimum, including when the next request declares exact capacity.

Cold elastic admission reserves a range atomically in the process books, then
makes one non-reclaiming range claim against the authority, capped by that
process grant. Each gate is released before entering the next authority.
Authority refusal or unsupported range admission drops the provisional process
grant before the existing minimum-only pressure path. Successful admission
immediately refunds process surplus. Preferred bytes never trigger reclaim.
Authorities without this optional capability use the normal minimum-only path;
explicitly ungoverned backing remains reported as unattributed.

The actual capacity enters the same allocation/commit/publication transaction
as exact allocations. One owner retains its real process and authority leases;
allocation failure refunds them, while incomplete physical release preserves
charges and quarantine. This eager Host contract deliberately requires equal
allocation/charge axes and does not reinterpret virtual or shared residency.
Kernel requirements and provider allocation/replacement carry the same validated
range. Native and eager execution, CPU forwarding providers, engine authority
wrappers and persistent plugin lanes preserve it. Serial metadata peaks combine
minimum and preferred independently. Prefix metadata hooks see only their
validated minimum region; final execution retains the full admitted owner loan.
Default and CUDA providers may supply only minimum without changing capture,
mapped-growth or physical-release rules.

Compiled plugin kernels implement `Send`, so their shared compiled-info boundary
serializes host execution. Concurrent ORT Run submissions still require isolated
results and complete execution; they do not imply simultaneous kernel entry.

Shared CPU MatMul helpers consume a mandatory bound operation capability.
Half panels and optional native f32 NN packing are mutually exclusive phases;
serial batches reuse the same loan without issuing quota requests. Missing
optional packing capacity selects Generic arithmetic explicitly. It never calls
an owning NN packing fallback. Existing native half/decode, cached-weight and platform routes retain their
dispatch priority. Platform libraries may still own internal scratch; the bound
operation lane does not account for or eliminate that independent storage.

Fused attention uses the maximum of its QK and PV requirements and drops the QK
capability before rebinding PV. Offers below the complete preferred layout use
the minimum phase; this intentionally does not optimize every partial offer.
Materialized Einsum instead sums its live canonical accumulator and packing
phase into disjoint regions. Its direct MatMul route does not consume that
canonical accumulator. Phase telemetry reports selected bound capacity, which
can include unused fallback storage; it is not touched bytes, allocation traffic,
RSS or a latency measurement. These structural changes add no per-panel or
per-batch admission, but do not establish zero planning overhead.

Native CPU Conv uses one metadata-planned operation lane: required im2col
storage and optional native NN packing occupy disjoint regions and are reused
across serial batches and groups. Pointwise convolution borrows its input instead
of funding im2col. Empty output and terminal NEON depthwise routes need no matrix
lane. A fallible BNNS attempt reserves its complete fallback first, but successful
BNNS execution leaves that fallback storage untouched. An offer that cannot fund
the complete packing preference uses the required im2col lane with Generic GEMM.
Output staging, input widening and BNNS internals remain independent; this
does not establish zero total allocations or latency improvement. Conv uses the
native implementation; the former MLAS Conv integration has been removed. Warm reuse adds no issuer request or return per batch or group.

CPU DeformConv declares one operation lane containing typed output staging,
sampled panels, tile results, neighbor metadata, bilinear stencils and optional
native f32 NN packing. The required regions coexist; sequential groups, batches
and spatial tiles reuse the complete loan. Full and tail matrix plans retain
actual-N strides and share peak phase capacity. Native x86 packing explicitly
uses serial scheduling, preserving caller-tiled execution. Incomplete optional
packing offers select Generic GEMM, while f64 and single-row f32 keep direct-dot
arithmetic. Input widening/copies remain independent. The contract removes
per-tile workspace admission; it is not a latency or RSS measurement.

CPU routed-MoE derives an optional tile preference from actual row layout, capped
at 256 KiB above its original minimum. Cold native admission can now fund a tile;
minimum-only budgets remain valid and warm minimum-fit lanes never grow just to
chase that preference. CPU plugin factories explicitly register
`WorkspaceExecution::SynchronousHost`: one Compute guard lends a separate
StepScoped provider owner to serial nodes and returns it to the CPU pool after
all kernel/helper work, including early errors and unwind. Cold plugin step
admission therefore carries the same bounded preference. Minimum-fit warm
checkout/return stays inside the funded pool without issuer calls. Persistent
owners remain separate and retained by compute state.

`WorkspaceExecution::OrderedDevice` proves ordering only, so device providers
continue to use ORT minimum scratch for StepScoped requests; returning from
Compute does not imply device completion. Unregistered or non-host compute
placement also stays on ORT scratch. No capability is inferred from EP names,
stream pointers or host submission locks. Return failures retire the lane and
preserve provider settlement/quarantine diagnostics without assuming refunds.

Standard CPU `PackedGroupedMatMul` extends the same optional-capacity contract
to strided or unaligned activation rows. Its minimum remains output staging,
one activation-row snapshot and normalized routes. A bounded snapshot tile plus
occurrence order may prefer at most 256 KiB extra; wide rows that cannot fit a
second snapshot keep exact minimum. Borrowed rows retain their existing grouping.
Both row kinds use the same grouped projection loop and share the operator-neutral
`host_rows::TileRows` representation with fused routed MoE. Full route validation
precedes snapshot/weight reads, and full Y staging is published only after all
tiles. No tile or expert acquires resources independently.

Routed MoE fusion also accepts rank-two `X=[T,H]`, router `[T,E]` and output
`[T,H]` when they share the same symbolic token dimension. Bank geometry and
projection widths stay static, and dynamic output restoration must use
`Shape(X)`. Packed grouped projections use the same row-dimension proof.
Changing token counts reuse the existing operation workspace protocol; matching
adds no execution owner or quota callback. Empty token batches request no
workspace and preserve descriptor and affine-scale validation without decoding
packed blocks. Static rank-three activations remain supported. Dynamic rank-three activations
also fuse when removing a static unit axis leaves exactly the router's token
dimension, as in `[1,T,H]` or `[T,1,H]`. General symbolic products, repeated
symbols and nonunit symbolic factors are not inferred by this matcher.

The CPU also fuses the full-axis-Softmax-first grouped topology into
`pkg.nxrt._private::SoftmaxFirstRoutedMoE`. Full-axis Softmax remains outside;
the fused operation ranks its rounded probabilities without renormalizing.
Rank-two X/probabilities/Y may share a symbolic token axis. Router Softmax may
have one or two leading axes whose row count is proved by checked static
multiplication or elimination of static unit axes around that same symbol.
The closed TopK/projection/reshape topology proves the flattened `T*k` rows;
shared route annotations check consistency rather than invent symbolic algebra.
CPU symbolic admission qualifies this topology and row geometry only. Actual
metadata and live bindings still plan the complete concrete phase before reading
bank payloads, including zero-token and capacity-overflow guards. CUDA currently
declines symbolic whole-region admission.
The two banks use the same explicit affine or canonical FLOAT packed encoding
contracts as routed MoE, including mixed pairs. It shares geometry, bank
preparation, complete binding and final Y
publication, with a separate typed mathematical policy. Its one operation lane
holds three complete `T*k*I` float phases, `T*k` selected weights, staged Y,
required activation/probability row snapshots and `E+T*k` indices. Multi-token
packed banks add `T*k` occurrence indices in the same lane. These group routes
by expert for shared block decoding without copying routed inputs. Nonborrowable
activation rows retain the snapshot path for the first projection. Dead phase
prefixes hold grouped sums, then down results are reduced in original slot order;
no extra float phase or per-expert resource request is introduced. Keeping the
whole activation phase lets it invoke the source CPU Exp primitive with the
same SIMD dispatch length and tail. The negated gate is retained across Exp and
negated back exactly for the source division numerator. This avoids substituting
a different sigmoid or adding a fourth activation buffer.

This topology uses contiguous gate/up halves and an unmasked, slot-ordered
combine from +0: zero probability still multiplies a nonfinite expert result.
CUDA explicitly admits affine/affine banks only and declares its existing
warp/footprint bounds inside the CUDA backend; CPU
admits its own phase layout and has no warp-sized route limit. Affine logical
depths may be odd on CPU; a trailing packed high nibble is padding. CUDA keeps
its even-depth constraint in its own admission and runtime preparation. No token or
expert independently acquires quota or scratch. These ownership and arithmetic
contracts are not latency or whole-process-memory measurements.

For the native CPU provider, a fitting Step workspace owner is shared by the
sequential nodes of one execution. At completion the executor returns it to the
CPU pool; the next run checks it out again. CPU does not expose the executor
`workspace_pressure_registry` capability: its `deallocate_workspace` recycles
into its own reclaimable pool, whereas that capability requires actual backing
retirement. The executor's generic pressure-parked lane must not be mistaken for
an enabled CPU fast path. Each fitting CPU checkout/return still locks the pool,
and each kernel still performs live execution refinement and backing validation.
The provider-context transaction gate uses one atomic word for lifecycle and
in-flight count. Normal Active entry/exit takes no context wait mutex; closure
updates the same word to reject new entrants while preserving admitted guards.
Only a closing context's last guard and quiescence waiters coordinate through a
mutex/condition variable. This removes the two context-gate mutex acquisitions
from a fitting checkout, not the pool mutex, atomic contention, owner validation
or execution refinement. It is a structural cost reduction, not a measured
latency claim. Completed CPU storage remains globally reclaimable in its pool;
no new cross-run lease or untracked retained owner is introduced.

The `cpu_three_node_runs_share_one_checkout_and_warm_calls_keep_the_original_grant`
regression wraps the real CPU provider only to count boundary calls. After one
cold run, 64 warm runs of three real packed projections perform 192 refinements
but only 64 provider checkouts and 64 returns, with zero additional issuer
callbacks and one unchanged physical owner. Trimming the completed pool owner
releases its charge; the following execution must fund a new owner. This tests
call granularity and accounting, not nanoseconds or lock contention. Likewise,
the 1,036,816 calls in the historical packed-activation study are the aggregate
of 136 processes and 320 windows, including setup controls, not one inference.
That study did not qualify its timing cells and cannot establish negligible
checkout overhead.

Native metadata workspace preparation is memoized by the compiled kernel entry,
not a raw kernel address or an executor-wide identity table. Each entry retains
at most its latest provider-context key and canonical input/output dtype, shape
and presence facts; absent, unresolved and scalar outputs remain distinct.
Successful `Ready` and `Deferred` answers are both reusable. Failed metadata
queries do not replace a valid answer. Evicting or reconfiguring a kernel drops
its memo. Prepare-only traversal of cached entries and their actual dispatch
share this same memo; cold nested-bound collection that creates temporary kernels
still queries those temporary kernels directly.

Every launch still calls execution refinement with the current views, including
after a metadata hit, backing trim, address/stride change, or previous execution
failure. Execution plans, pointers, owners and final runtime-value requirements
are never memoized here. Operators declaring no workspace keep the original
uncached live path, including rejection of an undeclared nonzero request; they
pay no memo geometry comparison or context read. Warm metadata comparisons use
borrowed facts and allocate no Host storage. The three-projection regression
queries metadata three times at cold start and zero times during its 64 warm
runs, while all 192 live refinements remain. A native MoE regression switches
contiguous/strided packed input layouts through the same compiled kernel and
cached Deferred answer, and checks the precise changed staging demand each time.
These counts establish avoided queries, not a measured latency improvement.

CPU `BlockQuantizedMatMul` likewise admits projection scratch, final output staging
and strided compressed-weight staging as one composite, together with any
activation/bias conversion storage. Contiguous aligned F32 inputs need no
conversion region; half, strided or unaligned inputs convert directly into
separate admitted f32 regions while preserving bulk conversion implementations.
Nonempty metadata is Deferred; live refinement resolves actual source layouts
on every launch. The
packed region is zero for contiguous weights and otherwise one logical packed
payload rounded to f32 alignment. Dense-cache hits do not copy or initialize
that region; retaining its admitted capacity permits a streamed fallback without
another request. Hashing walks the source directly and payload copying starts
only after complete backing binding. Input conversion has the same full-binding
guard. Empty output validates source descriptors without reading any payload.
This removes the former execution-time packed and input payload Vecs without
adding pool or issuer
calls; it establishes ownership/accounting, not a latency improvement.

CPU `BlockQuantizedMoE` includes strided compressed-weight staging in the
same whole-operation workspace as decode scratch, FC activation banks and the
output accumulator. One serial byte lane holds the maximum non-borrowable FC
payload for a single expert, rounded to f32 storage alignment. It is additive to
the other live regions, never the sum of FC payloads or an expert/top-k multiple.
Contiguous expert tails borrow their original bytes even when the outer expert
stride has padding or is negative; these layouts require no packed copy lane.

The same composite includes conversion regions for input, router logits,
optional router weights and the three optional FC biases. Their actual views
select direct aligned F32 borrowing or an exact logical f32 snapshot. All six
can remain live across experts; capacity is the sum of non-borrowable present
sources, without a top-k multiplier. Absent optional sources use no region.
A shared private descriptor serves MatMul and MoE storage validation/borrowing;
MoE still rejects non-F32 sources. Full binding precedes conversion, routing,
hashing and compute. A twelfth outer region contains the private typed routing
arena, so internal partitioning adds no independent owner, pool or quota call.

The routing arena holds `rows * min(k, experts)` decisions and stable bucket
indices, expert cursors/prefixes, TopK indices/selected weights, and softmax
storage only without aggregation weights. Checked typed layouts preserve their
maximum alignment, including padding in whole-operation admission. Decisions and
bucket indices stay uninitialized until every logical entry is written; a
published plan borrows immutable typed slices through the dispatch. Counts and
prefixes group routes in O(experts + routes), preserving expert order and each
expert's token order. TopK comparisons, special float handling and normalization
retain one shared slice-based numerical implementation; grouping starts only
after score-order denominators are complete. The existing owned routing helper
for other CPU MoE paths delegates to that same checked implementation.

BlockQuantizedMoE no longer creates routing payload Vecs or per-expert task Vecs.
Rank/index conversion metadata and the plain MoE operator's owned grouping plan
remain.
Counts/prefix initialization and index indirection have costs; this proves
ownership and accounting, not zero mallocs or a measured latency improvement.

Plain floating `MoE` includes eight named source regions beside its two FC
banks and output accumulator in one eleven-region operation workspace. Aligned
contiguous F32 sources borrow their original storage; half, strided and unaligned
sources snapshot to exact f32 regions, including expert weights and optional
biases. Shape-only nonempty preparation is Deferred because strides and addresses
are not metadata facts; live refinement computes the current bound without
repeating the metadata hook. Complete binding precedes every floating payload
read, including bias conversion. All source snapshots remain live until final
output publication, preserving input/output overlap. Empty output still validates
source descriptors and shapes but reads no payload and reserves no conversions.
Plain MoE's owned routing/grouping plan remains; this change removes floating
source payload Vecs, not every allocation. The former MLAS batch metadata and
integration have been removed.

ONNX integer `QMoE` now uses the same arena and immutable task views. Its two FC
banks, score-order contribution storage, decoder scratch and routing arena form
one five-region operation workspace. Shape-only bounds include FC2's expert axis
and aggregation presence; the existing Ready memo path remains reusable. X/router
copies and routing follow complete binding. Other quantized input materialization
and weight-admission metadata retain their existing paths.

Routing decisions preserve original score order and retain that decision index
as the contribution slot. Stable expert bucketing never renumbers slots; QMoE's
final +0, row-major, score-order `+=` scatter remains unchanged. After routing,
dead TopK index storage becomes the ascending active-expert list. After bucket
writes complete, dead cursors become counts derived from immutable prefixes.
A private-field `ExpertGroupCounts` view publishes unique membership and counts
without another map, mapping closure or raw-iterator uniqueness contract. Metrics
retain their zero-count membership semantics in checked fixtures and preserve
lock order, atomics and saturated accumulated fields.

Prefetch still checks eligibility before consuming selected IDs, taking payload
locks, pinning entries or requesting grants. Only expert IDs and weight loading
cross to the worker; borrowed task views and workspace remain on the main thread
through scope join, including failures. Zero-row execution uses an empty immutable
plan and retains the prior metrics path without reserving routing storage.

For nonempty output, shape-only preparation returns `Deferred`: it cannot know
strides, and a conservative reservation would retain unused high-water capacity.
Execution refinement validates actual Host views and admits the precise composite
before payload reads. A logically present but unresolved packed bank must be bound
to readable storage first. Cached metadata still reuses its preparation result;
actual layout changes are refined on every dispatch. Empty output requires no
workspace or payload access after geometry validation.

Constant identity hashes logical bytes directly without retaining a materialized
copy, preserving content hash, source/mmap provenance, layout, role and expert
identity. Dense cache construction copies a strided FC only after the complete
expert group has a grant; streamed FCs use the same serial lane. Dense hits do not
touch it. Arbitrary byte loans revoke the lane's f32 initialization proof, and a
subsequent float loan must initialize its prefix again. Standalone packed MatMul
still materializes strided compressed input on its existing fallback; this change
does not claim all CPU temporary allocations are governed. Host numerical,
allocation-observer and Native Session admission tests establish these boundaries;
no CUDA execution or inference-latency improvement is inferred.

CPU derived-weight payloads also treat zero bytes as an explicit empty grant.
An empty grant cannot split off positive bytes; a zero-byte split of any grant
produces another empty value without cloning an accountant lease. Positive
governed payloads still claim and retain their exact physical capacity, and
partially split owners return only their own bytes. This removes empty
projection-group admission callbacks without relabeling zero capacity as the
unbounded local/ungoverned mode. The configured source's one-time zero-byte
authority anchor remains validated at construction; it is not a payload claim.
QMoE uses the same empty-owner conversion for on-demand and transient experts.
Direct issuer-counter tests cover empty groups, full-capacity pressure, mixed
zero/nonzero groups, positive construction peaks for empty final payloads,
positive splitting/retirement and zero-capacity rejection.
This establishes callback behavior, not a measured inference speedup.

CPU derived-weight group control metadata uses inline storage for the common
one-to-three projection set. Larger groups spill normally; inline capacity is
not an eligibility or budget limit. Block-format MoE uses the same storage for
its short projection/source/key/size/spec lists. Payload buffers remain separate,
exactly charged owners; whole-group missing-build peaks are still preflighted
once, and cache entries are published only after every builder succeeds. The
[allocation diagnostic](../benchmarks/weight-group-metadata/README.md) scopes
its result to private warm cache-hit metadata, not routing, numerical compute,
whole-kernel allocations or inference throughput.

### Synchronous Host derived-weight admission

`BlockQuantizedMatMul` separates physical workspace ownership from derived-weight
payload construction. Live preparation declares an exact, positive Host minimum
when a dense projection is eligible. The caller uses `resolve_execution` with
its explicit synchronous Host service and retains `ResolvedWorkspace` through
validation and execution. Q8 arithmetic, empty work, zero dense bytes and
cache-ineligible projections retain their ordinary Ready preparation.

The physical loan is established before the weight cache returns a retained
reader, an owned cold build ticket, or a per-dispatch refusal. Only a capacity
refusal with an offered `tight_target` permits one exact physical replacement
and retry. That target combines the kernel minimum with the caller's proven
shared-lane floor; preferred bytes and historical retained peaks are excluded.
Unknown downstream requirements never authorize retirement. Eager can certify
its single-kernel scope. Native Session currently uses a validated existing
metadata collection. A partial collection preserves its known minima as a
`Retained` floor: these bytes participate in Fit but cannot authorize retirement.
Control-flow loans carry separate persistent and step floors alongside their
replacement policy. Nested executors combine known minima and alignment while
always withholding retirement permission; an unknown enclosing scope cannot be
certified by a child's local collection. This passes two small values through
existing scope entry without graph traversal or allocation on dispatch.

A real If test removes the prepared physical owner, then verifies that the child
restores the enclosing 64-byte minimum before requesting its 160-byte weight
payload, although its own minimum is only 8 bytes. Eligible root Runs now
refresh dependency-aware metadata as described below; stable hits do not add a
whole-graph collection prepass.
The ORT bridge currently supplies an unresolved floor.

Root collection delegates each metadata node to one `collect_workspace_site`
implementation. Its result keeps bounded Ready metadata separate from exact
shape evidence and preserves each Deferred reason. Scope aggregation consumes
these same facts for reservation peaks and retirement minima. This is preparation
for incremental refresh; the extracted function does not itself add Run-time
collection. Dependency tracking must follow actual resolver reads, including
missing symbol bindings, output metadata, shape-derived integer expressions and
any growing-symbol maximum used for a bounded fallback. Collection now records
those symbol reads through the existing recursive resolver and the common substitution rule. Signatures retain both bound values
and missing bindings; unrelated symbol changes can hit the existing metadata
memo. KV-capacity fallback records all participants in its maximum, including
missing ones. Output and nested-site metadata use the same reader. This records
metadata only during collection; validation compares the stored reads without
creating a new dependency map. Provider context, external bindings and
configuration still guard reuse. Relevant compiled instances subscribe weakly to a collection's
validity flag. Destruction and mutable reconfiguration invalidate that flag;
a same-key recompile cannot reuse the old proof. Changing only the metadata key
on the same fixed instance transfers its subscriptions. Validity checks read one
atomic flag rather than polling every compiled site or global cache miss/eviction
counts. Retirement and child-scope inheritance recheck it at use, so invalidation
during a Run also revokes permission. Both use sites also compare the current
provider workspace context against the collected context.
Cold registration prunes abandoned subscriptions and deduplicates the current
site membership. Each compiled entry weakly observes a per-site ownership token, held by
the cold builder and then its published validity. Replacing a site's
token revokes its old instance's membership: delayed destruction cannot invalidate
the replacement, while other sites still served by the old instance remain
protected. Builder finalization rejects an instance invalidation that occurred
during collection rather than publishing that candidate. Abandoning a candidate
drops its own tokens and preserves the prior published collection.

Full cold construction gives each candidate its own flag and tokens. A token
tied to one flag cannot be moved into a different scope flag. Root patches use
a stable-scope commit protocol to preserve unchanged memberships. Peak decreases
and invalidated instance scopes can still require full scans; the complete
producer is not unconditionally O(dirty).
The common single subscription stays inline. These witnesses retain
neither kernels nor their resources and issue no quota calls. Shape-fact updates
continue to clear the scope memo.

Collection also builds a symbol-to-site reverse index from these same resolver
reads. Site identities include the nested scope, so equal node IDs in different
graphs remain distinct. Run uses a reusable refresh frontier instead of a validity
boolean: configuration/lifecycle changes require a rebuild; changed watched
bindings select and deduplicate exactly their consumers. Unchanged bindings do
not allocate a dirty list; once capacity is established, the list is reused.
A Run without a collection keeps the prior fast path and skips the extra provider
context query. This classification neither issues quota calls nor scans graph
nodes. It gates reuse of the existing proof and selects root patches during
explicit preparation and eligible root Runs.

Each registered site now retains one canonical preparation result. One checked
constructor derives reservation peaks, retirement minima and a pending-site
index from those results. Exact and bounded root results require a retained
compiled-instance membership; bounded shapes contribute only reservation
estimates. Temporary nested results preserve the existing Fit estimate while
withholding retirement. Temporary results cannot be installed as root evidence.
The constructor rejects mismatched site/result counts or invalid instance proof
instead of silently dropping entries during aggregation. Deferred reasons remain
owned by the site result once; reports borrow them through the pending index,
preserving traversal order and diagnostic text. The current constructor still
performs a cold full summary. Both cold construction and staged root patches
use the same contribution classification; collection is not an inference prepass.

Explicit prepare now stages root-only symbol changes as per-site patches. Only
affected roots resolve metadata or obtain new instance subscriptions; unchanged
sites retain their results and memberships. One temporary Arc to the existing
metadata collection permits staging without copying its result tree. After
physical reservation succeeds, commit checks the base/context/configuration,
requires unique metadata ownership, revalidates compiled instances and prepares
weak subscriptions before changing the authoritative data. A failed reservation,
retained historical snapshot or interrupted subscription phase leaves the old
metadata unchanged. Genuine kernel eviction during staging still invalidates
its old proof; rollback must not resurrect a retired instance.

Commit replaces the selected results/dependency edges and memberships together,
then re-enables the stable validity flag. This also handles delayed destruction
of prior variants. The 65-node regression changes one root repeatedly and checks
one metadata-cache lookup, no re-registration of the other 64 memberships,
actual variant eviction, peak decreases and failed physical admission rollback.
Cold registration now retains each root's actual plan position separately from
its dense workspace SiteId, so metadata-free nodes cannot shift the lookup. A
patch directly checks that position against the registered node. The dependency
index stores forward read edges alongside reverse consumers; commit only visits
old symbols of affected sites. Shared symbols are filtered once per batch, and
new consumer lists merge as a batch rather than repeatedly shifting arrays.
Unrelated symbol entries are not scanned during edge replacement. Root/nested
identity and origin must match before a patch can commit. The implementation
updates summaries from changed contributions when each replaced maximum is
covered by new contributions. Minimum, preferred capacity and alignment are
checked independently for reservation and retirement, in both lifetimes. A
possible peak decrease or a per-site uncertainty/Deferred change falls back to
a full fold over borrowed results. The fast path reuses the pending-site index
without cloning it; replaced canonical results supply current diagnostic text.
Unchanged membership validation skips scanning while the scope flag is current;
an invalid flag requires validation at both staging and commit. These checks
do not issue quota calls. The 65-node regression also verifies zero full-summary
visits for covered growth and a full fold for decreases; this is a traversal
measurement, not a latency or RSS benchmark. Nested changes and context/configuration changes still use full cold
collection; temporary nested estimates never gain retirement permission.
Workspace collections distinguish `ReservationBounds` from `ExecutionExact` in
the memo identity. Explicit prepare may use configured/KV ceilings for unresolved
axes. Automatic Run stops at Deferred immediately when exact metadata cannot
be resolved, before reading upper-bound dependencies or compiling an estimated
specialization. It never reuses a reservation memo as an execution memo. Full
and patch construction reject bounded Ready evidence under ExecutionExact.
Automatic exact execution metadata classifies child workspace boundaries at
executor construction, alongside the complete workspace-site diagnostic list.
Each unclaimed direct child that may use workspace retains one real Metadata
site witness with its full nested attribute path. Cold inventory traversal is
ordered by owner and attribute, including when the witness lives only in a
grandchild. A proven workspace-free child contributes no unknown; an opaque
claimed graph kernel owns its internal children and contributes no duplicate
boundary. Unsupported partial metadata remains potentially workspace-using.

Run collection uses one unconditional Deferred contribution per recorded
boundary, without re-querying provider claims/capabilities or visiting its
leaves. The witness supplies neither bytes nor an instance certificate. Its
non-root scope prevents any current root admission from discharging the
unknown, and root symbol patches retain it. Actually selected child executors
continue collecting their own exact input/capture bindings and live instance
memberships; their success cannot certify other parent branches/signatures.
Explicit prepare retains the complete recursive reservation walk and per-site
pending diagnostics. This reduces repeated metadata work and placeholder count;
it makes no latency, RSS or device-throughput claim.

A singleton-variant regression uses a real data-dependent Compress output,
configured max 4096 and a backend that accepts actual lengths but rejects that
estimate. Repeated Runs and actual shape changes do not construct bound variants;
changing an unrelated capacity does not enter the dependency index or refresh
its memo. Explicit prepare still attempts its bound, and a failed attempt leaves
the execution memo unchanged. Another If regression adds a Metadata root leaf
and an unselected branch whose kernel factory would fail, ensuring this root
producer also avoids unselected-child construction.

Eager Runs with synchronous Host workspace support now publish metadata
without requiring explicit prepare. The build-time root Metadata-site gate keeps
graphs without such sites off the additional context path. Pinned/captured
execution and overridable initializer inputs do not automatically
collect; the latter still lacks a reusable override-fact certificate. After
initial compilation, collection runs before artifact-use acquisition. A new
candidate can register producers, so finalization is checked again before use.
Stable metadata hits neither query kernel workspace metadata nor finalize again.
Collection publishes no physical ownership and reserves no preferred workspace;
HostAdmission still establishes the minimum before weights and upgrades only
after weight funding. Automatic refresh preserves optional-refusal history.
Dirty selection reuses the frontier's Vec, including ordinary error returns;
publication alone restores current status. Actual context/instance checks remain
at dispatch and child inheritance. Dynamic block-shape tests exercise Run-only
root patches; cold admission tests compare explicit preparation with no prepare,
retain later-site minima, reject unknown successors and check warm quota/query
stability. These counters do not establish inference latency or RSS gains.

Explicit prepare recursively queries temporary child kernels. Their estimates
remain available for reservation and Fit, but their destruction withholds shared
lane retirement permission even when their metadata query returned Ready. The actually selected child executor now also collects metadata after binding
formal/captured inputs, using its own retained compiled entries. Its local
summary protects later child minima before cold weight admission. Borrowed-scope
combination still downgrades to Retained, so a resolved child cannot authorize
retiring an unknown parent lane. These local certificates do not certify the
parent graph or an unselected branch. An actual If regression checks that an
8-byte parent lane grows to the later child minimum of 64 before the first
160-byte weight request, while a 128-byte parent lane under a 256-byte budget
refuses those weights without Tight. Warm child Runs query no additional
metadata or quota.

Actual Loop and Scan regressions additionally execute both legacy QMoE and
BlockMoE bodies. Loop checks two successive applications; Scan uses two distinct
input slices and verifies their output order. They exceed the child signature
LRU capacity, retain an old metadata Arc, and verify that eviction revokes its
flag without retaining the kernel. Revisiting the evicted shape rebuilds its
plan; a recent shape remains cached. Separate tests keep one signature plan and
switch Rayon widths 1 → 2 → 1: each transition queries metadata once, the old
context is rejected, and warm Runs query none. Warm physical allocation
identities stay unchanged. With an explicit 64-KiB dense retention ceiling,
BlockMoE adds no warm quota callbacks. Inline legacy QMoE instead has a measured
control count of eight transient claims and returns over four two-step Runs.
Previously it needed 16: governed uncached serial execution now reuses one
complete expert allowance and backing across its selected expert groups within
each invocation. It requests nothing ahead of the first load; declines retain
per-expert retry order until the first success. The allowance remains held
between groups and ends with the invocation, so competing requests cannot take
it during that interval. Fixed source geometry and a compute-only borrow keep
that allowance out of retained state. Single-group, zero-payload and ungoverned
cases keep their previous handling. The same window retains the original
mmap/offload bookkeeping when used there; uncached sources do not gain fake
cache operations or residency statistics. Source/read/refill failure, compute
error and panic keep the payload/grant destruction order. Tests exercise both
source modes across quantization widths and gates, refusal-then-success, backing
address reuse and injected failures. The mmap offload retention path still does
not accept inline banks; an expert-cache ceiling alone does not change that
eligibility. This is not a default-QMoE zero-callback claim. Both cases release
issuer/process usage to zero at teardown.

A separate [M1 Max single-thread Session comparison](../benchmarks/2026-11-30-m1max-qmoe-uncached-window/README.md)
measured a four-group paired CPU reduction of about 0.521 µs (about 2.5% of its
baseline arm median) under predeclared controls and a same-binary null. The
one-group control was unresolved. This is a small uncached QMoE fixture result,
not full-model throughput, CUDA performance or a measurement of quota cost alone.

These are local child-cache proofs. They do not certify every future signature
or unselected branch for the parent graph. Promoting them into parent retirement
certificates still requires that broader identity/lifecycle proof; matching a
shape/key across recompilation is insufficient under the fixed-kernel workspace
contract.

The Block execution plan owns the reader/ticket/refusal. Execution consumes it
instead of admitting weights again, and builds payloads only after complete
input and workspace binding checks. Dropping an abandoned guard or failing
execution returns the unused ticket. Repreparation drops old ownership before
another cold request; a fill ticket is not reentrant on its cache. Refusals are
not permanent negative-cache entries.

The canonical typed builder uses the ticket's admitted sizes, validates exact
payload/allocation sizes, and publishes only after the whole group succeeds.
Cold tickets are boxed to keep their owned key metadata out of warm inline
state. Hits and refusals do not construct that box. A transient source that
builds on every call can therefore pay an additional metadata allocation on
every call; this is not a claim of zero allocation or measured latency cost.

Real CPU pool tests cover historical-owner retirement, an admitted but unbuilt
payload, abandonment, short-loan rejection, execution failure, cached numerical
reuse and final retirement. The ORT private-Block test executes with CPU fallback
disabled. These tests establish the resource flow, not throughput or RSS.
Block's admitted dense path now calls the borrowed dense operation plan: its
streamed projection and native NN scratch are mutually exclusive phases in the
same first composite region. Output, packed-input and activation/bias staging
remain disjoint live regions. Optional packing is requested only after a funded
weight ticket/reader; a declined weight preparation does not request it. The
minimum executes a portable dense fallback when native scratch cannot bind.
If full dense-f32 expansion itself is unaddressable, only that optional cache
candidate is declined; representable compressed storage/minimum planning remains
streamed. Packed-input and mandatory composite geometry errors still propagate.
External backend internals and other kernels' owning GEMM paths are not made
governed by this change. Complete admission/execution latency remains unmeasured.

### Node-owned Block derived weights

`BlockQuantizedMatMul` binds one `Arc<BlockNodeState>` through the existing
node-run-state callback. It owns the dense cache and constant-source identity
memo together; shape-specific matrix plans, workspace layouts and admission
tickets remain in each kernel. This survives complete retirement of compiled
shape variants, without a global or cross-Session cache and without cloning a
second accounting authority. Idle payloads remain eligible for ordinary
source-domain pressure reclaim.

Binding checks K/N, storage format, arithmetic, cache limit and the exact
DerivedWeightMemory source (including its holder/domain), rather than merely
comparing authority identities. A live projection plan forbids rebinding.
Mutable packed inputs remain transient and never become constant by sharing
node state. Integer-Q8 and disabled-cache kernels do not bind this state.

The real Session fixture first reproduced 1820 decoded bytes growing to 3640
on its second activation shape. It now retains one payload per node across
shape changes and complete compiled-variant retirement, keeps peer Sessions
independent, validates mutable weights changing at the same input address, and returns all charges after
owner teardown and workspace trim. Kernel fixtures also verify that a new
shape reuses the constant digest and does not share a live execution plan.
These are resource/correctness results, not model throughput or RSS claims.

### Provider-owned cold replacement

Cold replacement borrows the caller's `Option<WorkspaceAllocation>`. The option
retains the original owner until the provider actually takes it for retirement.
CUDA rejects real stream capture before release-barrier waiting, growth grants,
synchronization or that ownership move; allocation has the same early guard.
A published kernel plan alone does not prove the caller still has backing:
pressure may have retired an idle lane or a different caller may be cold. Thus
capture admission belongs at this physical allocation boundary, including
captures started directly on the stream without runtime flags.

Provider replacement now owns the explicit synchronization boundary previously
performed by Session dispatch. A sync error or panic before `take()` leaves the
owner funded and available for restoration. Session preparation and dispatch
share one reservation helper with an ownership-only restore guard; its Drop
restores only the owner still present, without callbacks or synchronization.
Once consumed, a failed release/allocation leaves the caller slot empty and must
not resurrect or retry the owner. Existing settlement/quarantine keeps physical
charges until verified retirement. ORT borrows its backing slot directly and
retains its existing failed-Compute retirement policy. Fitting and zero demands
do not enter this cold boundary, so its driver capture query and synchronization
add no warm quota callback, provider call or query.

Host regressions cover pre-consumption sync error/unwind with unchanged address,
capacity and authority callbacks, successful retry, and consuming release failure
with retained quarantine charge and no second release. Existing allocation-failure,
child-loan and ORT lifecycle tests retain their coverage. Device fixtures check
raw stream capture rejects both allocation and replacement without manager-state
or forced-sync changes and without consuming the old owner. Those device checks
still require CUDA hardware to execute.

The canonical `workspace_requirement(inputs, outputs)` hook describes the views
that the kernel will actually receive after graph lowering. Output facts retain
present/absent positions and distinguish unresolved geometry from a known scalar.
Planning uses the same physical-versus-logical shape rule as dispatch. Output
capacity, dtype and presence participate in workspace plan caches; external
binding geometry and strides also invalidate session preparation. A known backing
capacity alone must not invent an unresolved logical output extent. Output facts
contain no storage pointer or new owner and require no separate quota protocol.

The EP contract remains metadata planning plus an exclusive workspace borrow;
common runtime ownership handles admission and pooling. Internal bank partitioning
is an EP implementation detail, not a collection of separately charged resources.
The kernel declares/refines layout requirements and consumes a borrowed view;
the provider supplies backing and completion evidence. Providers do not need
per-kernel budgets, private scratch pools, or a second quota ledger. Context
retirement guards, asynchronous settlement and capture pins remain separate
contracts rather than one retention flag.
A successful request that actually synchronizes and validates its device work
can return both physical lifetime peaks (`SessionPersistent` and `StepScoped`)
to one reclaimable idle cell per root executor lane. Placement is explicitly
Active or Idle, separate from completion proof. Active access, including an empty
lane, never consults the idle mutex. Only an Idle-to-Active transition restores
the pair, once; completed publication takes one more lock. Ordinary synchronized
runs therefore use two lane-level locks, rather than a per-node lookup. A
successful deferred lane stays Active between clean output reads and subsequent
runs and adds no idle lock, issuer, consume or synchronization callback.
The next fitting run takes back the same owner and original charge. The provider
opts in by exposing its existing workspace authority's pressure registry through
`workspace_pressure_registry`; registration is cold and does not create a holder,
budget or provider-private pool. Without that capability, the executor preserves
Persistent retention and the normal Step provider retirement path. Zero
requirements do not enroll or allocate.

Pressure removes only idle owners and invokes the original provider release path
outside the cell lock. Selection uses actual physical charge where available,
taking the smallest complete allocation sufficient for the request and leaving
the other lifetime warm. If neither suffices, it may retire both; regions are
never split into quota tickets. The unselected owner remains in the cell before
unlocking, so concurrent restore cannot duplicate or lose it. Consuming release
failure never reinserts or refunds the failed owner.
It may wait for allocation-specific settlement on that cold
path; only verified release reports the retired authority charge. Active and
capture-referenced owners never enter the idle cell. Any installed capture,
lane pin or parent loan retains the whole pair. Capture-resource collection first
activates the pair before borrowing its address pins. Pending device-binding runs
continue through provider deferred retirement, so zero warm issuer calls are not
claimed for that path. No per-token completion synchronization is added.

Successful device-binding execution now distinguishes `AwaitingValidation` from
unknown/error/prepare-only `Pending`. Only the successful state may retain an
unpinned active workspace pair awaiting its exact validation generation. It remains
charged and outside pressure-reclaimable idle storage. Existing full, partial
and zero-byte output-binding reads establish their normal host boundary and
consume validation; reading an unrelated input or another executor's completed
output does not manufacture this receipt.

The provider's optional `poll_device_validation_completion` observes an existing
registration/owner/generation without synchronizing, consuming/resetting validation,
issuing device work or allocating. Its default is Unavailable, which preserves
the original provider retirement path. CUDA uses setup-owned host slots and
Acquire/Release-published flags with a generation recheck; the same classification
serves both observing and consuming completed results. Pending never becomes
completed merely because begin succeeds, DeviceId matches, a fence defaults, or
a physical transfer has finished without clean validation.

Before the next submission can replace the token, and before public metadata
preparation can reuse/replace the old owner, the executor resolves the previous
successful deferred generation, including executions with only persistent or
zero workspace. Failure preservation is independent of whether a Step slot
exists. Complete/clean permits fitting capacity reuse
without issuer or synchronization calls. Pending asks the caller to read a bound
output or finish the existing request boundary. Nonzero flags, stale/foreign
identity and observation errors cannot publish idle capacity or open a new
workspace generation. Unknown/error `Pending`, including host failure with zero
device flags, keeps the original retirement/settlement/quarantine path. Explicit
boundary failure also removes successful-deferred eligibility.

Capture pins and parent loans keep their existing ownership priority. A child
cannot observe a root receipt or move a parent owner into its idle cell. No
per-region ticket, new budget or per-token completion synchronization is added.
Host regressions prove one physical owner/charge across full/partial/zero output
reads, zero warm issuer callbacks and no new consume/sync calls, pending/failed
refusal, cross-executor isolation, and pressure eligibility only after exact
completion. The CUDA fixture covers receipt scope over a stream-ordered caller
workspace write and stale/foreign generations; it is compile-checked here, not
run on a device. CUDA replay, asynchronous behavior and throughput remain
unmeasured.
Installed capture addresses also prevent workspace replacement: preparation or
runtime refinement that needs larger capacity or alignment must first retire all
referencing graph slots. This preserves the old owner on refusal. Host contracts
cover the ownership, pressure and failure paths; CUDA execution and throughput
still require a device runner.

### ORT persistent workspace adapter

The ORT adapter serves `StepScoped` workspace from ORT scratch and nonzero
`SessionPersistent` workspace from the original provider only after explicit
execution-domain registration. Unknown ordering is an actionable error, never
`None` or a downgrade to ORT scratch. Compiled info and each compute state retain
the provider independently. Facade release cannot shut down an owned provider
before those references end; kernel resources drop before the final reference.
Shared factory owners retain their existing teardown policy.

One exclusive workspace lane belongs to each `ComputeState`. Sequential nodes
borrow the same retained peak; coexisting states own independent backing.
Because `Kernel` requires `Send`, not `Sync`, a compiled-info execution lock also
serializes host calls from different states sharing those kernels. The lock order
is compiled info then state; kernel panic poisons the shared info for all states.
These host locks do not establish device completion. Fitting
requests make no provider or issuer calls. Growth preserves both capacity and
alignment high-water marks using the provider's borrowed-slot `replace_workspace`;
teardown releases through the original provider. Failed replacement cannot
resurrect a consumed owner or refund unsettled storage. Any failed Compute
retires its lane, and a panic poisons its host lock, preventing later submissions.
No per-node pool, quota ledger or new kernel resource protocol is added.

Host exclusivity does not prove device ordering. The unsafe factory registration
contract requires synchronous completion or a fixed ordered execution domain
covering all workspace uses, including dependencies from helper streams and error
paths. Built-in CPU and CUDA plugins register explicitly. CUDA binds the proof
and its preflight closure to the same constructed runtime and compute stream.
Before uploads or execution, once per Compute, the closure queries the actual
stream capture state and rejects active/unknown capture: ORT external graphs do
not yet carry caller-workspace pins. This is a driver status query, not a device
synchronization or provider/issuer call; its GPU performance cost is unmeasured.
CPU requires no preflight callback. Provider settlement remains mandatory for
growth and release even when device submissions are ordered.

The adapter does not enroll retained state lanes in a new pressure responder.
Shared-provider locking stays confined to backing creation/replacement/release,
outside ORT callbacks. A responder that reentered that mutex during allocation
would deadlock; idle-state pressure reclamation needs a release capability that
does not reenter the outer mutex. State teardown returns backing to the existing
provider path, whose retained physical pool stays charged until actual release.
Host C ABI tests use real governed backing, zero-byte issuer positive controls,
serial peak reuse, failure retirement and preflight refusal. They do not prove
CUDA execution, asynchronous ordering, capture behavior or throughput.

### Scoped control-flow workspace loans

Native control flow loans the actual parent workspace owners for the duration of
a child run, replacing copied raw `(base, length)` inheritance. The parent is
paused; a stack guard moves the two lifetime-separated owners into the child and
returns their final state on every exit, including errors and unwinding. Grandchildren
continue borrowing the same root owners. No child-private budget is created.
The exact provider Arc must match, and a child with private active/idle owners or
installed graphs must retire that independent state before accepting a loan.

A loan marks enclosing completion Pending before work. Child idle restore and
recycle are disabled during the loan, so no child pressure pool can capture the
parent owner. Only the enclosing execution boundary can establish completion.
The guard's Drop only moves ownership and clears the loan policy; it performs no
provider callback, release, synchronization, allocation or fallible operation.

Fitting warm demands borrow the retained region with zero issuer callbacks.
Cold growth uses the original provider's synchronization and consuming replacement
path; bytes and alignment both retain their high-water marks. Every enclosing
capture slot's replacement policy is propagated through all nesting levels.
Independent child capture is refused; installed graphs keep their original
address-growth protection. Preparation reports distinguish complete metadata
bounds from deferred execution-time demands; neither is a capture-readiness proof.

Host regressions cover nested cold growth, one real authority owner, warm zero
issuer callbacks, parent Verify-slot refusal, consuming replacement failure,
planner/kernel errors and unwinding, child idle isolation and provider identity.
Actual backing span/alignment checks apply before both ordinary and kernel-sized
launches. Host tests and GPU-target compilation do not establish device numerical,
asynchronous lifetime, capture replay or throughput behavior.

### Workspace capture ownership

The canonical owned-capture hook accepts caller resources alongside kernels.
At each capture segment, the executor obtains real `OwnedView` pins from its
binding-owned workspace lanes; it does not create a pin during normal inference.
The installed graph retains those pins, and premature owner release remains
refused while any segment references the allocation. Growth and pressure
retirement still require graph retirement first; refusal or quarantine is not
used as a normal release sequence.

A workspace resource carries a private span derived through binding validation,
including the provider-context identity. Arbitrary tokens cannot grant workspace
coverage. CUDA combines caller and kernel resources once and validates all their
workspace contexts before beginning capture. One active resource registry retains
the same real resource Arcs as the graph lifecycle. Providers that do not retain
caller resources explicitly refuse the capture rather than dropping pins.

Raw workspace has no transferable binding ownership and is refused at this
capture boundary. A child borrowing its parent's lane cannot start independent
capture, even though its scope temporarily holds the actual owner. Capture is
driven by the enclosing executor; all enclosing graph slots constrain growth.
The loan adds no allocator, pool, quota ledger or warm issuer callback.
GQA below now consumes this ownership bridge for its complete borrowed composite.

### CUDA standard Attention temporary storage

Default-domain Attention now requires one caller-owned SessionPersistent composite
for scores, device length, per-batch external-cache controls, optional aliased KV
staging, hidden present K/V and selected split-KV partials. A single checked
`WorkspaceLayout` defines all nine regions. No private workspace slots, raw
allocation/free fallback or separate per-region grant remains. Retaining the
lane peak also avoids repeated admission on deferred device-binding calls.

Canonical output metadata preserves positional holes, dtype and known physical
capacity. Unresolved present outputs conservatively fund possible dense aliasing;
a mask matching the past extent cannot prove a future output is frozen. When
one present capacity is known, it bounds the unresolved peer. The current device
kernel has one KV sequence stride, so incompatible known capacities fail clearly.

Without `nonpad_kv_seqlen`, both attention kernels receive the uniform offset as
a signed scalar argument and use padding limit -1. Device-derived length takes
precedence. This removes host control vectors and uploads on these routes, adds
no initialization launch, and prevents replay from relying on warmup bytes that
another node sharing the lane may overwrite. External per-batch lengths retain
their existing validation/upload path and are refused during capture.

Capture requires the complete used span to be covered by a registered real
caller-owner pin. Warm signatures include borrowed base, used size, selected
split and control geometry; a changed signature requires eager warmup. Readiness
is invalidated before any validation or submission and republished only after
success. The kernel retains no scratch owner; graph retirement, growth refusal,
provider deferred settlement and quarantine remain the ownership authority.

Host contracts cover bounds, output facts, signature changes and overflow. The
GPU regression shares one provider-backed workspace between two Attention nodes,
checks missing-pin refusal and overwrites all warmup contents before replay.
Compilation of that regression does not establish CUDA numerical, NVRTC, replay,
asynchronous-release or throughput correctness; these still require a device.

### CUDA MHA and shared cuBLASLt/softmax temporary storage

MultiHeadAttention borrows one SessionPersistent composite for query/output BNSH
staging, temporary hidden K/V, additive mask, padding upload, and cuBLASLt/softmax
scores/BLAS. Regions are offsets in one allocation. Declared optional output
positions and supplied output metadata must agree before present K/V replace
temporary buffers; known output shapes/dtypes are validated identically during
planning and execution. Unresolved output shape does not change the bound, which
comes from input geometry and compiled output presence.

Retention keeps the same funded peak available for fitting device-binding runs,
including when the existing synchronization policy defers completion. The policy
is not a completion receipt. Provider fences and settlement still govern growth
and release; uncertain backing remains charged. Capture stays unsupported, and
the host padding mask remains an owned Vec outside device workspace accounting.

All three shared cuBLASLt/softmax callers now pass checked, borrowed scratch. The engine
validates score capacity against actual invocation geometry before its first
launch; no raw allocation/free fallback or runtime-private shared BLAS allocation
remains. A failed synchronous legacy upload latches an additional legacy-stream
release fence; normal releases retain their existing compute/copy pair. Host
contracts and Rust GPU-target compilation do not establish CUDA numerical parity,
actual asynchronous failure behavior or performance.

### CUDA GQA temporary storage

GQA uses one prepared composite for packed staging, Q/output transposes,
reference/general-half attention scratch, and omitted KV destinations. These
large temporary regions have no private raw-allocation fallback. Hidden K/V
share the physical capacity of any visible sibling; if neither is visible,
the input-derived length bound funds both. Every region is checked against the
complete admitted backing before metadata preparation starts. This introduces
no additional authority, pool, or issuer callback in dispatch.

The three sequence metadata arrays occupy the composite's final checked group:
`align256(previous_regions) + max(3 * batch * sizeof(i32), 1)` bytes in total.
There is no GQA private allocation or graph-resource factory. The kernel retains
only capture-signature facts. Capture requires one registered actual owner span
to cover the entire used invocation view, rather than just the metadata start
or the unused larger lane capacity. Empty windows retain their funded backing.
Readback tests borrow the caller's owner and exact invocation requirement; no
raw workspace pointer is cached in the kernel.

Capacity remains SessionPersistent while deferred device-binding requests can
return Pending. Switching to per-step retirement there could force allocation
and admission on each token even when the shape fits. Scratch contents are
call-local, but retaining physical capacity is a separate policy. This migration
does not add per-token synchronization, issuer calls, or a new pool. CUDA capture,
allocation and throughput validation still require a device runner.

Dedicated split-K f32/f16/bf16 partial states now occupy a route-selected region
of this same composite, with the shared checked bound
`min(batch * heads * query_seq, row_cap) * max_splits * (head_dim + 2) * 4` bytes.
The old fixed module-global declarations are removed. Row-cap fallback remains
per-row: early rows use partials and later rows write direct output. The budget
therefore does not become zero merely because total rows exceed the cap. It
reserves all split columns, including a one-split invocation when direct output
is disabled. Host and NVRTC limits are emitted from one definition, and the
partial/merge arguments share the same borrowed backing. No extra pool, quota
transaction, or per-launch allocation is introduced.

### CUDA packing and grouped-projection validation status

Pack, Unpack, native GroupedMatMul, affine-quantized grouped projection and packed
GGUF grouped projection borrow their four-byte validation result from the shared
SessionPersistent lane. Serial nodes reuse the same physical owner; the flag is
an internal region, not a separately funded allocation. Their registry entries
now declare metadata workspace planning. Missing, short, misaligned or invalid
backing is rejected before upload or launch, and no private allocation fallback
remains. Each invocation resets the borrowed flag before use, so it does not
rely on contents retained from warmup or another node.

The same empty-demand predicates drive planning and execution. Empty Pack and
zero-route projections need no flag, except that an affine projection must still
validate a nonempty scale bank. Unpack must still validate its device count for an
empty output, and nonempty routes must still be checked when output width is
zero. Existing four-byte H2D/D2H validation and synchronization remain; capture
is still unsupported. This migration removes allocation/free from these kernels,
not their validation transfers. Completion, failure retirement and actual quota
return stay with the original caller/provider owner.

Host tests check the borrowed region, invalid backing and empty-demand rules.
A device regression shares one governed flag across all five operator spellings,
refuses a missing workspace, dirties the flag before each reuse, checks outputs,
recovers after a real validation error and verifies runtime allocation/free
counts do not change during execution.
Compiling that regression does not establish CUDA numerical or performance
correctness; a device is still required to run it.

### Separate backing preparation from input payload binding

Native setup first calls `prepare_run_storage`: it excludes external values and
reuses/sizes the existing per-value backing allocations. This phase takes only
resolved shapes, external bindings and the existing Stage2 exclusion set; it
uploads no input payload, reads no activation values and executes no kernel.
External inputs have no shadow allocation. Producer-less output seeding retains
its existing resident source backing. This is a reusable backing-preparation
boundary, not yet a complete proof of final origins after views and in-place
alias decisions.

`bind_run_inputs` then completes every fallible upload or string clone before
installing any read-only input loan. Borrow candidates are local references into
the caller's tensors; the inline list holds eight candidates and may spill for
larger arities. Upload error or unwinding cannot leave an earlier caller alias
installed in the executor. Successful execution uses the existing parked owners
and cleanup; Stage2 retains its original fixed-pointer copy policy. Upload errors
identify the input name, type, shape, byte count and provider device.

No quota protocol, pool or persistent cache is introduced. Host regressions
reproduce the original partial-binding error and verify failure/panic behavior,
recovery, storage-only preparation, stable fitting backings and external-input
exclusion. Exact dispatch refinement still follows the real view/in-place
and materialization decisions. Allocating a value buffer alone does not prove
that execution will use it as the final tensor origin.

### Output storage ownership during workspace planning

Native dispatch keeps internal output allocation owners in the executor's buffer
map while constructing non-owning mutable tensor views. External output owners
remain with their caller. Bounds are validated against the original backing;
output views preserve the actual origin and strides. SSA and the existing
in-place eligibility checks establish the input/output aliasing contract.

Partial output binding, execution-time workspace planning, admission, kernel
errors and unwinding cannot orphan these owners. There is no output-buffer
remove/reinsert transaction to complete on success. This preserves real storage
for later preparation and leaves pending work, validation, retirement and teardown
with their original authorities. It does not roll back partially written tensor
contents. No quota operation, device synchronization or success-path heap
allocation is added by keeping the owners resident.

Host regressions reproduce the original planner-failure loss, preserve both
output origins through planning/admission/execution failures and unwinding,
verify error recovery and final allocator balance, and check partial binding and
external offset/stride behavior. These ownership results do not establish CUDA
execution or asynchronous failure behavior on a device.

### Scatter mean shares the caller lane

CUDA ScatterElements/ScatterND mean accumulators borrow the session-persistent
caller lane instead of retaining one allocation/Mutex per kernel. The metadata
hook reports a checked shape-only bound: 16 bytes per floating output element,
24 for Int64's exact sum limbs/count, aligned for u64/double. Non-mean reductions,
empty updates and empty data have zero demand. Zero demand does not skip index
validation or original-data copying. In particular ND index depth zero can have
empty indices storage and nonempty updates, so indices.numel is not a zero-demand
predicate.

Execution binds the exact used span, verifies its real caller owner during
capture, and preserves stream-ordered memset/scatter/finish without new
synchronization. Every invocation initializes disposable state before use.
Only successful execution republishes the warm signature; missing/short backing,
unregistered capture spans, invalid indices and launch/metadata failures revoke
it. Persistent metadata owners and graph resources remain independently retained;
only the mean scratch owner/resource is removed. Both op registrations advertise
metadata workspace planning; no new allocator, quota or per-region protocol is
required of the EP.

Host tests cover dtype layouts, empty/depth-zero demands, checked overflow and
invalid backing. GPU fixtures exercise missing/short workspace, missing caller
pin, dirty-scratch replay, empty-update bit preservation and invalid empty-slice
indices. They are compile-checked here; CUDA numerics, NVRTC, replay and throughput
have not been executed on this host.

### CUDA dense MatMul cached-plan preparation boundary

F32 single-row decode and the other single-matrix cuBLASLt paths cache pure host
plans. The F32 decode slot and bounded dense MRU retain their independent policies;
no cache entry owns device scratch. Dense metadata demand is Deferred (the hand
FP16 GEMV is genuinely zero). Execution refinement selects a plan from real A/B/C
origins using ActualAddress alignment, reports its exact bytes to the caller lane,
and fixes that same plan for launch. No TypedMinimum substitute or fixed 32-MiB
reservation stands in for that demand. Batched/broadcast routes keep their existing
metadata-bound planner and remain non-capturable.

A cold candidate enters the host cache only after successful execution. Warm hits
reuse the plan without a heuristic query or a second capture-state query in the
refiner. The exclusive refine/admit/launch boundary carries the selected plan and
the prior successful signature; failed refinement, admission or launch cannot
publish capture readiness. Execute checks geometry/alignment and the precise
borrowed span, and capture requires a real caller owner covering that span.
The kernel publishes no private workspace graph resources. Existing conservative
cache-eviction drains remain; this change makes no unsupported cuBLAS descriptor
retirement assumption.

FP16 single-row planning can select the hand GEMV when cuBLASLt planning fails.
That zero-scratch route is fixed before admission and cached after success.
Workspace refusal and cuBLAS launch errors propagate; they no longer trigger an
implicit hand-kernel retry. Direct dense-kernel users must call execution-time
refinement before launch, as native/eager/ORT already do.

Metadata preparation now returns `WorkspacePreparation::Ready(requirement)` or
`Deferred`. `Ready(NONE)` means an actual zero demand; `Deferred` requires live
storage or runtime values and never grants zero-capacity admission. Strict
metadata-only callers can explicitly require a complete report and receive an
actionable error with pending-node context. Only complete preparation publishes
the reusable metadata memo; deferred preparation reserves known demand without
turning unknown demand into zero capacity.

Native, eager and ORT execution pass real input and output views to the execution
refiner before admission. Output storage is uninitialized: only layout and
pointer origins may be inspected. Kernel-sized output paths explicitly have no
final output storage yet. The caller retains exclusive execution ownership from
refinement through admission and launch. Most kernels implement only the metadata
hook; only address/value/context-dependent kernels need an execution refiner.
ORT caches metadata preparations, including `Deferred`, and refines on each Compute; exact
address/value-dependent bytes never enter that geometry cache. Cached ready
preparations avoid repeating the metadata query.

Metadata workspace caches also include a provider-scoped execution-context key.
The key describes ambient facts that can change a fixed kernel's bound; it is
neither a memory owner nor an admission token. Providers with context-independent
bounds use the default stable reader. CPU uses the selected Rayon width inside
workers and a separate stable class for external callers of the immutable global
pool. Reading the key does not initialize that pool. Same-width pools are
capacity-equivalent; switching between an external caller and a global worker
may conservatively miss. Native complete-preparation memos and both ORT hot and
bounded metadata caches compare this key before serving a bound. Delegators
forward the originating provider's reader. ORT captures it once while retaining
the origin, so warm Compute adds no Shared-provider lock, allocation or quota
operation. The Copy callback reader itself does not keep its module alive.

Integer QMoE's execution refiner selects the actual decode plan before admission,
clears any previous plan on failure and publishes only a successful selection.
Launch consumes that exact plan under the existing exclusive kernel boundary;
it never recomputes a different shard count from the thread pool. Cached metadata
does not skip this selection. A Ready bound from the same kernel, tensor metadata
and provider context is reused without repeating metadata planning; None/Deferred
still run the checked planner. This preserves the default refiner's warm-cache
contract while fixing the dispatch plan. Actual-view/layout validation remains
in execution, and failed uncached preparation clears any earlier selection.
Shape preparation can remain complete while a changed execution context takes
the normal cold reprepare/growth path; existing
capture guards still reject replacing pinned backing.

ActualAddress workspace sizes across alignment classes need not be monotonic.
The selected host plan, rather than a second heuristic query, is the authority
for both exact admission and borrowed-workspace execution. Exhaustively querying
all pointer-alignment classes is unnecessary.

Native eager dispatch already supports cold growth of its governed lane. A full
static storage/alias epoch is therefore not a prerequisite for precise admission.
The public preparation report is `Complete(WorkspaceBounds)` or
`Deferred { known, pending }`. Both lifetime peaks remain inspectable, and known
peaks are reserved before returning. Unresolved shapes, including unknown rank,
and address/value-dependent kernels remain deferred. Genuine scalar shapes are
kept distinct from unknown-rank placeholders. Deferred reports do not publish a
complete memo or reset installed capture state. Prefill/decode preparation merges
both lifetime bounds and preserves either pass's deferral.

The engine explicitly accepts deferred eager admission under its existing
scheduler contract. Its admission callback reports scheduler acceptance, not
completion of every possible workspace demand. CPU paths that skip metadata
preparation report pending workspace nodes unless capability metadata proves
there are none. Actual dispatch resolves remaining demand after view/in-place
decisions. Recording a device graph cannot grow workspace even without a prior
metadata preparation; eager warmup must establish fitting backing first. There
is no duplicate preparation-required or eager-growth permission flag.
ActualAddress workspace sizes across shapes need not be monotonic, and neither
physical-capacity symbols nor the observational activation plan establish a bound
for all selected algorithms. Capture still requires a successful warm route and
stable, pinned backing. No independent child budget may stand in for deferred
parent demand.

Resource accounting stays coarse: each concurrent workspace lane owns its
physical peak, serial kernels share the maximum, and simultaneously live regions
are laid out within that owner. Regions carry no individual quota tickets.
EPs declare workspace capability, report metadata demand (or Deferred), and
refine only address/value-dependent plans at execution. Execute reuses the same
plan with borrowed workspace; EPs do not implement pools, quota callbacks or
per-region tickets. Weight artifacts and KV physical blocks retain their own
independently reclaimable ownership granularity. Idle pressure recovery belongs
at safe completion boundaries, not in per-token quota return/reclaim cycles.
Zero demand and warm fitting capacity bypass allocation/quota callbacks; retained
physical capacity remains charged until actual release. Pending work, capture
pins and quarantine still govern retirement. Host and ORT regressions verify
these callback properties; CUDA Pending StepScoped retirement does not yet
provide a universal warm-zero-callback guarantee. MatMul borrowed-scratch GPU
regressions are compiled on this host, not executed. No CUDA
numerical or performance claim follows from this API change.

### CUDA quantized MatMul prefill temporary storage

The portable FP16 RMSNorm, gate/up, and combined prefill paths borrow three
checked regions from the existing prepared workspace: normalized activation,
gate output, and the maximum reachable BLAS plan. Normalization uses `M*K*2`
bytes when its fallback is reachable; gate output uses `M*N*2`. All region starts
use the existing BLAS alignment. Combined RMSNorm/gate-up lifetimes overlap, so
these sizes add rather than replace one another. Serial projections share only
the BLAS region. BF16 staging enters the same half dispatch and uses this layout.

Planning funds the portable fallback even when a Marlin/dequant fast path may
succeed. The row-loop classifier is shared with execution; single-token, empty,
and guaranteed looped decode do not gain prefill scratch or runtime BLAS-plan
queries. No private allocation/free fallback remains in the three portable
prefill helpers. A full composite borrow is validated before submitted work, and
BLAS receives only its region. Launch-error retirement belongs to the original
caller owner, including pending work and capture pins. Existing SessionPersistent
capacity policy remains, with no new pool, quota interface or per-step issuer call.
Ordinary empty half outputs now return before the single-row decode launch.

The separate immutable BF16 conversion backing and Marlin caches remain distinct
ownership domains. Generic f32 dequantized weights now borrow caller workspace
as described below. Dynamic BF16 staging
now joins this same composite as described below. Portable prefill capture
eligibility remains conservative. Host layout checks and GPU-target compilation
do not validate device arithmetic, asynchronous failure ordering or throughput.

### BF16 converted constants are immutable per signature

MatMulNBits keeps one prepared record containing the source signature, checked
composite layout and actual optional `NativeDeviceAllocation` owner. Capacity is
derived from that owner. Warm BF16 hits borrow an ArcSwap guard and bind the
existing immutable composite, without a signature Vec, owner clone, cache mutex,
conversion, allocation or quota request/return. Zero-element constants require
no device backing. Non-BF16 execution does not touch this cache: no per-call
`used` flag or `begin_call` initialization is needed. Resource collection may
conservatively pin the one retained record even if the most recent route did
not consume it, rather than maintaining a second last-call ownership state.

A changed signature validates every source extent and cast limit, refuses real
stream capture, and prepares a new complete composite. It never overwrites the
previous allocation merely because its capacity fits. Successful conversion
submissions and the preparation checkpoint publish the replacement; errors leave
the previous record intact and outer execution clears capture readiness. The
caller keeps its exact borrowed record through every GEMV/GEMM and output cast,
including partial submission failure. Cold publication returns the candidate
it prepared rather than reloading a potentially different signature.

Old readers and captured graphs keep their independent native owners. Final
retirement uses the existing stream-ordered queue instead of globally draining
compute/copy before replacing immutable data. This removes an explicit cold
synchronization, without adding a pool, ledger or per-operand ticket. Kernel
execution, resource enumeration and capture retain their existing exclusive
execution contract; guard lifetime alone does not authorize concurrent capture.

BF16 staging shares one actual stream-capture observation between workspace
and constant ownership validation. Registered capture hits must pin the real
artifact owner; raw/unregistered capture cannot embed a warm private pointer.
A capture miss rejects before allocation or conversion. Native owner identity
is derived directly without temporarily constructing another resource pin.

Host tests exercise empty-layout real publication/read guards, warm preparation
counts, cache replacement/destruction with outstanding reads, failed candidate
preservation and capture refusal/validation ordering, alongside existing operand
and layout checks. The GPU fixture additionally covers no-drain replacement,
submitted failure, old graph replay, missing pins and a borrowed nonempty record
surviving cache replacement and destruction. It is compiled/listed on this host,
not executed. Device arithmetic, asynchronous lifetime and throughput remain
unmeasured; fewer locks and explicit drains do not establish a speedup.

### Immutable int4 interleave ownership

Interleave conversion requires explicit constant-input metadata for packed B.
Dynamic packed weights use the ordinary GEMV, including in-place updates at an
address already present in the conversion cache. Paged weights also bypass the
optimization because their source retirement does not invalidate this cache.

Each runtime cache entry owns a native allocation with role Weights, admitted
through the provider's selected domain. Removing a source key marks its entry
invalid before unlocking, then drops the cache's owner outside the lock. This
also handles offset views and multiple lengths of one source allocation.
Last-owner retirement uses the existing compute/copy completion queue; there
is no cache-specific raw free, global drain, or retired-pointer collection.
Failed conversions and racing duplicate conversions follow that same path.

A kernel retains one prepared entry. Warm execution borrows its ArcSwap guard
and checks source signature, runtime identity and validity, without a shared
cache lookup or quota request/return. A changed entry publishes only after
successful GEMV submission. Graph resources pin the owning entry, so source
invalidation and a later kernel binding cannot overwrite an old graph's bytes.
A kernel can retain an invalid entry until rebinding or destruction; graphs can
retain it until retirement. Source invalidation therefore revokes cache reuse,
not necessarily physical residency immediately. No cross-kernel invalidation
registry or second accounting ledger is introduced.

Actual stream-capture observation requires the precise registered entry owner;
a missing pin, capture-time preparation or failed submission propagates an
error and clears capture readiness. The new capture-status query and ArcSwap
read cost have not been measured. Deterministic Host tests cover recycled
addresses, old graph pins, recursive retirement outside cache locks and failed
submitted conversion. The GPU fixture covers native wiring, dynamic in-place
updates, warm allocation counters, missing pins and independent graph replay;
it is compiled/listed here, not executed on this CPU-only host. CUDA arithmetic,
asynchronous execution and throughput still require a device runner.

### CUDA quantized MatMul accuracy-4 decode activation scratch

The F32 single-row int4 accuracy-4 block-32 route borrows padded int8 activation
and per-block F32 scales from the existing caller composite. These values are
rewritten by the quantizer every call, so they are scratch rather than immutable
weight artifacts. A shared route classifier selects this prefix only without
group indices and without affine-weight rounding. Ordinary F32 GEMV, half/BF16,
int8 weights, other block widths, empty input and multi-row tiled accuracy-4 do
not gain this requirement. Symmetric and asymmetric GEMV share the same layout.

Accuracy-4 and full-weight dequantization are mutually exclusive and reuse the
existing first F32 region; no composite slot or quota protocol is added. Checked
padding, byte counts and addressable layout replace factory-time device
allocation, the private mutex and the kernel-owned capture resource. Quantization
and GEMV consume a typed borrowed binding on the original ordered stream. Fitting
native/ORT lanes retain their existing SessionPersistent owner and issuer-free
reuse path. Device errors settle through that owner, never a launch-local free.

Before the first quantization launch, capture verifies the actual used span
against a real registered caller pin. Failed binding, missing pin and launch
errors do not publish capture readiness. This introduces a capture-status query
on the quantized decode route; its cost is unmeasured, and no throughput claim is
made. No new synchronization or device launch is added, and embedded CUDA source
is unchanged.

Host tests cover exact route selection, ragged padding, nonoverlap, missing or
invalid backing, overflow and persistent role. The device regression covers both
zero-point modes with ragged K, allocation-free factory creation, missing
workspace/pin refusal and a full workspace overwrite before each replay. Rust
target compilation does not validate those CUDA numerical, replay or performance
outcomes; a device runner is still required.

### CUDA quantized MatMul f32 dequantization

The generic f32 route borrows one SessionPersistent composite containing the
checked `K*N*4` dequantized weight prefix and an aligned, disjoint BLAS suffix.
Even a zero-byte BLAS plan needs the weight prefix. A single route classifier
is shared by planning and execution: empty rows need no backing; single-row
GEMV without group indices and the direct accuracy-4 tiled route keep their
existing behavior; grouped single-row input still takes dequantization.

The weight, activation and output matrix spans are checked before the first
launch. Execution binds the prefix once and offers the remaining capacity to
the existing governed BLAS launch, without another planner query or a private
allocation/free fallback. Caller/provider ownership covers partial submission
errors and deferred completion; successful launches preserve the existing
synchronization policy. Capture support is unchanged. Half and BF16 routes
use an empty, alignment-one weight prefix, preserving their existing offsets.
Host layout tests and GPU-target compilation do not establish CUDA numerical,
asynchronous-lifetime, capture or throughput correctness.

### CUDA quantized MatMul BF16 staging

Dynamic BF16-to-FP16 inputs and the intermediate FP16 result now use the same
prepared workspace as normalization, gate output and BLAS. The fixed composite
keeps each present dynamic input in a disjoint aligned region, with one result
region; all may coexist with the prefill regions. Checked element counts and
layouts replace the private per-kernel arena, capacity counter, mutex and used
flag. Runtime metadata, converted-input views and scale-cache lookup results use
fixed arrays rather than per-call heap vectors. Capacity retains the existing
SessionPersistent policy, so fitting warm calls do not negotiate another grant.

Presence precedes dtype and shape: an absent BF16 optional keeps its null slot
and never becomes a conversion target, while a present scalar still has one
element. Persistent scale conversions require the existing per-input constant
proof. Ordinary input 2 and fused gate/up inputs 2/4 are checked independently;
unproven scales are converted each invocation. Immutable scale backing remains
a separate cache owner, and its existing layout now uses checked aligned bounds.

Staged execution enters the shared FP16 dispatcher with the already-bound
prefill parts, without restarting call initialization or reinterpreting the whole
workspace. The kernel retains no dynamic staging owner or pointer. Capture
requires an actual registered caller-owner span covering the entire used
composite before the first cache fill or cast; immutable-cache pins cannot
substitute for dynamic staging coverage. Graph retirement precedes caller
workspace retirement, and partial submission errors retain the original
provider's deferred-release/settlement contract. BF16_DIRECT_OUT restoration
remains before error propagation.

Immutable conversion and Marlin artifacts use the native allocation domain;
interleave ownership is described above. Workspace migration adds no pool,
quota protocol or public EP trait hook. The generic ORT adapter now serves
nonzero SessionPersistent requests through its registered state-owned lane;
see the [adapter contract](#ort-persistent-workspace-adapter). Native sessions
and explicit workspace callers retain their existing ownership paths. Device numerical, capture and
throughput validation remain pending; Host contracts and target compilation
cannot prove them.

### CUDA variadic Sum/Mean temporary storage

Sum/Mean use one prepared workspace with two checked regions: an f32 accumulator
for the broadcast output and all inputs' shape/stride metadata. Metadata slices
are offsets into that owner, not separately admitted allocations. The bound is
`output_numel * sizeof(f32)`, aligned for the following
`inputs * output_rank * 2 * sizeof(u64)` bytes. Empty outputs need no workspace;
scalar metadata has zero words. Layout overflow and incomplete backing fail before
upload or launch.

A single host pack/upload precedes every accumulation launch. This preserves
input summation order and f32 accumulation for half inputs while removing the
per-input allocation/upload loop. The kernel no longer synchronizes merely to
free temporary buffers; normal executor ownership and deferred retirement cover
successful and failed launches. Capacity is SessionPersistent to avoid admission
churn on deferred device-binding requests. Contents remain invocation-local.
Synchronous metadata upload still drains prior compute once, and capture remains
explicitly unsupported until metadata preparation has a capture-safe contract.
No new pool, quota interface or issuer callback is introduced in execution.
CUDA numerical, asynchronous-failure and throughput validation require a device.

### CPU expert routing metadata

CPU MoE, QMoE and BlockQuantizedMoE share one dispatch-local routing scratch.
The index, exponential and selected-pair vectors retain capacity across rows;
borrowed selections are consumed before the next row, and the scratch retires
before expert weight admission, computation or prefetch. QMoE consumes its final
contribution slots using the already validated row/k geometry instead of keeping
a second copy of every selected route just to recover each row's count. Sorting,
normalization and contribution addition order are preserved. This metadata is
still outside the governed projection lane; cold setup, growth and grouping
allocations remain. See the [routing evidence and limits](../benchmarks/cpu-routing-scratch/README.md).

QMoE route-first statistics also borrow their per-expert counts directly from
the existing task-group lengths. They do not maintain another per-dispatch
count map, including when offload is disabled. Process/per-layer accumulated
statistics and their lock order remain unchanged. The [route-count evidence](../benchmarks/qmoe-route-counts/README.md)
separates this removed diagnostic index from persistent metrics and governed
payloads.

### CPU compressed-projection scratch

CPU `BlockQuantizedMatMul` and `BlockQuantizedMoE` declare metadata-planned,
step-scoped Host scratch through the existing kernel workspace contract. The
executor admits and retains the physical backing; kernels bind local regions
without requesting or refunding quota per decoded row, tile, or expert. A warm
pool checkout/return stays within the admitted grant. Physical growth and trim
remain accounting events.

For a streamed MoE node, experts execute serially and each row selects distinct
expert IDs. Each expert therefore receives at most the total input row count.
The node declares the maximum **complete** projection layout across FC1, FC2,
and optional FC3 at that row count, rather than their sum or a multiple of
expert count/top-k. Each projection layout includes column staging plus decoded
tiles. Metadata planning follows the selected execution context. Before admission,
the execution refiner selects a logical shard plan from that actual Rayon pool;
launch consumes the same plan once for both layout binding and compute. Kernel
construction no longer fixes the pool width or initializes Rayon. A failed
refinement clears any earlier selection; a nonempty launch without a selected
plan fails before weight admission. Existing validated-empty MoE execution still
clears old state and returns only after its original shape validation. Dense-cache
admission may decline, so the bound always covers streamed fallback. The same
provider context key used by integer QMoE guards native/ORT preparation caches;
no new public API, allocator, per-shard quota or provider lock is introduced.
The existing architecture-dependent tile and serial arithmetic are unchanged.
BlockQuantizedMoE borrows aligned contiguous F32 activations, router logits,
optional router weights and FC biases instead of copying their complete payloads
on each launch. Its runtime F32 dtype restriction and final-output publication
remain unchanged; strided/unaligned payloads still materialize through the
existing conversion helper. These are caller-input borrows, not new governed
storage or persistent cached views.
The [adoption record and matched-owner diagnostic](../benchmarks/block-projection-paired-owner/README.md)
retain the earlier noisy results and distinguish measured warm wall time from
unresolved per-arm CPU cost.

The decode region is borrowed by sequential projection calls. A private
dispatch-local owner lazily initializes its required f32 span at the first
streamed apply; later applies reuse initialized prefixes. Dense resident hits
leave it untouched, and a larger pool slot's unused capacity is not initialized.
The proof ends with the dispatch, never surviving across pool borrowers.

BlockQuantizedMoE now composes four regions in that one admission: maximum
decode scratch, two FC banks, and an input-sized accumulator. The FC banks share
the float MoE's private expert driver and checked width rules. For rows R,
hidden H and intermediate I, nongated banks are R*H and R*I f32 values; gated
banks are R*max(H,I) and R*max(FC1+separate_FC3,H). Experts remain serial, so
these banks have no expert-count or top-k multiplier. Singleton groups borrow
the original input row; other groups gather into bank A. All FC1/optional FC3
reads finish before A becomes activation storage; gated FC2 then overwrites B.
Nongated FC1 activates in B before FC2 overwrites A. The accumulator remains
disjoint across all experts. Destination prefixes are initialized before each
projection, including zero-K bias results, and final tensor publication still
occurs only after every expert succeeds.

This deliberately charges retained FC capacity that the former owned Vec path
allocated outside the lane. The conservative physical bound can be larger than
the previous declared workspace; it is not an RSS-saving claim. Admission may
refuse a cap that previously omitted those intermediates. Routing, tensor
widening, strided compressed copies, final tensor storage and GEMM internals
remain separate; this is not a process-memory cap. Dense weight residency keeps
its existing weight-cache authority. No allocator, pool or public EP API is added.

Standalone `BlockQuantizedMatMul` composes two simultaneously live regions in
the same admission: the complete projection layout plus R*N f32 output values.
Both dense and streamed routes validate this whole backing before materializing
activation, bias or packed payloads. Dense hits initialize only the output region;
the projection region remains available for streamed fallback. Arithmetic errors
leave Y unchanged because publication follows the complete projection and bias
epilogue. Contiguous F32 bias is borrowed through that epilogue; half or strided
bias still requires widening/materialization. This moves the former final-output
Vec into retained, charged workspace and removes its per-dispatch allocation. It
increases the declared workspace bound; it does not establish an RSS reduction
or an inference latency improvement. The allocator regression test observes the
removed payload sizes at the real CPU kernel seam, with positive controls; it
does not claim the entire launch is allocation-free.

[Public-session evidence](../benchmarks/block-moe-projection-banks/README.md)
retains the initial measured gated regression and the inline-hint refinement,
with complete output identity, actual funding, setup/doubled-work and A/A
controls. Host resource tests count zero warm issuer requests/returns, including
zero-byte calls; physical backing remains charged through idle retention and
returns to zero only after trim. CPU fixture results do not establish model
throughput, CUDA correctness or universal zero overhead.


### Caller-owned row-decoded destinations

The shared dynamic row-decoded projection core writes an initialized caller
destination instead of returning an owned Vec. Complete input/bias/output
geometry is checked before any dispatch or write. Unit axes let the column
producer write that destination directly; multirow/multicolumn execution keeps
its temporary column-major buffer and transposes only after successful work.
Later decoder/dispatch errors may modify staging, so staging is not permission
to publish a partial tensor.

QMoE streams projections directly into its expert banks; the block-format
owned test oracle allocates its reference staging at the ownership edge.
MatMulNBits deliberately retains independent staging and copies into its
possibly direct Float32 tensor output only after success. Decoder state,
bounded tile allocation, scheduling, K reduction and bias order remain.
No old returned-Vec alias or public EP interface is retained/added.

### CPU integer QMoE projection banks

Integer QMoE reuses the same private two-bank driver as float MoE and
BlockQuantizedMoE. One StepScoped composite covers grouped input, FC1/optional FC3,
activation, expert output, route-ordered contributions and one serial decode
lane. FC banks are reused
serially across expert groups. Nongated banks are R*H and R*I f32 values; gated banks are R*max(H,I) and
R*max(FC1+separate_FC3,H), for total input rows R. There is no expert-count or
top-k multiplier for the FC banks. Contributions additionally retain R*k*H
f32 values in their original route slots. Once all experts and the prefetch
scope finish, bank A is dead; its R*H prefix is zeroed to +0 and reused for the
final accumulator, preserving row/route-slot += order before publication. No
separate accumulator region is added. A singleton still borrows its contiguous
original input row and declares FC and contribution capacity.

Preparation and execution share checked geometry: inter is FC2's packed input
axis times 8/bits, never inferred backward from FC1. FC2 metadata is therefore
required during preparation. Zero rows have zero banks; zero hidden retains
input/weight/routing validation and can still need nonempty FC1 storage.
QMoE's prefetch-scope preparation owns the shared-bank eligibility check as
well as funding. It refuses ineligible operations before inspecting selected
experts, locking payloads, pinning readers or requesting capacity, including
for local/ungoverned sources. Callers retain only enabled/group-count scheduling
checks; a scope carries the existing capacity proof and mode-specific funding
contract (local sources remain on demand). Its borrow keeps the operation and
registry proof alive.
Streaming still avoids registry locking; governed streaming uses one two-slot
window, while local streaming remains on demand. Warm retained hits pin existing
owners without new issuer callbacks. See the
[prefetch-entry resource tests and negative control](../benchmarks/qmoe-prefetch-entry/README.md).

The prefetch worker owns weights independently. The main compute dispatch owns
the lane; joined projection tasks borrow disjoint decode slices. Weight
request/read/join order and final contribution
accumulation/publication order remain unchanged.

This accounts retained FC and contribution capacity previously allocated as
per-expert or per-dispatch Vecs;
it does not establish RSS savings or a process-memory cap. Tensor widening,
and routing remain outside this lane. Decoded rows and column-major staging now
share a fourth region in the same composite. Its capacity is the maximum complete
FC1/FC2/effective separate-FC3 projection layout, because these phases execute
serially, rather than the sum of independently maximal row and column parts.
The execution-selected plan retains tile1 and the original serial GEMM arithmetic;
shards receive disjoint row scratch. Dense expert paths never initialize the
decode region; the first streamed projection initializes it once per dispatch.
No per-row, per-tile or per-expert workspace admission is introduced.
Transient/retained weight grants retain their existing authority. Warm workspace checkout/return does not call its
issuer; this is distinct from unchanged positive transient weight admissions.

The [decode-workspace study](../benchmarks/qmoe-decoder-workspace/README.md)
retains192 complete terminal-process CPU/wall receipts, including both cross-pool
directions. CPU qualification passes7/8 cells and wall8/8; dense4-thread CPU
A/A noise remains explicitly inconclusive. No speedup or universal zero-overhead
claim is made.

The earlier [FC-bank public-session study](../benchmarks/qmoe-fc-projection-banks/README.md)
retains144 terminal-process CPU receipts, complete outputs and actual path
traces, plus setup/doubled-work/A/A controls. All six aggregate cells qualify;
small single-row CPU costs are not excluded. This is not CUDA, mmap-prefetch
performance or full-model throughput evidence. The subsequent
[contribution/bank-A reuse study](../benchmarks/qmoe-routed-bank-reuse/README.md)
compares the full three-region composite against that merged FC-bank baseline.

### CPU float MoE projection banks

Float MoE uses the same declared-workspace seam for gather, FC1/optional FC3,
activation and expert output. One admitted lane contains two disjoint projection f32
banks and an output accumulator. Non-gated execution reuses A for gather/output and B for FC1/activation.
Gated execution reuses A for gather/activation and B for FC1+FC3/output. The
last read of each phase precedes overwriting its bank; short borrows enforce
that order. Only actual destination prefixes are initialized for each GEMM.

Metadata uses the kernel's fixed grouped-work threshold to exclude unreachable
grouped execution, otherwise covers rows*top_k; preparation never relies on its
current thread-pool width. Bank widths follow the simultaneously live operands,
with checked arithmetic and no expert-count multiplier. Fixed banks remain a
conservative bound, especially when gated hidden width dominates intermediate
width. A reused larger physical lane remains charged at its actual capacity.

The common layer owns admission, pooling and release. There are no per-expert
quota callbacks. A third disjoint region holds exactly rows*hidden f32
accumulator elements across all expert groups, without a top-k or expert-count
multiplier. It is cleared once per dispatch and borrowed until the final dtype
and strided-output write, preserving late-write behavior when input and output
storage alias. Routing, dtype widening and GEMM implementation scratch remain
separate; other MoE representations retain their
existing owned-result seam. See the [projection-bank evidence](../benchmarks/float-moe-fc-workspace/README.md)
and [accumulator evidence](../benchmarks/float-moe-accumulator-workspace/README.md)
for zero warm workspace issuer callbacks, tests, memory bounds and qualified
session timing. Zero callbacks do not imply zero total inference overhead.

## Implementation status

This document describes the target architecture. Most of it is not built yet,
and the parts that are built are mostly not connected to anything. The table
below is what a reader would otherwise have to reconstruct by searching, and it
is easy to get wrong: a first pass at this used a glob that skipped every
top-level `src/*.rs` file and concluded the pressure protocol did not exist,
when in fact it is 1955 lines.

| layer | designed in | status | where |
|---|---|---|---|
| L1 EP memory | §2 | **implemented** | `ExecutionProvider::{allocate, deallocate, copy}` in `onnx-runtime-ep-api` |
| L2 Weight residency | §3 | **design only** | no `WeightResidencyManager` type exists |
| L3a DeviceGovernor | §4 | **implemented under its old name** | `ResourceGovernor`, `crates/onnx-genai-scheduler/src/governor.rs` |
| L3b HostGovernor | §5 | **implemented; adapter in `HostLeaseGovernor`** | `crates/onnx-genai-scheduler/src/pressure.rs`, 1955 lines, modelled in `specs/tla/PressureProtocol.tla` |
| L4 ClusterCoordinator | §6 | **design only** | no type exists |
| Lease contract | §1.1 | **implemented** | `crates/onnx-runtime-memory-governor` |
| Memory mechanism contracts | #1186 Phases 1-2 | **implemented** | low-dependency `crates/onnx-runtime-memory-api`; existing governor paths re-export the moved types and traits |
| Process memory manager | #1186 Phase 5 | **implemented for registration plus session workspace transactions** | `ProcessMemoryManager` in `onnx-runtime-memory-governor`; native CUDA and `onnx-runtime-session` workspace preparation use manager-issued scoped bindings, while remaining generic allocation adapters are reported as compatibility/unattributed |
| Allocator capabilities | §1.2, §1.3, §1.5 | **implemented on all three backends** | minimal `DeviceAllocator` plus optional `VirtualBacking` and independent `SharedMapping`; CPU/eager implements only the minimum, while CUDA VMM discovers capabilities from its selected allocator |
| Virtual contiguity | §1.6 | **implemented; managed no-spill VMM is the default for native CUDA (#755)** | `crates/onnx-runtime-virtual-memory`; `CudaVmmAllocator` in `onnx-runtime-cuda-memory` reserves one range and maps 2 MiB granules on demand, leasing each before it maps it. On native CUDA the authority-governed VMM/pool path is now selected **by default, without a flag** (#755): memory-strategy inference runs unconditionally (#752) and drives policy, so a plain `serve` gets managed **no-spill** mode and does not rely on WDDM shared-memory fallback. An explicit `serve --vram-limit <bytes>` now **overrides the inferred device budget** rather than being the trigger. When the resolved budget cannot hold the package weights the runtime **automatically enables weight streaming/offload** instead of failing, so being larger than the budget is a supported configuration; a model that fits stays `FullResident` and does **not** page. **Exception (#864): on Windows/WDDM the OS shared-memory fallback pages over-budget weights from host RAM over PCIe ~30× faster than managed streaming for the single-touch decode access pattern, so managed weight streaming is *not* auto-enabled there — the effective strategy becomes `Compatibility` (`weight_offload_enabled=false`, `managed_no_spill=false`).** This affects only the *inferred* default: an explicit `ONNX_GENAI_WEIGHT_OFFLOAD=1`, `--vram-limit`, or device-budget override still selects managed streaming, and `ONNX_GENAI_MANAGED_WEIGHT_STREAMING=1` forces it. On Linux there is no shared-memory fallback, so the managed path is unchanged (#783). Failure to construct the VMM arena/pool is fatal at provider construction and names the device, the driver error, the support boundary and any requested limit; it never silently falls back to ungoverned `cuMemAlloc`. **Since #1186 Phase 7 there is no built-in eager allocator to fall back to at all** — `ONNX_GENAI_LEGACY_ALLOCATOR=1` and `ONNX_GENAI_DYNAMIC_KV_WEIGHT_LENDING=0` still select the non-lending arena configuration, but they no longer select a different *mechanism*. A caller who needs eager `cuMemAlloc` implements `DeviceAllocator` and injects it through `CudaProviderConfig::memory`, which is authoritative. The resolved budget, chosen strategy and offload state are printed at startup and exposed in `/v1/resources` (`memory_strategy`). |
| Composability of the memory paths | — | **authority-governed native path implemented** | The historical independent VMM and weight-offload toggles did not compose (#704). On native CUDA — by default under #755, or under an explicit byte limit — native CUDA constructs one authority before the allocator, charges the physical-handle pool once, registers reloadable weight residency explicitly, and admits KV/workspace growth transactionally. The legacy-allocator opt-out changes lending policy while retaining the built-in VMM mechanism; a different allocator must be explicitly injected. Performance parity with WDDM remains separate work. |
| Weight offload vs the OS | — | **fixed 2026-08-12: WDDM shared memory is now the default on Windows for inferred-over-budget models (#874)** | Measured directly on `qwen14b-zp` (8.33 GB weights vs a 7.73 GB budget), same binary, same prompt, byte-identical output, solo with `nvidia-smi` verified empty before every run: **WDDM 8.09/7.78 tok/s with `htod_bytes_per_token = 0`** (true zero-copy — the kernel reads weights in place from host RAM over PCIe) against **managed streaming 0.11 tok/s**. On `main` immediately prior the managed default measured 0.05–0.08 tok/s, so the end-to-end effect on this box is ~100×. **The cause is structural, not a tuning gap:** each weight is read *exactly once per decode step* (922 initializers, ~867 lookups/step, `SequentialDense`), so both paths move the same bytes over the same link, but ours adds a CPU memcpy into pinned staging, a VRAM allocation, a `cuMemMap`, an eviction and a synchronize — to buy VRAM residency that is discarded before it is ever re-read. **Copying to VRAM only pays off when the data is re-read from VRAM before eviction, and there is no intra-step reuse.** #874 therefore stops auto-enabling managed streaming on Windows when the OS fallback is available; explicit requests (`ONNX_GENAI_WEIGHT_OFFLOAD=1`, `--vram-limit`, a device-budget override) are still honoured, and `ONNX_GENAI_MANAGED_WEIGHT_STREAMING=1` forces the managed path back (parsed so an *unrecognized* value keeps the fast default — the inverse of the `ASYNC_PAGEIN` trap). Linux is unchanged and must stay so: with no shared-memory fallback an over-budget model simply fails there, so managed streaming competes with "does not run", not with something faster (#783's lesson about not inheriting a platform-specific conclusion). Trade stated plainly: the `Compatibility` arm has **no device budget** (`managed_limit_bytes=None`), so on a host short of RAM an over-budget model can thrash, and the governor cannot see system-wide pressure (#863). Keeping the no-spill arena while merely disabling offload is **not** an option — the physical-handle pool is a hard cap and `cuMemCreate` cannot spill, so with nothing paging the remainder the load fails outright. The durable fix remains the hybrid in #864: a resident hot set **plus zero-copy cold reads**, which is what would beat the OS rather than merely stop losing to it — **and which has since been built and measured to fail here; see the CLOSED NEGATIVE note at the end of this row.** **Feasibility is measured** (`scripts/zero_copy_host_map_probe.py`, #877; real-kernel follow-up #880): `cuMemHostRegister(READ_ONLY|DEVICEMAP)` on a read-only weight mapping succeeds and costs 3.1 ms per GiB, and **CUDA graph capture with a host-mapped weight pointer is supported, replaying bit-identically to eager** (#880) — so the cold path does not forfeit the `captures > 0` / `fallbacks == 0` gates. On bandwidth, **the sequential-proxy figure was optimistic by ~2× and is superseded**: #877 measured 11.41 GB/s with a `cuMemcpyDtoD` *from* mapped host memory, but #880 ran the **real strided int4 GEMV** — the exact kernel and launch config the engine selects — with only the weight pointer differing, and measured **~5.6 GB/s steady-state** from host-mapped memory against **~100–133 GB/s** resident, outputs bit-identical at every size. **Use 5.6 GB/s, not 11.4, when sizing the hybrid's cold path.** The correction is corroborated independently: WDDM reaches ~8 tok/s on qwen14b-zp by keeping ~7.7 GB resident and reading the ~0.6 GB remainder from host each step ≈ 4.8 GB/s of PCIe traffic — the same order, and impossible if zero-copy were ~1 GB/s. Sweeping the packed size mattered: the realistic ~12 MiB per-tensor read fits this GPU's L2, so a single-point measurement there compares a cached read against a PCIe read; the ≥64 MiB points are the honest ones, since the real 8.33 GB layer walk reads each weight once and vastly exceeds L2. Two consequences, the second of which **reverses the priority order originally assumed on #864**: zero-copy is **not** a bandwidth win (1.01× against an explicit copy) — it removes the copy's *second* pass and its machinery (staging fill, VRAM alloc, `cuMemMap`, eviction, synchronize), which subsumes #837 items 1–2 rather than competing with them; and **the resident hot set is worth ~9.7× at the realistic per-op shape, rising to ~15–24× at large N**, so maximising residency comes first and de-copying the remainder second. Registering all 8.33 GB of referenced weights also page-locks that much host RAM, which needs a policy on smaller hosts. **CLOSED NEGATIVE 2026-08-13 (#912): the hybrid was built end-to-end on this reasoning and it does not beat the OS here.** Both feasibility findings above held — real strided GEMV at ~5.6 GB/s, capture bit-identical with host-mapped pointers — so what defeated it was a limit neither probe looked for: **aggregate distinct host-mapped bytes read per decode step above ~0.44–0.65 GB silently return stale data** (48 cold weights collapsed generation 16 → 3 tokens; a single read stays bit-identical at 1/8/16/32, and a copy-instead A/B places the fault on the read), and capped at a provably safe 256 MiB the arm measured **0.73 tok/s against WDDM's 7.84** in the same session. The safe aperture (0.26 GB/step) is smaller than the traffic it must displace (~0.6 GB/step), so the lever is short by construction. It ships default-OFF behind `ONNX_GENAI_ZERO_COPY_HYBRID` with the conservative budget, as instrumentation for parts with larger host apertures — **re-measure there rather than inheriting this result in either direction.** **The closure is WDDM-scoped, and the Linux question is now answered (#925, default raised in #936).** On Linux there is no shared-memory fallback, so the 7.84 tok/s comparison arm does not exist: the hybrid's competitor is managed streaming or outright failure — and it wins by **~8×, 67 tok/s against ~8.5 median**. The aperture ceiling is a VidMm behaviour, as #863 suggested (it measured WDDM demoting our own VMM granules; a host registration being silently remapped is the same family), and it is **measured absent** on H200 (driver 580.105.08, CUDA 13, kernel 6.6): byte-identical to baseline with `fallbacks=0` up to **6.795 GB** of distinct host-mapped weights bound and re-read per decode step (704 `cuMemHostRegister` binds, n=3, all byte-identical) — ~15× the WDDM ~0.44 GB onset. The default budget is now platform-conditional: 256 MiB on Windows, 2 GiB elsewhere, deliberately bounded at >3× under the measured-safe figure because only one GPU class was tested. #783's lesson applied in both directions — the WDDM negative was not inherited onto Linux, and the Linux positive is not extrapolated past its hardware. With the hybrid closed on WDDM, the remaining levers on this row are **batching** (which creates the intra-step reuse that makes residency pay at all, #884/#891) and the **admission** side of the residency gap (~90% of it, #901). Historical figures this row previously carried (6.01 tok/s WDDM, 27× behind, `h2d_copy` 18.8% / `staging_fill` 9.0% / `vram_free` 9.0% / `vram_alloc` 2.3%, capture disabled under offload) are superseded: capture now runs under offload (#796) and the eviction-policy defect was fixed (#723). #705, #864, #874, #877, #880, #912, #925 |
| `--vram-limit` | — | **override, not trigger; managed no-spill is the default (#755)** | Under #755 memory-strategy inference runs on every native CUDA load and selects managed no-spill by default; `--vram-limit` now **overrides** the inferred device budget rather than being what turns the managed path on. If package weights exceed the resolved budget, weight offload is enabled automatically and its allowance is derived as `budget − governed device state`; the same authority owns physical VMM handles, mapped weights, KV, and workspace. A 6 GiB qwen2.5-14b int4 live run loaded, generated the expected `Paris`, stayed at 5,534,384,128 owned bytes, rejected an 8K request pre-header with 429, and completed four queued short requests without overlap-only rejection. Crossing the first physical KV-growth boundary transferred 201,326,592 bytes through one grant and reported 201,326,592 mapped KV bytes; later governed capacity exhaustion returned 429 rather than 500/OOM. Managed initialization failure is an early arithmetic/provider error, while `ONNX_GENAI_LEGACY_ALLOCATOR=1` or `ONNX_GENAI_DYNAMIC_KV_WEIGHT_LENDING=0` disables dynamic lending while retaining the VMM arena; neither restores an eager allocator. Limitation: the native server's FIFO per-request engine queue verified ordering and absence of overlap-only rejection, but did not demonstrate simultaneous live KV accumulation. Caveat carried, not closed: `activations_bytes=unknown` and `runtime_overhead_bytes=unknown` are not subtracted (#514). PRs #717, #736. |
| Managed no-spill VMM default (#755) | — | **implemented; measured on native CUDA** | Memory-strategy inference selects the managed no-spill VMM path by default (no flag) on native CUDA, and auto-enables weight streaming when the resolved budget cannot hold the weights. Locked by the ignored live test `qwen2_5_0_5b_managed_vmm_default_e2e` (Qwen2.5-0.5B int4 mobius, same process): **(A)** default no flag → `strategy=FullResident`, `weight_offload_enabled=false`, `managed_no_spill=true`, resolved budget 7,730,940,928 bytes, committed 381,681,664 device bytes, **0 page-ins** (a fitting model does not start paging); **(B)** synthetic over-budget via an explicit 268,435,456-byte `--vram-limit` → `strategy=DynamicWeightResidency`, `weight_offload_enabled=true`, `managed_no_spill=true`, streaming engaged with **434 page-ins / 432 evictions**, committed bounded to 90,177,536 device bytes (« the cap — no WDDM spill), and at that extreme synthetic cap the residency arithmetic **refused cleanly** ("no page is evictable") rather than spilling; **(C)** the historical `ONNX_GENAI_LEGACY_ALLOCATOR=1` run reported `managed_no_spill=false`; this records the policy at measurement time, not a currently selectable eager allocator; **(D)** an explicit `--vram-limit` overrides the resolved device budget. Deterministic counters only; wall-clock omitted (this box ranged 3.9–28 tok/s across identical runs, and other agents build concurrently). A native large-model run that genuinely exceeds VRAM was not measured: `qwen14b-zp` lacks `inference_metadata.yaml` (#384), so the over-budget condition was synthesized with a small explicit budget, as noted. CUDA-graph segment count is not a public counter; capture-ON-under-offload on the stable-VA path is pinned by the #796 unit tests, not re-measured here. |
| WDDM prefers OS shared-memory over managed streaming by default (#864) | — | **implemented; measured on native CUDA (`qwen14b-zp`, genuinely over budget)** | On Windows/WDDM the #755 auto-enable of managed weight streaming for an *inferred* over-budget model is now skipped in favor of the OS shared-memory fallback (weights sit in host RAM and are read in place over PCIe), which #864 measured ~30× faster for the single-touch decode access pattern — copying a weight into VRAM only to evict it before any intra-step re-read is pure overhead. The effective strategy becomes `Compatibility` with `weight_offload_enabled=false`, `managed_no_spill=false`, no governed device budget; residency is handed to the OS (trade: on a host with little free RAM an over-budget model may thrash — the governor cannot see system-wide pressure, per #863). Decided in `memory_strategy.rs` (policy change only; the residency cache, arena, and offload implementation are untouched). Gated on `cfg!(windows)` as a pragmatic stand-in for WDDM — detecting WDDM vs TCC at this layer would cross into architecture; under TCC `cuMemCreate` fails at the physical limit rather than spilling, so TCC-mode Windows users needing the managed path use the force knob. **Scope guards:** honored, not overridden — an explicit `ONNX_GENAI_WEIGHT_OFFLOAD=1`, `--vram-limit`, or `ONNX_GENAI_WEIGHT_OFFLOAD_DEVICE_BYTES` still selects managed streaming; `ONNX_GENAI_MANAGED_WEIGHT_STREAMING=1` forces it (opt-in, unrecognized values keep the fast fallback — deliberately *not* the `ASYNC_PAGEIN` trap shape); Linux is unchanged (no fallback exists, #783). Measured direct A/B, same binary, same prompt, GPU verified clear before every run, **token IDs byte-identical across all 7 runs**: WDDM default n=4 **median 7.18 tok/s** (7.10–7.67), prefill ~191 ms, `htod_bytes_per_token=0`, `page_ins_per_token=0`; forced managed (`ONNX_GENAI_MANAGED_WEIGHT_STREAMING=1`) n=3 **median 0.86 tok/s** (0.84–0.88), prefill ~1,097 ms, `htod_bytes_per_token=3,943,690,240`, `page_ins_per_token=372` — **8.3× on medians on a quiet box** (the issue's 30.7× was under this box's characteristic noise; the deterministic counters match exactly and confirm which path ran). Unit-locked in `memory_strategy.rs` (`wddm_over_budget_prefers_shared_memory_and_disables_streaming`, the WDDM/MoE/fitting/override/force variants, and `managed_default_no_flag_over_budget_model_auto_streams` proving Linux still streams). |
| Weight residency cache (CUDA) | — | **had a 0% hit rate for its entire life; fixed 2026-08-06** | `evict_to_fit` was a plain LRU evicting from the least-recently-used end, while the decode weight walk is a **cyclic sequential scan** over the layers — the pessimal pairing, which returns the hit rate to zero at *every* capacity. Measured: **6,936 page-ins, 0 hits, at both 3 GB and 6 GB budgets**, with staged bytes identical (7,870,916,608 per step) because miss traffic under this pathology is invariant to capacity. Rivals eliminated on hardware: the budget knob works (peak resident 3.0 vs 6.0 GB) and staged bytes reconcile with `page_ins × page size`. A stable-resident-subset policy measures **74.18%** against a `B/W ≈ 76%` ceiling, page-ins 6,936 → 1,791, evictions 6,286 → **0**. #720, PR #723 |
| KV page storage | — | **contract opened 2026-08-06; still host-only** | `onnx-genai-kv` implements paging, ref-counting/CoW, prefix sharing and quantization layout, and **never touched device memory**: storage was host `Vec`, `Device::Gpu(0)` a label on a struct field, and a tier migration one enum assignment moving zero bytes. Documented as a placeholder in `tiered.rs` from the start — the seam was designed in and the GPU backend behind it was never built. `PageTable` now holds `Box<dyn KvPageStore>` so a third party can supply a store without patching the crate; host stores expose slices, device stores expose an opaque span, and a host view of a device page requires explicit materialization. Stage status in #721: stage 1 (store extraction) merged in #726, stage 2 (real tier migration, charged to the governor) merged in #742, and **stages 3–4 superseded** — a `CudaPageStore` and a native CUDA decode that consumes `PageTable` are not the native-CUDA architecture, because device KV paging is owned by the VMM layer below (next sentence). Do not build them; the issue body carries the authoritative status. Device KV paging is **not** owned by `onnx-genai-kv`: under the VMM design it is owned by the CUDA VMM layer (`CudaVmmAllocator`, the #740 physical-handle pool), with committed-granule admission (#745) and growth grants (#748). `native_decode/cuda.rs` still has no `PageTable`/`PagedKvCache` consumer, and `paged_gqa.rs` is a batch-1 CPU primitive. |
| Captured graphs across a VMM remap | — | **verified on hardware 2026-08-06** | A CUDA graph instantiated before `cuMemUnmap`/`cuMemCreate`/`cuMemMap` at the same virtual address replays correctly afterwards and writes into the **new** physical pages — sentinel-proven, closing the page-recycling confound. The growth-shaped case passes, and one physical handle mapped at two virtual addresses is readable by captured work through either. Untested and treated as unsafe: unmapping while a replay is in flight. `cuMemMap` during capture returns `CUDA_SUCCESS` but is **not** proven replayable, so growth is issued outside the captured segment. This is the premise under #721 stage 4 and under re-scoping #716, and its stated falsifier did not fire. PR #727 |
| Activation planning | — | **wired for measurement; not yet allocating** | `crates/onnx-runtime-memory` now has a consumer: the session executor builds a `ViewMap`, runs the planner, and reports peak vs naive. Measured 2.4x-2.7x on qwen2.5-0.5b, though see #671 for a review finding that may inflate that. Sharing slots for real is #670 |
| Native KV page size | — | **wrong unit** | `governor_kv_config` puts a token count in `page_size_bytes` when the geometry is unknown, so the native `bytes_per_token` is 1 (#628) |
| Governor integration, server path | — | **fixed 2026-08-06** | `/metrics` reported `vram_used_bytes = 0` while a 14B was loaded and generating, because the server read the scheduler's `ByteBudget` rather than the engine's lease ledger. Admission therefore saw a permanently empty card and never applied back-pressure: 16 concurrent requests cost **12.8x** the wall clock of 8, with zero rejections. Fixed in #711 (16-concurrent 472.8 s → 126.4 s median); the tail is still bad (#706) |
| Prefix reuse | — | **implemented and measured** | The one part of this document with an unambiguous end-to-end win. On qwen2.5-0.5b with a 5,122-token shared prefix, a warm request prefilled **9 tokens instead of 5,131** and TTFT fell from 137,850 ms to **2,758 ms** — a 44x reduction. Served by native-session KV rewind; the recurrent-state snapshots of #650/#672 are a separate path that native CUDA does not currently hit (`lookups=0`). Confirmed on the HTTP server too: hit rate **0.9886** across a concurrency sweep |
| Paged attention (vLLM-style) | — | **not built, and not the plan** | Verified against the tree: `block_table` does not appear in any CUDA attention kernel. `GroupQueryAttention` takes `past_key`/`past_value` as ordinary contiguous tensors and `CompressedSparseAttention` reads a flat pointer with a computed stride, so there is no input through which a page index could be passed. Making every kernel walk a block table cannot be made uniform across backends — we do not own ORT's kernels — so vAttention-style commit-on-demand under a contiguous virtual range is the chosen route instead (#656) |

### Skip-RMSNorm BF16 staging uses the caller lane

`SkipSimplifiedLayerNormalization` declares metadata workspace planning. One
checked eight-region layout covers up to four widened BF16 inputs and four
present F32 output staging regions, aligned to 16 bytes inside the shared
SessionPersistent peak. F32 parameters are forwarded; omitted outputs occupy
zero bytes. Input geometry proves Y/residual-sum and per-group statistic counts,
including unresolved output declarations; contradictory known output facts fail
before staging. Empty groups require no workspace. Native BF16 and direct
F16/F32 routes also declare zero scratch.

The native-header capability is resolved when constructing the kernel and the
same route rule drives preparation and dispatch. Fallback binds the full caller
span before its first cast; capture requires a real owner pin covering the used
span. There is no private staging allocation, growth lock, scratch rollback or
per-region grant. Broadcast metadata remains an independently owned reusable
artifact. Failed execution clears capture readiness rather than restoring an
older success. Native BF16 statistics carry separate precision bits, so mixed
Mean/InvStdDev output dtypes retain native residual rounding and use the correct
write widths. Absent statistic/residual slots are skipped.

Host tests cover layout isolation, alignment/capacity refusal, output-presence
and dtype rules, inferred counts, overflow, zero demand and independent stat
precision. Device fixtures cover numerical results, holes, missing pins, dirty
workspace replay, native byte-exact activations with mixed statistics, and warm
proof revocation; they are compiled here, not executed. No GPU performance
conclusion follows from these checks.

### DSA index-selection scratch uses the caller lane

`DsaIndexSelect` metadata planning reports the real scores/allowed-mask composite
instead of zero demand followed by private allocation. Two disjoint 256-aligned
regions share one SessionPersistent root peak, with checked geometry and byte
bounds. Zero score cells need no scratch. No per-kernel arena, mutex, budget,
allocation-stat ledger or kernel-owned capture resource remains. Capture binds
the complete used span and requires a real caller allocation pin before launch;
failed execution revokes readiness. The numerical pipeline and existing eager
completion boundary are unchanged.

The caller-owning GPU fixtures verify stable owner identity, charge settlement,
missing/short/misaligned backing, and capture/replay after kernel drop and caller
handle retirement. Raw-event timing retains an owning graph lease around the
existing driver launches; pin checks are never bypassed. The ORT Python script
continues to validate Compute with admitted workspace and numerical parity,
without claiming its borrowed kernel view can own a graph. Local Host checks
cover layout, zero demand and typed metadata rejection. Device tests and the
Python CUDA/ORT script require hardware and are not executed here.

### Integer-affine QMoE shares one prepared composite

`com.microsoft::QMoE` now uses the same root caller lane as other prepared
kernels. A pure metadata geometry proves quantized expert layouts, routing,
separate/fused gating, grouping and independent conversion of floating operands.
Its 19 disjoint byte regions form one SessionPersistent requirement; there are
no region grants, private allocation owners, grow-only slot capacities, used-slot
flags or scratch rollback. Empty work requires zero capacity after validation.
The first migration keeps all existing simultaneously live regions disjoint;
no launch reordering or live-range compression is assumed.

The shared factory wrapper forwards planning, execution refinement and borrowed
workspace execution. Both preparation and execution use the same geometry;
known output facts must agree while unresolved output extent follows input
semantics. Runtime binds the entire layout before any widening or routing work.
Capture requires a real caller pin for the complete used span and the exact
warmed signature. Failed calls revoke readiness. Successful recording can
publish readiness again, while installed graphs retain their own caller pins
independently of later kernel warm state.

Route telemetry remains independently owned, cumulative across calls, and reset
only at its explicit coarse boundary. Its producer identities, artifact pins and
arming rules remain intact; it is never treated as disposable scratch. The
existing eager-sync debug policy is preserved: default deferred execution adds
no trailing device synchronization.

Host tests cover decode/grouped/fused geometry, mixed parameter dtypes, optional
regions, empty work, overflow and whole-layout refusal. Device fixtures use
actual caller owners outside timing/recording, including independent pending
lanes, missing pins, failed rewarm, graph retention and stable warm charge.
These device fixtures are compiled locally without CUDA execution or throughput
claims. Historical raw-pool and timing descriptions below are superseded for
this kernel's ownership only; the device algorithm sources are unchanged.

### Half-prefill accelerator scratch uses the MatMulNBits caller peak

Marlin and the FP16 dequant/cuBLASLt route use the existing MatMulNBits
SessionPersistent caller composite. Its normalization, gate and BLAS regions
now accompany two checked accelerator regions: split-K partials and one
`K * N * sizeof(f16)` dequantized-weight region. BF16 conversion regions remain
in the same composite and can be live concurrently. Eligible routes contribute
only their needed capacity; empty work, single-row half decode and the existing
small-row decode loop keep their zero-prefill-scratch fast path.

The gate/up dequant loop submits `dequant(gate) -> GEMM(gate) -> dequant(up)
-> GEMM(up)` on one compute stream. The first GEMM finishes reading the shared
weight region before it is overwritten; gate output stays in its separate
region through SiluMul. Gate/up split-K reductions similarly reuse one partials
region serially. These regions remain disjoint from normalization, gate, BLAS
and BF16 staging; the migration does not assume inter-route overlap.

The module-global `(runtime, slot, bytes)` scratch cache, its retained-byte cap,
usage locks, resource list and runtime-destruction cleanup are removed. Capacity
belongs to the root lane; kernel dispatch has no scratch allocation, return or
per-region grant. Immutable Marlin repacked weights remain a separate
kernel-owned artifact cache with real graph pins. A cold repack still prevents
capture readiness; prepared scratch alone does not prove readiness.

FP16 prefill, like BF16 staging, binds the whole composite and checks the real
used-span caller pin before dispatch during recording. This refusal happens
outside optional algorithm fallbacks. Host tests cover overflow, disabled
regions, disjoint binding and missing/short/misaligned capacity. Compiled device
probes cover direct/split-K gate/up capture, failed preparation, missing pins,
warm allocation/transfer/sync counts, replay after retiring the original caller
handle and clearing the repack cache, and final physical settlement. Device
numerical/capture/performance checks still require CUDA hardware.

### Eager rank metadata borrows the shared lane

`Mod`, `LpPool` and `NonZero` declare metadata-planned SessionPersistent caller
capacity for their per-call descriptors: respectively `3 * output_rank * 8`,
`6 * spatial_rank * 8` and `input_rank * 8` bytes. One private checked-layout
helper binds the complete u64 payload and uploads into borrowed backing. It owns
no device allocation, pool, cache, graph resource or quota ticket. Different
serial kernels can overwrite and reuse the same fitting root owner.

Empty output has zero demand. Mod infers broadcast emptiness from input facts;
NonZero also proves zero work for an empty input or scalar rank. An unresolved
output fact remains distinct from an absent output or a known scalar. Scalar
Mod has no descriptor words and skips the upload entirely. Nonempty payloads
reject missing, short, unaligned or stale-layout backing before any H2D work.

These kernels still use the existing synchronous H2D lifetime contract and eager
synchronization policy. They explicitly reject recording before uploading;
borrowed descriptors can be overwritten by another node, so removing their raw
allocation does not make them capture-safe. There are no additional control
readbacks or per-region admission/return callbacks.

Host tests exercise checked sizes, scalar/empty/unresolved facts and refusal
paths. Device fixtures compile real Metadata registrations, CPU parity after
dirty-lane reuse, stable owner identity across all three kernels, no warm private
allocations, capture refusal and physical settlement. No CUDA hardware was
available to execute those fixtures; upload latency and throughput remain
unmeasured.

### Control-driven descriptors bind before device readback

`CenterCropPad`, `Col2Im` and `QLinearMatMul` now use the same caller descriptor
path: `4 * input_rank`, `6 * image_shape_element_count` and
`2 * broadcast_batch_count` u64 words, respectively. These counts need only
shape/dtype facts; planning never reads control or scale values. Col2Im preserves
the existing flattened contiguous Int64 control ABI, including non-vector
control tensors. A vector dot product has one batch and still needs its two
offset words even though its output is scalar.

The private helper now describes records rather than only ranks. Binding yields
a consumed `BoundMetadataUpload` proof containing an operator label and a
borrowed view. It holds no owner, lease, pool, cache or grant. Each new kernel
binds the whole descriptor before its original D2H validation and consumes the
proof when uploading the exact payload. Missing, short or unaligned capacity
therefore triggers neither D2H nor H2D. The previous Mod/LpPool/NonZero paths use
this same interface; no compatibility entry point remains.

Dynamic controls/scales are still read once per existing validation step, with
no address-keyed value cache. Empty output requires no descriptor capacity but
still validates the current device values. Recording remains explicitly
unsupported, and synchronous H2D plus the eager-sync policy are unchanged.

Dense byte spans, batch strides/offset counts and Col2Im receptive/padded/location
products are checked before use. Col2Im also proves the signed-i64 range of its
actual CUDA coordinate expression; a u64-safe extent alone is insufficient.
Out-of-range coordinates fail with axis context and a corrective action.

Host tests cover scalar dot products, broadcast offsets, flattened control
lengths, empty geometry and overflow boundaries. Compiled device fixtures share
one real owner across all six descriptor kernels, check exact existing readback
counts, mutate controls/scales at the same address, and reject invalid values
even for empty output. Device numerics, lifetime execution and performance still
require CUDA hardware; the device algorithm sources are unchanged.

### Pad and Resize mixed descriptors share one byte span

Pad and Resize now declare Metadata-planned SessionPersistent caller capacity.
The descriptor helper accepts exact byte payloads as well as u64 records; both
paths use the same complete bind and consumed borrowed upload proof, without
another owner, pool, ledger or region-level grant.

Pad needs `32 * rank + element_bytes`: four 8-byte arrays followed by the fill
value. A single-byte tail is valid, and even scalar Pad keeps its fill byte(s).
Known empty output needs no capacity. Complete binding precedes the existing
pads/axes/value readback; the original early-empty validation order is retained.
Extent calculation uses i128 and checks the actual signed CUDA source-coordinate
endpoints and reflection period before launch.

Resize combines its four integer arrays and doubles into one descriptor. Normal
or sizes-based execution needs `40 * rank` bytes; HalfPixelSymmetric with selected
scales needs `48 * rank`, including its per-axis offsets. The scales pointer is
`base + 32 * rank`, naturally double-aligned. One payload and one synchronous H2D
replace the two former uploads, preserving launch ABI and completion policy.

A shared pure classifier preserves Resize-10 slot 1 and later versions' exactly
one present, nonempty scales/sizes rule. Only a selected scales source activates
the symmetric-offset region. Existing rank limits, positive finite scales,
control lengths and shape validation remain; float-derived extents are checked
before integer conversion. Resize-10 scalar descriptors can be empty under its
existing control rules. Both operators still reject recording before readback.

Host tests cover exact mixed sizes, scalar/empty cases, versioned control
selection, negative pads, signed reflection/source bounds and nonfinite or
unaddressable extents. Compiled device fixtures extend the same real root-owner
reuse to all eight descriptor operators, including odd-byte Pad, same-address
fill/control changes, both Resize symmetric routes and exact H2D/readback counts.
CUDA source strings remain unchanged. No device numerical/lifetime/performance
validation was possible locally, and fewer upload calls alone is not a measured
throughput result.

### Keep resource admission coarse and EP integration small

The physical reclaimable owner is the unit of quota. Each concurrent root lane
retains its existing lifetime capacities: serial nodes share a peak, and regions
that are live together add within one checked composite. Regions are offsets,
not tickets. Independently reclaimable weight artifacts/groups and KV blocks keep
their physical ownership boundaries rather than becoming one session-wide slab.

A warm fitting owner is borrowed without issuer acquire/return; zero demand also
skips the issuer. Growth and reconstruction after pressure are cold paths. Retained
capacity stays charged until physical retirement and settlement, including graph
pins, control-flow loans and pending releases. Pending or failed completion never
proves an idle reclaimable lane.

An EP declares/refines requirements, supplies actual backing allocation/replacement/
release and provides real completion/capture evidence. Kernels bind borrowed spans
and submit work; they implement no pool, budget or retirement policy. Control flow
borrows the root owner through `ChildWorkspaceLoan`. This uses the existing APIs;
no per-region grants, extra allocator layer or parallel plan cache is needed.

### One optional bound preparation phase

Execution preparation returns `WorkspaceExecutionPreparation::Ready(requirement)`
or `Bind(prefix_requirement)`. Metadata-only `WorkspacePreparation` remains a
separate Ready/Deferred contract; a physical-address-dependent decision cannot
enter that geometry cache. Existing one-phase kernels return Ready.

The shared `resolve` method drives the caller's existing admission operation.
Ready has no bound-hook call. Bind admits a real prefix, calls
`workspace_requirement_for_bound_execution` exactly once, then admits the final
composite if the requirement grew. Both admissions use the same lifetime lane;
there is no second owner, pool, per-region ticket or retry loop. Zero bytes skip
admission entirely, including a zero-byte prefix. Such a prefix still declares
the final lifetime/alignment: StepScoped NONE cannot change into Persistent.

The complete prepare/bind/admit/execute sequence has exclusive kernel ownership.
The prefix contains uninitialized scratch: bound preparation may inspect actual
addresses and select host algorithms, but cannot upload metadata, submit device
work, or establish live resources depending on a provisional address. Final
admission may move backing. The final requirement includes every prefix byte,
retains its offsets and lifetime, and preserves or strengthens alignment. The
kernel must prove algorithm compatibility across relocation and check it when
binding the final workspace; immutable address-bearing metadata is generated
only from that final binding. Kernels requiring address stability across these
phases cannot use this finite protocol.

Session, synchronous Eager and the ORT Compute bridge use the same resolver with
their existing physical owners. Failure during bound preparation or final
admission never launches the kernel. Eager consumes a Step owner on every error
path and preserves both a planning/execution error and a consuming release error.
Persistent/root capacity retains the existing retirement and physical accounting
contract. A fitting warm Ready plan bypasses the bound hook and issuer work.

Host tests use real governed backing across all three callers, exercise cold
prefix/final growth, retryable preparation failures, refused final admission,
consuming cleanup, warm zero issuer callbacks and final physical settlement.
The ORT bridge keeps its existing conservative policy: any Compute error retires
that state; retry uses a new state. The resolver does not weaken retirement.
Semantic Einsum now consumes this seam as described below; the common resolver
contains no operator/EP identity checks or separate resource owner.

### Einsum direct and multi-step programs borrow caller scratch

Einsum now refines Deferred requirements from actual input/output addresses before
admission. Direct cuBLASLt candidates contain host descriptors only; the exact
algorithm workspace requirement belongs to the SessionPersistent caller peak.
Execution binds the used span, requires its real owner pin during capture, and
publishes a new arithmetic snapshot only after successful submission. The old
published snapshot remains owned if candidate preparation or launch fails. Warm
reuse neither replans nor allocates private direct scratch. Empty/zero-fill direct
cases require no scratch.

Multi-step preparation builds a pure `CudaEinsumRecipe`. Programs with optional
BLAS steps return Bind for the exact arithmetic prefix. Only after that real
prefix is admitted are ActualAddress algorithms selected. One checked composite
contains the arithmetic slots and the maximum serial BLAS tail, with padding
included in the memory-ceiling check. Algorithms that exceed the existing
workspace ceiling still use the original generic-step fallback; admission or
binding failure never becomes an algorithm fallback. Programs without BLAS
candidates already know their complete requirement and return Ready directly.
Accepted empty outputs retain route/ceiling validation but have no arithmetic
slots, metadata artifact or launch steps. A zero prefix never allocates a
placeholder. No fictional scratch address,
TypedMinimum proof or blind fixed-size reservation participates in selection.

The host Program owns no scratch. Its immutable shape/slot recipe and selected
BLAS plans are independent of a final-address snapshot. Arithmetic base and every
slot offset are aligned to the shared BLAS workspace alignment. Compile-time
assertions require this alignment to be a power-of-two multiple of the BLAS
ActualAddress reporting cap. A moved final owner therefore preserves the scratch
alignment proof; final parameters are rebuilt and every selected plan's supports
contract is checked before the first metadata upload or device submission.

The snapshot binds only the actual used span, not retained arena capacity. A
larger fitting view does not rebuild metadata. Changing the caller base eagerly
builds a candidate snapshot from the same host Program and publishes it only
after successful execution; failure preserves the old snapshot and revokes
capture-ready. An installed graph independently retains its old immutable
metadata owner. Recording requires an exact warmed binding, its complete real
caller-span pin, and any immutable metadata pins; mismatch fails before upload
or launch. Arithmetic and BLAS scratch have no private pool, slot or owner.
Only immutable address-bearing metadata remains a private device artifact.

Warm calls return Ready and neither reselect algorithms, encode metadata, upload
nor allocate private scratch. The existing setup timing includes preparation and
final binding, while a metadata-only rebind counts as a rewarm without another
host Program build. Host tests cover composite overflow/padding/alignment,
zero-demand geometry, real-used-span identity and final-origin metadata encoding.
Compiled device probes cover caller admission failure, missing/short backing,
warm allocation/transfer stability, dirty-scratch replay, transactional rebind,
recording refusal, graph ownership after original caller retirement and final
physical settlement. No CUDA hardware was available to execute these probes;
GPU numerics, NVRTC, capture/lifetime behavior and performance remain unmeasured.

### Reduction metadata is one immutable payload

NVRTC reductions consume base offsets, delta offsets and expected axes as one
plan. They now share a single checked i64 payload, device owner, synchronous
upload and capture resource. Three layouts preserve natural alignment and each
ABI pointer stays inside the owner; an empty table gets one initialized i64
sentinel. Host encoding checks individual counts and aggregate capacity before
allocating/uploading. The CUDA launch ABI and numerical source are unchanged.

The cache key still includes input shape, reduced-axis mask, keepdims and the
exact axes sequence. Only a cache miss builds the checked base/delta tables and
new payload; warm hits no longer enumerate large Host offset vectors before
discovering the existing entry. Each call still checks dtype, contiguity,
output geometry and checked reduction counts. Matching committed keys reuse the
existing validated offset proof. Cold candidates remain unpublished until a
successful launch, while installed graphs independently pin old payloads across
replacement or kernel drop. Capturing a different signature remains refused.

This is an immutable artifact, separate from disposable caller workspace.
Coalescing its actual shared lifetime removes region-level ownership rather than
adding grants, a pool or a new EP lifecycle. Warm calls retain the existing zero
metadata-upload/device-allocation behavior. One cold upload replaces three
synchronous uploads, but GPU latency/throughput effects are unmeasured.

Retained `NativeDeviceAllocation` owners now use the provider's native domain
with exact requested bytes (logical zero retains one real backing byte). The
selected allocator determines mapping/physical granularity; artifacts no longer
use the raw pool's size classes or a synchronous free fallback. Coalesced tables
still own one payload per shared lifetime. The existing raw pool remains for
explicit runtime raw callers, with its existing retention policy. No reduction
in physical GPU footprint or cold latency is claimed without device measurements.

Host tests verify table order and signed/native-endian contents, aligned region
origins, initialized empty slots, complete-span refusal and overflow before
encoding. Device fixtures compile exact cold allocation/upload/resource counts,
warm reuse, attribute/all-axis numerics and capture replay; the existing
failed-call/rewarm/drop/replay fixture now pins the one complete owner. No CUDA
hardware was available to execute these device fixtures.

### Shared immutable CUDA metadata staging

Binary broadcast metadata (also used by comparison/logical/bitwise, PRelu and
Gemm bias paths) and `Where` now share a single-entry `DeviceMetadataCache<K>`.
One immutable record contains both the signature key and its device owner;
there is no representable key-without-allocation state. Staging a candidate
shares that record through an Arc instead of deep-cloning shape vectors. A
borrowed signature predicate checks the retained key before a lazy builder
encodes a new key and payload. Kernels still define their table ABI and scalar
sentinels; the helper owns allocation/upload, capture-registration checks and
the existing staged-mutation checkpoint.

A capture miss refuses before encoding or uploading. Eager misses prepare a
new immutable native owner; they do not explicitly drain old readers before
encoding or replacing metadata. Encoding refusal performs no admission, copy
or drain. Synchronous H2D upload still waits for stream completion; this change
does not make uploads asynchronous. Only successful allocation/upload/checkpoint
installs the candidate record, and each kernel
still publishes that candidate and its capture signature after successful
launch. Installed graphs independently pin old allocation owners across rewarm
and kernel drop. No new lock, pool, budget, quota callback or device owner is
introduced; records retain the existing artifact allocation policy.

This removes metadata-key construction on binary cache hits, repeated metadata
key construction on `Where` hits, and both caches' candidate key deep copies.
Capture-signature and broadcast-output shape handling still allocate Host
vectors, so this is not an allocation-free whole-call claim. Cold preparation
materializes a byte payload for the shared upload interface. Device fixtures
cover lazy hits, no explicit drain on replacement under eager deferral, staged
failure retention, capture miss rejection and replay after owner replacement
and kernel drop. Host/type checks and GPU-feature compilation can verify the
interfaces here; device execution and performance need CUDA hardware.

Binary elementwise and `Where` now keep metadata and their most recent
successful dtype/shape signature in one `WarmMetadata` record under one mutex.
Execution briefly clones the complete record, releases the lock, and performs
validation, lazy preparation, NVRTC resolution and device launches against that
local candidate. A successful call publishes the metadata/signature pair through
one short replace; old owners retire after unlocking. Poisoned publication
refuses the candidate without changing the published pair. Failed execution
preserves the previous successful A signature and owner, matching the existing
broadcast capture contract rather than SkipNorm's last-call readiness policy.

Capture validates the signature from that same snapshot and the real native
owner consumed by the candidate. It does not combine independently re-read
metadata/signature states or perform a separate post-launch capture query just
to publish. Empty `Where` keeps its no-allocation path, updates the empty
signature and may retain one previously prepared owner without consuming it;
a later nonempty capture still must match the new exact signature. Resource
collection and capture eligibility inspect the same published record. This does
not authorize concurrent warm/configuration/capture on one kernel: existing
exclusive execution contracts remain required.

The one-record clone retains the existing Host signature-vector work. No new
physical allocation, per-region ticket, grant or refund is added on warm reuse.
Host publication tests exercise metadata/proof pairing and reentrant retirement
after unlocking, including poison refusal. Device fixtures cover A success,
B post-upload failure preserving A, successful B publication, independent A/B
graph replay after kernel destruction, and empty/nonempty signature transitions.
They are compiled/listed on this CPU-only host; device lifetime and performance
are unmeasured. SiluMul and other paths without broadcast metadata retain their
existing state handling.

The same cache now backs `ScatterElements`, `GatherElements` and the shared
`PersistentMetadata` adapter used by movement, Einsum views, ScatterND,
GatherND and TensorScatter. Scatter and Gather keep distinct typed keys and
three-/four-table encoding ABIs. Their cache-hit shape comparison borrows the
input slices before allocating any replacement key. `PersistentMetadata`
compares its callers' already-encoded values; candidate cloning shares the
complete record rather than copying those values. Its pointer, logical byte
extent and graph resource derive from that record through a borrowed allocation
accessor. Empty metadata retains the initialized u64 sentinel, including exact
signed-stride bit patterns in nonempty payloads.

For this adapter, content misses use native retirement for the prior owner;
fitting warm reuse adds no drain or upload. Cold preparation materializes an
owned byte payload and retains its synchronous H2D completion. Existing kernel-specific signature checks, dynamic
control readbacks, identity/empty paths and launch-success publication remain
in their callers. The artifact labels passed to staging are borrowed, avoiding
new warm formatting. Host regressions pin table ABI and sentinel/signed-bit
encoding; the Transpose device fixture additionally checks warm allocation/
transfer/drain stability and no explicit drain for failed or successful rewarm,
while retaining its old-graph replay after rewarm and kernel drop.

### Slice metadata shares one physical lifetime

Slice's dimensions and signed strides now occupy one immutable metadata
artifact. A checked `WorkspaceLayout<2>` verifies equal table rank and individual
and aggregate addressable capacity before Host payload allocation. Each empty
table has an initialized u64 sentinel. One candidate, one metadata mutex, one
upload and one graph pin replace the previous pair. The invocation-local layout
binds both ABI pointers from the candidate's real address and logical capacity;
there is no separately cached layout or pointer state. The CUDA source and
separate dimensions/strides launch parameters are unchanged, including negative
stride bits. One successful launch publishes the complete replacement.

The combined contents form the full metadata key. Base offset remains an
independent launch argument, governed by the existing Slice plan/signature.
Eager calls still read dynamic starts/ends/axes/steps; capture reuses the warmed
fixed plan. Empty-output and scalar-copy paths remain unchanged. Warm eager
calls therefore still incur control D2H and Host shape/plan construction; the
metadata hit introduces no additional upload or retirement drain. A content
miss prepares one complete immutable replacement and retires prior ownership
through the existing native queue. Its four dynamic control D2H completion
barriers remain; there is no added metadata retirement drain, quota protocol or
new allocator.

Host regressions cover table order, signed encoding, aligned origins,
initialized sentinels, complete-span refusal, rank mismatch and layout overflow.
The device lifecycle fixture checks one cold allocation/upload, unchanged warm
metadata counters while accounting for four existing control D2H barriers,
one post-upload failure checkpoint, complete replacement, and old-graph replay
after rewarm/kernel drop. Its graph retirement assertion accounts for exactly
one 512-byte artifact class through driver release or the existing pool for
the rank-two fixture. These are compiled device assertions; CUDA execution,
actual driver memory use and latency/throughput remain unmeasured here.

### Skip normalization metadata uses the same owner contract

`SkipSimplifiedLayerNormalization` now delegates its two-table broadcast cache
to `DeviceMetadataCache`, with input/skip shapes in one non-Clone typed key and
the owner in the same immutable record. Each invocation briefly locks shared
state to clone a candidate, sharing the Arc rather than copying shape vectors.
Direct, native BF16 and BF16-through-F32 paths all consume that local candidate
through the final output conversion. No shared metadata lock is held over
encoding, upload, NVRTC resolution or kernel launches. Only successful complete
consumption publishes the candidate with a short replace; the old value retires
after unlocking. Failed calls never mutate published metadata and retain the
old graph's owner, with readiness false from entry. The Drop rollback object,
ignored failure drain and restore-under-lock path are removed.

Branches return their capture eligibility as an ordinary result. The outer call
publishes that eligibility only after metadata commit succeeds, so failed casts
and poisoned publication cannot advertise ready state. Table encoding,
allocation/upload checkpoint and actual BF16 workspace pins remain enforced.
Host tests exercise reentrant candidate retirement outside the publication lock,
including refusal with poisoned state. Device fixtures distinguish required
H2D upload counters from explicit force/drain counters, and check no work on
invalid input, failed replacement preservation, successful rewarm and old graph
replay after kernel destruction. These fixtures are compiled/listed, not run on
this CPU-only host. Synchronous H2D behavior is unchanged, and no latency or
throughput improvement is claimed.

The shared metadata hit path already queries the driver's capture status. It
now uses a strict captured-owner check: an actual capture must have a registered
ownership sink retaining the exact metadata identity, even if capture was begun
directly on the stream without runtime flags. A single validator handles owner
classification and diagnostics. The bank/planar entry points now use this same
strict owner validator after a real stream observation, as described below.

Skip's old cache hit did not perform this capture-status query. Adopting the
shared helper therefore adds that Host-side driver query to Skip metadata
hits. The current stream observation does not acquire a graph lifecycle mutex;
query cost and end-to-end performance remain unmeasured. It adds no pool, budget, metadata mutex, quota
callback, H2D upload or retirement drain to fitting metadata hits. GPU
fixtures cover stable warm counters, test-helper and direct-stream raw-capture
refusal, registered capture without a metadata pin, capture-time key mismatch,
post-upload failure/ready revocation, and replay of A after B rewarm/kernel drop.
Host checks pin broadcast-table ABI and owner-registration classification.
These device fixtures require CUDA hardware to execute.

### Einsum observes capture at execution boundaries

Arithmetic Einsum now queries the real stream capture state once per execution
and passes that invocation-local observation through direct GEMM and semantic
launch validation. Semantic snapshot/binding misses refuse before constructing
a new final-address candidate; nonzero caller scratch requires its complete real
span pin, and immutable metadata uses the strict registered-owner validator.
These checks therefore also apply when capture started directly on the stream,
without runtime bookkeeping flags. The observation is not retained in a plan or
reused across caller admission. Query failures follow the existing ready-revocation
boundaries, while the safely published snapshot remains available for eager retry.

Actual-view preparation keeps its pure Host fast return on an exact published
plan match. Every miss, including a matching staged-but-unpublished Bind recipe,
observes real capture before cold planning or prefix admission can proceed. The
bound hook independently checks before taking staged state. A published match
does not imply the caller still owns capacity: the provider's cold workspace
admission guard above independently refuses capture before grants, synchronization
or owner consumption. This covers a reclaimed lane or a fresh caller without
adding queries to fitting/zero resource admission.

The arithmetic execution entry gains one capture-status query and its existing
graph-lifecycle mutex acquisition compared with its old tracked-flag lookup.
Private launch steps reuse that observation; published preparation hits do not
query again. Cold preparation/binding has its own observation at each boundary.
No new mode cache, Context, allocator, quota callback or owner is introduced.
This is a correctness change with an unmeasured Host cost, not a throughput claim.
Device regressions cover cold raw-capture preparation, preserving staged Bind
for retry, published-plan hits with an unfunded caller, raw-capture missing pins,
and rebinding refusal with stable allocation/transfer/rewarm state. Existing
registered capture/replay, workspace dirtying and transactional failure fixtures
remain in place. CUDA source, layout and numerical routes are unchanged; device
execution and performance still require hardware validation.

### Sealed banks and the complete BlockQuantizedMoE workspace

Planar linear/MoE and BlockQuantizedMoE now observe real stream capture at their
logical launch entry and use the strict retained-owner validator before any
pipeline launch. BlockQuantizedMoE reuses that observation for its projection
banks, selected telemetry record and caller composite span. Reduce and QMoE
telemetry already observed real capture and now call the same strict validator.
The old tracked-only address check and redundant unregistered-capture flag are
removed. The remaining registered flag identifies an actual ownership sink; it
is not a substitute for driver capture status. Prefill retains its separate
transfer capability, which already queries real stream state conservatively.

BlockQuantizedMoE's cold geometry now constructs `WorkspaceLayout<6>` instead of
storing manual offsets/bytes and redoing raw pointer additions. Nonempty regions
retain their original order and 256-byte alignment; absent regions have zero
size/alignment one and are not dereferenced. No padding is added for an absent
FC3 table or after the last region. Warm execution only binds the precomputed
layout, rejecting missing, short, null, misaligned or wrapping backing before
launch. Capture requires one real owner covering the composite used prefix,
not every region as a separate grant or the whole retained capacity. A zero-work
geometry still returns before binding, observing capture or acquiring backing.

The direct planar APIs continue their existing caller-retained I/O lifetime
contract; the stricter check here concerns their sealed bank owner. Logical
launch entry now gains a driver query compared with the old flag shortcut;
the current stream observation acquires no graph lifecycle lock, and sub-kernels
reuse that entry decision.
No allocator, pool, quota callback or per-region owner is added. Query/binding
cost and GPU throughput remain unmeasured.

Host fixtures pin nonzero region offsets and total bytes with/without FC3,
zero-work behavior, overflow and complete-span failures. Device fixtures include
direct stream capture and registered capture missing the bank owner, malformed
workspace, missing caller pin, successful capture with both real pins, and the
existing replay/drop/host-allocation/preparation-counter assertions. The timing
fixture now registers the same real caller workspace pin as other capture users.
These fixtures are compiled; execution and performance require CUDA hardware.

### Cold CUDA resource preparation rejects real stream capture

A module-cache or raw-allocation-pool miss is a preparation boundary. The
runtime enters the existing process-wide synchronizing section, then directly
queries its compute stream's actual capture status before compiling/loading a regular
or raw NVRTC module, or issuing a fresh `cuMemAlloc`. A live capture returns an
actionable error before compilation, fallback selection, cache publication,
pool draining or allocation accounting. Prepare the complete resource set
before capture; rejection leaves the cold entry available for eager retry.

The query does not take the graph lifecycle mutex: capture begin holds that
mutex while waiting for synchronizers, so taking it inside the process gate
would invert the lock order. The fixture checks that cold misses acquire no
lifecycle lock and that the driver still reports ACTIVE (not INVALIDATED).

The process gate excludes registered captures on other threads, but is
reentrant on the capture thread and cannot discover an external raw capture.
The driver query closes the same-compute-stream gap; it does not discover
external capture on unrelated streams or contexts. Cache and pool hits return
before this query and acquire no new gate, quota or per-region protocol.
Existing ownership and lifetime requirements on reused addresses still apply.
No free/retirement behavior changes here.

A GPU-only unit fixture covers both registered and directly started captures,
all three cold misses, unchanged module/fallback/allocation/transfer/sync state,
warm module/pool reuse, intact capture and eager retry. It is compiled and
listed on the Host, not executed without a CUDA device. Added cold query cost
is unmeasured; warm-path source structure remains unchanged.

### Stream observation is independent of graph lifecycle state

`CudaRuntime::stream_capture_status` is the sole runtime capture-status query;
`is_capturing` and cold resource preflight reuse it. The previous public
`graph_capture_status` entry and lifecycle method are removed. The query binds
the current context through cudarc and directly observes the runtime compute
stream, shared by primary and verify slots. It reads no installation or owner
state and acquires neither lifecycle mutex.

This removes the H2D lock inversion: synchronous upload holds the process gate
before querying status, while capture begin holds lifecycle state before waiting
for the gate. Status observation can now finish without waiting for that state.
The H2D refusal, eager synchronization/copy ordering, graph mutation locks and
resource-owner checks remain in place. A status is a momentary observation, not
a capture-exclusion or address-lifetime proof; unrelated external streams remain
outside the registered gate contract.

GPU fixtures hold both lifecycle mutexes while a worker queries status and does
a real H2D upload. The receiver has a bounded wait and releases both locks before
joining even on timeout, so the former dependency fails instead of hanging.
They check no additional lifecycle acquisitions and read back uploaded bytes.
Separate registered/raw capture cases check H2D refusal before overwrite, exact
ACTIVE status, unchanged counters and successful eager upload after capture.
These fixtures are compiled and listed on the Host; CUDA execution and latency
are not verified here. Status callers remove a mutex acquisition but still issue
their existing driver query; this is not a measured throughput claim.

The Host synchronization census now excludes explicitly test-only files only
when their leading nonempty line is `#![cfg(test)]`; nested attributes and raw
strings cannot exclude a production file. Three stale unguarded entries were
removed after verifying their current early capture refusals. The remaining
allowlist and transitive synchronization checks remain enforced.

### Route telemetry uses one armed record owner

The immutable allocation scope of an armed route record now covers its six-word
header and expert bitmap together. `ArmedTelemetry` keeps one
`NativeDeviceAllocation`; QMoE publishes/validates one capture resource, while
BlockQuantizedMoE continues to pin its existing outer telemetry owner. Header
injection remains bounded to its six words. Kernel sources and two-pointer ABI
are unchanged: header is at the owner base and bitmap at byte offset 512.

The 488B gap preserves the previous minimum separation of the independently
allocated 512B classes rather than packing hot atomic fields adjacently without
measurement. The whole span is checked with `Layout::array::<u32>` before
allocation. Its rounded physical capacity equals the previous sum of the two
rounded classes; this change does not claim a VRAM-capacity saving. It changes
pool reuse from two classes/entries to one combined entry. The existing
`footprint_bytes` reports effective header + bitmap bytes, excluding both gap
and allocator rounding; actual allocation and transfer use the complete span.

Arm/reset build a complete zeroed payload and upload it once. Snapshot performs
one ordered D2H, then separates header and bitmap on the Host; it remains an
explicit boundary observation, not an atomic snapshot against concurrent
producers. These boundaries transfer an extra 488B but make one runtime copy
call instead of two. Execute/replay gain no upload, reset, grant or refund.
Epoch advancement and failure handling are unchanged.

Host tests cover header layout, zeroed gap/bitmap, last expert bits, maximum
representable domain and class equivalence at bitmap boundaries. A GPU fixture
covers one allocation/upload/readback, injection bounds, reset, and the complete
owner surviving handle drop until graph reset. Existing QMoE and
BlockQuantizedMoE route/capture suites are compiled for integration coverage.
Device execution, atomic-contention impact and throughput remain unmeasured;
512B separation is a conservative layout choice, not proof of equal performance.

QMoE retains one window-state mutex because reset writes the same record in
place. Route submission now borrows that locked state from pointer selection
through the route launch, so reset cannot pass between those steps. NVRTC
function resolution occurs before taking the mutex; the borrowed state is
released before subsequent allocations, synchronization or release-queue work.
Snapshot/reset enter global capture exclusion before locking state, preserving
the capture/queue-to-state lock order. Reset still drains completed compute and
copy work before zeroing the record; snapshot remains a coarse ordered read.

Arm publishes a complete candidate with a short ownership handoff, then drops
the prior record outside the mutex. Disarm and poisoned-state cleanup use that
same retirement handoff after unlocking. Native queue completion and graph pins own
retirement, so arm/disarm/final destruction no longer perform an ignored global
drain. Provider cleanup after its existing stream fences invokes this same
disarm path; there is no second retirement API or new quota protocol. Failed
state publication returns an actionable typed poison error and preserves the
previous record.

The early capture signature retains the exact selected native owner pin until
successful publication. Submission compares the currently selected owner with
that signature while holding the window mutex, refusing administrative
reconfiguration instead of recording a different pointer. This also prevents
host owner-address reuse during preparation. Successful capture readiness stores
the exact same pin, without re-reading mutable telemetry state. The shared
last-call-used flag is removed; warm execution adds no grant, refund, reset,
extra resource allocation or owner clone compared with the prior path.

Host tests exercise exact owner matching and reentrant retirement outside the
state lock, including candidate refusal and cleanup after poison. CUDA fixtures
compile/list assertions for submission serialization, no retirement drain,
retained old ownership and exact native settlement. Their counter assertions
track required synchronous H2D through `host_to_device` separately from
`forced_synchronization_count`, which records explicit force/drain calls. Existing QMoE graph/window
integration tests retain reset, accumulation and request-isolation coverage.
These source/Host checks do not prove device ordering or throughput; the longer
route-submission mutex interval still needs device validation.

### Variable-length attention borrows one exact caller composite

`pkg.nxrt._private::VarlenAttention` and `PackedVarlenAttention` register
`WorkspacePlanning::Metadata`. Metadata-only planning returns Deferred because
actual valid KV lengths determine scores. Execution-time preparation first
clears any old invocation and rejects real stream capture, then reads each
control tensor once, validates geometry/values/byte spans and publishes a
Host-only invocation with a complete `Ready` requirement. There is no Bind hook,
new admission protocol or control-pointer value cache. A rejected admission may
leave Host preparation until the next call; the next preparation clears it.

Both kernels borrow `[control pack, scores]` from one SessionPersistent caller
owner. Regions keep 256B alignment; score extent uses actual maximum valid KV
length, with the existing minimum stride of one for all-zero valid lengths.
Checked array layouts and products cover controls, rows, scores and all operand
and output byte spans. Padded int64 lengths must fit the existing int32 device
control ABI. Packed batch labels must fit int32. Empty output still validates
controls before returning a proven zero request, and executes without a control
upload, kernel launch or new root reservation.

Execution takes the invocation exactly once, checks input/output pointers,
offsets, devices, dtypes, shapes and strides, observes real capture again, and
binds the complete caller span before uploading. Missing/changed preparation or
invalid backing fails without fallback, repeated readback or a private device
allocation. Failure consumes the plan; callers prepare again before retrying.
A workspace address may relocate independently from tensor bindings. This uses
the existing exclusive-kernel preparation/admission/execution contract; operands
must remain valid and stable throughout that interval. Bindings do not detect
arbitrary same-address writes.

Padded nonpad lengths are narrowed once into the Host snapshot. Packed controls
include both validated cumulative arrays and the generated batch-label table in
one pack: all three device pointers derive from that pack, so allocation bounds
and device control values use the same snapshot even if live control storage is
changed. Each execution uploads one pack. Device source, floating math, launch
geometry and the existing trailing eager synchronization policy are unchanged.
Both ops remain capture-unsupported: borrowing a reusable lane does not make
synchronous control transfers legal during recording.

Host tests cover exact extent, zero/overflow/layout refusal, dtype byte spans
and stale tensor bindings. GPU fixtures compile real registry claims, repeated
fitting-owner use with no private allocation, exact one/two control readbacks and
one upload, same-address control updates across calls, packed snapshot parity,
consumed failure plans, invalid caller spans, raw-capture refusal/recovery and
zero demand. Original numerical parity suites also use the public preparation
seam. No CUDA device was available to execute these tests; Host plan/lock/query
cost and end-to-end throughput remain unmeasured.

### CSA computational scratch belongs to the native caller peak

The former `CsaDeviceBufferManager` pinned raw buffers into a graph while its
separate `CsaStateGroupCharge` lived only as long as the manager. That could
refund a charge while graph references still held the addresses; wrapping the
two in an Arc would still leave a second raw-pool/eager-retirement protocol.
The computational buffers now borrow the same caller-owned SessionPersistent
peak as other kernels. No CSA-specific lease, quota ticket, private allocation
or per-region release remains. Graph-threaded `past_* → present_*` tensors keep
their existing native state owners; the speculative checkpoint journal is a
separate resource and is not changed here.

`CompressedSparseAttention` registers Metadata planning. Metadata-only planning
is Deferred because output record rows may expose physical capacity through
live strides. Execution refinement is Host-only and returns a complete Ready
layout. Ratio-4 retains its four simultaneous regions (index transform, scores,
selection, attention scores); ratio-128 uses the first region for attention
scores. The plan preserves the previous declared sequence-capacity bounds and
enlarges record capacity when live physical row strides exceed them. Query rows
use the current views. Byte products, stride addition and 256B region alignment
are checked. Pure force-host and five-output ratio-4 paths need no compute
scratch. Host-staged paths that append device stages borrow the same parts.

Execution binds the complete span before submitting any stage. One real stream
capture observation is reused by pipeline tails; capture requires a genuine
registered caller pin covering the used span. The kernel no longer publishes
private scratch resources or stores borrowed addresses. Sources and floating
math remain unchanged. Eager warmup still prepares NVRTC modules, and captured
addresses stay fixed until graph retirement.

The old CSA workspace ledger, its RAII charge, request identities and public
ledger getters on `CsaMetrics` are removed, with no compatibility facade.
Capability validation remains property-driven in `csa_state_group`; pure
capacity facts live in `csa_layout`. Metrics report execution observations, not
an independent allocator. Budget refusal moves from kernel construction to
public caller admission. Fitting serial invocations can share a root peak with
no new quota callback. Native loan, pressure-idle, completion, failed-release and
quarantine behavior is reused rather than reimplemented in CSA.

A real graph pin is a borrowed OwnedView, not permission to discard the unique
owner. The caller keeps that owner through replay, resets graph views, explicitly
releases through the provider and waits for structured settlement. Dropping or
releasing it while views remain is an ownership error that retains/quarantines
charges; it must never be treated as successful refund. GPU regressions follow
this order and check kernel drop cannot change caller accounting, then observe
Released/zero allocation charge only after native settlement.

Host checks cover complete four-region/one-region peaks, zero/overflow,
physical-row capacity and unchanged property rejection. Existing native workspace
Host tests retain the proof for exact warm grants, distinct concurrent runs,
idle-only yielding, delegation and incomplete-release charge retention. GPU
fixtures compile actual Metadata claims, allocation-free factory construction,
warm root reuse without private allocation/transfer, malformed backing, raw or
unregistered caller capture refusal, numerical parity and replay after kernel
drop. CUDA execution and throughput remain unmeasured. The new Host layout/bind
and capture-owner checks are not claimed to have zero cost.

### Native CUDA retirement has one consuming core

Provider buffers and sealed allocations now use the same private
`enqueue_native_release` function after their caller-specific validation. The
provider still rejects foreign devices, missing ownership and foreign
context/mechanism identities; sealed owners still verify their exact generation.
Each caller invalidates its derived interleave entries before transferring
ownership. These provenance checks are not weakened by sharing retirement.

The core consumes binding or managed ownership, prepares one release and pairs
its exact settlement token with the existing queue observer. Acceptance reports
ordering, not physical unmapping: `deallocate_with_unmapped` still returns zero.
A refused enqueue quarantines the same returned request and settles that
outcome once. Preparation failures keep typed BindingError or
AllocationTransactionError sources; their consumed owners follow existing
quarantine semantics. In particular, dropping the last outstanding view cannot
retry that owner or refund retained bytes.

No runtime, new registry, quota authority, pool or per-region lease is stored in
this core. It introduces no hot execution path. This is the shared retirement
boundary used by the native allocation domain and its retained graph artifacts.

Host regressions drive this production function with real binding/managed Host
owners and independently controlled compute/copy fences. They verify pending
charges, complete settlement and exactly-once observers, closed/failed-fence
refusal with retained charges, typed outstanding-view failure without enqueue,
and the binding-only branch. Existing workspace-barrier tests now also use this
core instead of a test-specific settlement observer. GPU fixtures compile
against both callers; no CUDA execution or performance measurement was available.

### Allocator selection precedes provider publication

`CudaExecutionProvider::from_config(ordinal, CudaProviderConfig)` selects an
optional external allocator before initializing CUDA. A mismatched device is
rejected at this public boundary with the expected CUDA ordinal and offered
device. When external memory is selected, construction never creates a spare
built-in VMM arena or registration. Otherwise the same mandatory built-in VMM
construction and actionable failure behavior apply.

The completed provider has one selected mechanism for its lifetime. The former
consuming `with_memory` operation, its late-replacement guards, retired mechanism
list and allocator-teardown list are removed. This prevents a cloned runtime and
future artifact admission from racing an allocator swap. It does not require a
freeze flag, configuration lock, Arc reference-count check or per-dispatch guard.
Shutdown still pins that mechanism until its queued ownership and allocator
teardown have settled. Governor adoption preserves authority identity checks;
external immutable-weight admission remains explicitly refused.

For example, use `CudaProviderConfig { memory: Some(allocator), ..Default::default() }`
as the construction input. Defaults still resolve offload/route policy from the
environment; explicit policy/governor/manager fields can be supplied together.
Host tests exercise the actual mismatched-device constructor before CUDA loading.
GPU fixtures cover authoritative injection, allocation/free size agreement,
workspace reuse/capture and external sealed-admission refusal; they are compiled
without claiming CUDA execution on a Host-only machine.

### The provider owns one native allocation domain

The private `CudaAllocationDomain` owns the selected allocator, process-manager
binding, governor, mapped attribution, allocation/free counters, admission-closed
state and deferred-release queue. Provider and retained artifacts share one Arc
domain; there is no parallel mutable configuration. Native admission, mapped
growth and release accounting read that same state. The runtime installs one
Weak domain after complete construction and is borrowed for capture checks;
the domain never retains it. Runtime also retains the existing two counter Arcs,
which contain only atomics, so cumulative native counts survive domain teardown.
No configuration lock, per-region ticket or allocation tier is added.

Allocator selection is construction-only through `CudaProviderConfig::memory`.
The selected mechanism is registered once before the provider/runtime can escape;
there is no live allocator replacement. Governor adoption still checks the same
authority and physical pool. The construction queue guard remains armed
through fallible residency installation. Field teardown releases mapped reclaim
registration before the domain, then the selected allocator before its binding,
with the domain queue last. No second cleanup owner or Domain Drop is introduced.

The EP continues to coordinate workspace release barriers, executor/graph state,
shutdown and the terminal runtime keepalive. Existing provider trait methods
forward allocation work to the domain; retained warm workspace paths do not gain
quota calls. A retained graph artifact consumes a real binding/managed owner
through this domain. Missing or expired runtime installation refuses admission
explicitly, including standalone runtimes; there is no silent raw fallback.
Existing raw runtime APIs and their transient consumers remain a separate scope.

Host allocator/retirement regressions pass; GPU admission and deferred-release
fixtures compile and are listed, and default/GPU-feature all-target Clippy covers
the EP, plugin and session callers. No CUDA execution or performance was measured.

### Retained graph artifacts use native ownership and settlement

`NativeDeviceAllocation` admits one whole artifact or metadata composite through
`allocate_governed`, using Weights for converted/repacked constants and persistent
Workspace for metadata/telemetry. Its buffer retains the real owner and its
allocation domain. Graph resources pin the same artifact Arc, never duplicate
its allocation or charge. Final retirement validates the selected binding and
uses the common consuming release core after both stream tails. Keeping an
artifact beyond provider shutdown keeps its retirement domain/queue available;
it cannot reopen admission. The domain has no strong runtime back-edge.

Runtime allocation counts now combine raw driver calls with native logical
admissions and settled releases; they are not all driver malloc/free counts.
The provider forwards these totals without adding the same domain twice.
Native frees increase only on complete settlement, not enqueue. GPU lifecycle
fixtures wait for settlement before asserting release; raw-pool growth and the
old 512-byte retained class are no longer evidence of native retirement.

LinearAttention's large runtime head-size state was a per-execution temporary,
so it does not become a graph-artifact admission. Both registry entries declare
metadata workspace planning. One checked geometry helper determines an FP32
state span (`batch * kv_heads * d_k * d_v * sizeof(f32)`) independent of storage
dtype, optional past and sequence length. Sizes within local-column capacity
need no scratch; larger sizes borrow a persistent caller lane, including zero
sequence with nonempty state. Warm fitting execution performs no internal
allocation or quota request. Missing/misaligned/short backing is refused, and
capture requires a real registered pin covering the used state span.

Host regressions exercise the real graph owner, manager/domain and native
retirement with controlled fences: last-pin lifetime, retained domain, pending
charges, settlement and no retry/refund on refusal. Geometry/layout checks cover
thresholds, zero extents/sequence, overflow and malformed backing. GPU fixtures
compile numerical parity across state sizes/dtypes, pinned recurrent capture,
missing-domain refusal and monotonic/nonduplicated counters; CUDA execution and
throughput remain unmeasured. Migrating raw pool allocation to selected native
backing changes physical granularity and cold behavior, so no memory/performance
improvement is inferred from Host tests.

### Prefill staging keeps two exclusive native slot owners

The whole-layer prefill double buffer reserves two independent
`NativeDeviceAllocation` owners through its runtime's existing provider domain.
The former graph-specific owner name is removed; graph pins use its shared
constructor, while prefill holds exclusive values. One cold admission per stable
slot keeps failure isolation without per-layer, per-row or per-tile tickets.
There is no second residency budget or accounting ledger. Content is Weights;
selected allocator, capture checks and native mapped accounting remain canonical.

Reservation validates the per-slot layout and two-slot peak before casts, then
prepares both native owners and both pinned sources before publishing either
slot. A second-slot refusal retires the unpublished first owner through the same
queue, so its charge is released only after settlement. Slot pointers and
capacities come from the owner, instead of separately maintained raw fields.
Repeated fill/wait/release changes data and existing fences, never slot backing
or quota. Replacing an already reserved transfer is explicitly refused.

Pinned source reads have three states: Idle, Unproven and Fenced. The transfer
sets Unproven before attempting H2D submission and publishes a reuse fence only
after recording succeeds. An enqueue or fence failure cannot later use fence
zero as a fake completion proof. Actual completion (including an authoritative
fallback sync witness) permits pinned reuse; absence of submission is safe to
drop but does not forge a pool-return witness. Unknown completion retains the
source and explicitly quarantines its native destination with
`QuarantineReason::CompletionUnknown`. The healthy sibling can still retire.

Normal teardown and defensive Drop share this path. Device ownership goes to
the existing two-stream deferred queue; it no longer ignores a failed global
compute drain and raw-frees the destination. Final per-slot fences are handled
without claiming enqueue is refund. Pinned retention remains a separate safety
condition: only a real copy-completion witness returns pages to the pool.
Quarantined native charges stay visible in the manager rather than disappearing
inside a forgotten raw-pointer bundle. Typed binding/transaction errors remain
in the source chain through native, prefill transfer and rejection boundaries.
Capture admission remains unchanged; this does not enable pipeline capture.

Host checks cover the actual native quarantine/charge path, typed capacity
refusal, failed read proofs, address/peak overflow and typed prefill causes,
alongside the existing generic pipeline state machine. GPU fixtures compile
second-slot refusal, direct Drop, single-slot quarantine and normal multi-layer
reuse/settlement. They are not CUDA execution or performance measurements. The
native allocator can change physical granularity and cold reservation behavior;
no footprint or throughput improvement is inferred from these Host checks.

### Sealed weights and workspace share cold native admission

The CUDA provider's private `allocate_governed` function is the common cold
entry for native workspace and sealed immutable weights. It checks provider
liveness and real capture state before injected allocation failure, mapped-size
planning, mapped-growth admission and the existing allocation transaction.
Sealed uploads use the `Weights` content role; they no longer inherit the
legacy generic allocator's Workspace classification. Both trait-based constant
uploads and direct planar-bank uploads reach this guard before any grant,
allocation or H2D copy. Capture rejection does not consume a pending allocation
fault injection. Generic and native allocation paths share one failure point;
the native path includes workspace requests as well as sealed requests.

The workspace release barrier stays outside that common function. Workspace
admission checks capture before waiting, then rechecks after the possible wait;
sealed weights do not wait on unrelated workspace settlement. Content role and
mapped arena zone are separate: the same authority still owns physical handles,
and the same shared mapped allowance funds mappings without another process
reservation or per-region lease. Existing governed VMM allocations already used
AuthorityManaged accounting; this change does not claim they previously bypassed
quota. Construction without an external governor retains its explicitly reported
Compatibility semantics.

A failed upload or post-upload publication checkpoint retires its unpublished
unique owner through the same structured queue. Combined upload/retirement
failures preserve both typed errors rather than flattening them into a string.
The GPU fault seam tests successful upload followed by publication failure; it
does not simulate a real asynchronous CUDA DMA fault. Normal sealed-owner Drop,
graph lifetime and settlement remain unchanged, and retained physical pool
capacity is not confused with the returned allocation charge.

Host tests verify typed error preservation. Compiled GPU fixtures check both
raw-capture entry points, role/charge-mode/process-reservation records, copied
bytes, allocation failure, post-upload rejection and deferred release. CUDA
execution and performance were unavailable. No new warm inference allocation or
quota callback was added; this does not establish a universal zero-callback
contract for arbitrary existing StepScoped callers. Retained graph artifacts now
use the same domain; other explicit raw runtime consumers remain separate.

### Physical release pins are independent of the runtime graph registry

The deferred release queue lives in `onnx-runtime-cuda-memory` and is shared by
Native CUDA and the ORT managed allocator. CUDA provider-context registrations
pin the release queue, whose fence
source owns only the actual CUDA context, compute/copy streams and a shared
legacy-upload failure latch. They do not permanently root the complete runtime.
This removes the indirect `graph -> managed allocation -> context -> runtime`
back-edge as well as the queue's former strong reference to the runtime.
Ordinary releases still record two stream events; an unsettled legacy upload
adds the default-stream tail even after the runtime itself has been destroyed.

Execution handles have a different lifetime from these physical pins. The
provider's once-only cleanup boundary hands one runtime Arc to a
`StreamOrderedKeepAlive` action before retiring registration and closing the
queue. Only completed stream fences permit that action to drop its Arc. This
protects modules, BLAS/cuDNN handles and private allocations from early teardown
without permanent allocation/context cycles or per-token ownership traffic.
Existing provider graph reset and deferred cleanup ordering are preserved.

Rejected retirement is recorded in the queue's retained diagnostics. An action
that never executes deliberately retains its final Arc even if the queue later
dies, including device loss, rather than issuing unordered CUDA destructors.
That exceptional path leaks execution resources and does not claim successful
retirement or quota refund. Physical fence-owner destruction holds the global
capture exclusion through its CUDA stream/context field destructors, just as
runtime destruction already does.

Capture-sensitive terminal actions release the queue execution gate before
entering process capture exclusion. Active capture defers them while their
ownership stays pending; execution reacquires the queue gate and rechecks device
loss. This establishes capture exclusion before the queue gate, including when
a destructor enqueues child retirement. No finalizer thread or second pool is
introduced.

Host tests exercise two-stream completion, exactly-once handle retirement,
refusal/loss retention, capture deferral with late child enqueue, device loss
during that deferral and queue teardown. GPU fixtures compile physical fence
use after runtime destruction, shared legacy-latch updates, and provider teardown
without an extra runtime Arc in the test. No CUDA execution or teardown-latency
measurement was available. Retained artifacts have not yet migrated to native
allocation transactions; this separation establishes the lifetime boundary
required for that migration without introducing a new EP protocol.

### Checkpoint snapshots have one dedicated native owner and an exclusive token

`CsaCheckpointJournal` now borrows its provider and owns one native
`WorkspaceAllocation` containing checked 256B-aligned main/index regions. It
must not borrow the reusable compute peak: saved carry data spans multiple
operator executions. Allocate the journal once per runner/request and reuse it across checkpoint
windows; dropping a token only releases its borrow. Zero capacity causes no
allocation. Snapshot and restore contain no allocation or
quota API calls; retirement uses the existing provider release/settlement path.
The raw allocation pair and raw free Drop are removed.

`checkpoint(&mut journal)` returns a non-Copy, non-Clone
`CsaCheckpoint<'journal, 'provider>` with an exclusive journal borrow and the
original carry spans. Restore is a method on that token, not an operation taking
an arbitrary journal/token pair. A still-used token prevents a new snapshot
from overwriting its storage, including when the sequence generation is
unchanged. Positive and compile-fail documentation examples verify that borrow
contract on the Host. Independent journals can each have a live token; this does
not imply transaction atomicity across layers.

Both operations validate sizes/spans and reject actual stream capture before
copying. Restore validates generation, accepted prefix, optional int64 scalar
conversion and nonoverlap with snapshot storage before the first write. Zero
capacity stays zero, not a hidden one-byte carry. A zero compression ratio is
rejected. The unsafe caller still guarantees live carry/cursor memory in the
provider's context, correct producer ordering and exclusive access during
copies. Saved raw addresses are not Rust ownership proofs for external state.
Device errors may leave a partial restore; callers stop inference and explicitly
retry the held token or retire the window. Success metrics advance only after
all copies and the optional scalar write complete.

The provider borrow keeps the release queue alive. Explicit consuming
`release()` transfers the dedicated owner once; Drop uses the same path only
when ownership remains. Success means retirement was accepted, not immediate
quota return. Failed release/preflight does not retry a consumed owner and
native quarantine preserves charges. Release during capture is invalid and
keeps native ownership charged rather than issuing an unsafe copy/free. Normal
callers retire after the speculative window and observe provider settlement.

Host tests cover checked capacities, empty spans, overlap/wrap and restore
preflight. GPU fixtures compile exact bounded carry restores, same-address
journal reuse only after token release, capture refusals, unchanged native
allocation identities/charges during the window, zero-capacity construction,
explicit release and Drop fallback with Released settlement. Negative restore
cases read back dirty carries/cursor to detect partial mutation; allocation
fingerprints alone are not evidence of zero issuer callbacks. Code inspection
establishes that quota calls are confined to construction/retirement. No CUDA
execution or throughput measurement was available. The existing synchronous
D2D/H2D policy is preserved; Host binding/capture-query cost remains unmeasured.

### CUDA raw allocation audit (#736, 2026-08-10)

The dated audit and measurements below preserve historical evidence. The current
GQA, standard Attention, quantized MatMul prefill/BF16 staging, and variadic Sum/Mean contracts above
supersede their old private-scratch and fallback descriptions. GQA now requires
prepared backing for sequence metadata as well as its other temporary regions;
MatMul dynamic BF16 staging, portable half-prefill, accuracy-4 decode activation
and generic f32 dequantization no longer own raw scratch.


Updated through #736 (default-domain `Attention` staged K/V) on 2026-08-12.

Scope: production code in `crates/onnx-runtime-ep-cuda`,
`crates/onnx-runtime-session`, and CUDA kernel launch support. Test-only
`alloc_raw` calls under `#[cfg(test)]` are excluded. The only direct `cuMemAlloc`
entry points in this scope are `CudaRuntime::alloc_raw`
(`crates/onnx-runtime-ep-cuda/src/runtime.rs`, kernel metadata uploads) and the
cuDNN workspace (`crates/onnx-runtime-ep-cuda/src/cudnn/mod.rs`). Since #1186
Phase 7 there is **no** eager `cuMemAlloc` allocator behind the EP allocation
authority seam at all: the VMM allocator is the sole built-in mechanism there,
and the two sites above are kernel scratch, not the allocation authority. The
exact set is pinned by
`crates/onnx-runtime-ep-cuda/tests/no_built_in_eager_allocator.rs`, so adding a
third site fails a test rather than quietly widening this paragraph. `crates/onnx-runtime-session` has no CUDA raw allocation
call; it owns the governed workspace preparation path
(`executor/bindings.rs:16`, `executor/dispatch.rs:1538`).

| file/line | owner | byte formula | size source | lifetime class | status |
|---|---|---|---|---|---|
| `kernels/attention.rs` (`blas_softmax_scratch_layout`) | `Attention` cuBLASLt/softmax scratch | `align256(batch * num_heads * sq * sk * elem_size) + WORKSPACE_BYTES` | prompt/cache dependent score matrix + static cuBLASLt ceiling | step-scoped | **governed by #753** inside one prepared workspace; execution without that workspace is rejected |
| `kernels/csa_checkpoint.rs` | CSA main/index checkpoint snapshots | checked dedicated native composite | declared carry capacities | journal lifetime | native owner and structured retirement |
| `kernels/compressed_sparse_attention.rs` | CSA computational scratch | checked caller composite | live query rows / declared and physical record capacity | SessionPersistent caller peak | private manager and charge removed; native owner settlement |
| `kernels/elementwise.rs:699` | elementwise scalar/shape metadata upload | `metadata_bytes.len()` | op arity/rank | step-scoped | raw bypass |
| `kernels/fused_gemm.rs` | fused GEMM cuBLASLt workspace | selected heuristic `workspaceSize` (ceiling `WORKSPACE_BYTES`) | shape/dtype/algorithm dependent | session-persistent shared peak | **governed by #799** via the shared exact plan/execute helper + prepared workspace |
| `kernels/gemm.rs` | GEMM cuBLASLt workspace | selected heuristic `workspaceSize` (ceiling `WORKSPACE_BYTES`) | shape/dtype/algorithm dependent | session-persistent shared peak | **governed by #799** via the shared exact plan/execute helper + prepared workspace |
| `kernels/group_query_attention.rs` `workspace_requirement`, scores region carved at `:2774` (`WS_SCORES` region) | `GroupQueryAttention` f32 reference score buffer | `batch * num_heads * sq * present_capacity * sizeof(f32)` | prompt/cache dependent (`sq * present_capacity`) | session-persistent | **governed by #795** via `workspace_requirement` + prepared workspace, reserved only on the f32 reference path (now the score region of the #736 composite) |
| `kernels/group_query_attention.rs` `workspace_requirement` (packed Q/K/V staging region) | `GroupQueryAttention` packed QKV-projection staging | `align256(B·sq·num_heads·head_dim·elem) + 2·align256(B·sq·kv_num_heads·head_dim·elem)`, only when a packed QKV tensor is split | prompt-dependent (`sq`), elem = `dtype.byte_size()` (f32=4, f16/bf16=2) | session-persistent | **governed by #736** via `workspace_requirement` + prepared composite workspace, sized through the shared `gqa_workspace_layout`/`gqa_packed_staging_bytes` helpers; reserved only on the packed-input split route, `NONE` when Q/K/V arrive separately |
| `kernels/group_query_attention.rs` `gqa_transpose_scratch` + `gqa_workspace_layout` (`WS_Q_BNSH` / `WS_OUT_BNSH`) | `GroupQueryAttention` Q/output BNSH transpose scratch | Q: `align256(B·sq·num_heads·head_dim·elem)` when `sq>1`, packed input, or RoPE; output: the same aligned bytes only when `sq>1` | prompt/dtype/route dependent | session-persistent | **governed by #736** in the existing GQA composite; unpacked non-RoPE `sq==1` uses Q/output directly and charges `NONE` absent another region; packed `sq==1` overlays Q extraction with packed-Q staging |
| `kernels/group_query_attention.rs` `GqaWorkspace::reserve` | `GroupQueryAttention` remaining pooled slots (present K/V / metadata) | slot-specific `bytes.max(1)` | cache/batch dependent, then reused | session-persistent growable state | raw bypass; scores, packed Q/K/V staging, and BNSH transpose slots are excluded — carved from the prepared composite on governed execution |
| `kernels/index_share.rs:708` | `pkg.nxrt._private::IndexShare` selected-token attention workspace | aligned sum of reachable present staging, `B * q_heads * q_seq * selected_width * 4`, and optional `2 * B * sizeof(i64)` | prompt/cache dependent | session-persistent | **governed by #751** via `workspace_requirement` + prepared workspace |
| `kernels/einsum.rs`, `einsum/plan.rs` | direct and multilinear arithmetic/BLAS temporary regions | exact direct plan or checked arithmetic prefix plus max serial BLAS tail | shape/dtype/actual-address algorithm | SessionPersistent shared caller peak | Ready or one bound prefix phase; actual used-span capture pin; no private scratch owner |
| `kernels/einsum/plan.rs` | immutable final-address launch metadata | exact encoded generic-step program | complete I/O identity and final used-span binding | independently pinned immutable device artifact | fresh candidate published only after successful execution; installed graphs retain older metadata |
| `kernels/index_transform.rs` | CenterCropPad/Col2Im descriptors | respectively `4 * rank * 8` and `6 * control_elements * 8` | input rank / checked image-shape control length | SessionPersistent caller peak | complete bind before existing D2H; exact borrowed upload |
| `kernels/indexing.rs` | ScatterElements/ScatterND mean accumulator state | `data_numel * (16 or 24)` | output shape/dtype dependent | session-persistent shared caller peak | governed metadata requirement; real used-span capture pin; no private scratch owner |
| `kernels/indexing.rs` metadata caches | shape/indexing descriptors | `bytes.len().max(1)` | op/rank/shape dependent | shape-keyed persistent metadata artifact | native allocation-domain owner and capture pin; separate from disposable mean state |
| `kernels/matmul.rs` | dense MatMul cuBLASLt workspace, including F32/F16 single-row paths | exact cached ActualAddress plan `workspaceSize` | shape/dtype/alignment/algorithm dependent | session-persistent caller lane peak | metadata Deferred, execution refiner fixes the plan before admission; no private device scratch |
| `kernels/matmul.rs` | batched/broadcast MatMul cuBLASLt workspace | metadata planner heuristic `workspaceSize` | shape/dtype/algorithm dependent | session-persistent shared peak | existing governed metadata bound; non-capturable |
| `kernels/matmul_nbits.rs:3599` | `MatMulNBits` accuracy-4 decode activation quantization | `padded_k + (padded_k / block_size) * sizeof(f32)` | model config (`K`, `block_size`) | model-lifetime fixed scratch | raw bypass |
| `kernels/matmul_nbits.rs:3980` | `MatMulNBits` f32 dequantized weight fallback | `K * N * 4` | model config (`K`, `N`) | step-scoped/prefill fallback | raw bypass |
| `kernels/matmul_nbits.rs` | `MatMulNBits` f32 cuBLASLt workspace | selected heuristic `workspaceSize` (ceiling `WORKSPACE_BYTES`) | shape/dtype/algorithm dependent | session-persistent shared peak | **governed by #799**; direct GEMV/tiled routes report `NONE` |
| `kernels/matmul_nbits.rs:4425` | `MatMulNBits` RMSNorm prefill activation scratch | `M * K * sizeof(f16)` | prompt-dependent (`M`) and model config (`K`) | request/prefill-dependent | raw bypass |
| `kernels/matmul_nbits.rs:4942` | `MatMulNBits` decomposed SiLU scratch | `output.byte_size()` | output shape/prompt dependent | step-scoped | raw bypass |
| `kernels/matmul_nbits.rs:5200` | `MatMulNBits` gate/up RMSNorm prefill scratch | `M * K * sizeof(f16)` | prompt-dependent (`M`) and model config (`K`) | request/prefill-dependent | raw bypass |
| `kernels/mod_op.rs` | Mod broadcast metadata | `3 * output_rank * 8`, zero for scalar/empty | broadcast shape | SessionPersistent caller peak | checked borrowed upload; no private allocation |
| `kernels/movement.rs:239` | movement op metadata | `bytes.len()` | op/rank/config | step-scoped | raw bypass |
| `kernels/nary.rs:264` | N-ary fp32 scratch | `n * sizeof(f32)` | output element count | step-scoped | raw bypass |
| `kernels/nary.rs:271` | N-ary metadata | `metadata_bytes.len().max(1)` | op arity/rank | step-scoped | raw bypass |
| `kernels/nonzero.rs` | NonZero coordinate strides | `input_rank * 8`, zero for scalar/empty | input rank/output emptiness | SessionPersistent caller peak | checked borrowed upload; no private allocation |
| `kernels/normalization.rs:1563` | normalization metadata | `metadata_bytes.len()` | op/rank/config | step-scoped | raw bypass |
| `kernels/packed_varlen_attention.rs:581` | packed-varlen metadata | `bytes.max(1)` | batch/sequence metadata | step-scoped | raw bypass |
| `kernels/pad.rs` | Pad integer arrays plus fill bytes | `32 * rank + element_bytes`, zero for empty output | rank/dtype | SessionPersistent caller peak | complete byte-span borrow before controls; no private allocation |
| `kernels/pooling.rs:538` | pooling metadata | `bytes.len()` | rank/kernel config | step-scoped | raw bypass |
| `kernels/qlinear_matmul.rs:299` | QLinearMatMul metadata | `bytes.len()` | rank/quantization params | step-scoped | raw bypass |
| `kernels/qmoe.rs`, `qmoe/workspace.rs` | integer-affine QMoE routing, expert intermediates, grouping and float widening | one checked composite of the 19 reachable regions | rows/experts/hidden/intermediate, activation/gate route and each operand dtype | shared SessionPersistent caller peak | metadata planning and actual used-span capture pin; no private pool or slot owner |
| `kernels/reduce.rs` | immutable reduction base/delta/axes metadata | `8 * (max(base_count,1) + max(delta_count,1) + max(axes_count,1))`, checked | shape/mask/keepdims/exact axes | one shape-keyed immutable artifact | one allocation/upload/pin; published only after successful execution; no warm table rebuilding |
| `kernels/resize.rs` | Resize integer arrays, scales and optional symmetric offsets | `40 * rank` or `48 * rank`, zero for empty output | rank/selected source/coordinate mode | SessionPersistent caller peak | one combined borrowed upload; no private allocation |
| `kernels/standard_attention.rs:633,777` (`std_attention_workspace_layout` / `workspace_requirement`), selected at `:1690-1766` | default-domain `Attention` f32 scores + staged dense K/V composite | scores `batch * q_heads * q_seq * total_seq * sizeof(f32)` on every route; staged key/value, when reachable, each `batch * kv_heads * present_seq * head_dim * element_bytes`, with 256-byte region alignment | prompt/cache/route dependent | step-scoped on per-call prefill/batched dense growth; session-persistent on capture-eligible single-token dense growth | **governed by #736** through one shared plan/execute layout; fixed-capacity append, no-past, and missing present-output routes add **zero** staged-K/V bytes (the always-live scores remain); direct-`execute` compatibility keeps self-owned scratch |
| `kernels/standard_attention.rs:1780,1799-1803` | default-domain `Attention` capture/eager control metadata | device valid length `sizeof(i32)`; offsets + pad limits `2 * batch.max(1) * sizeof(i64)` | batch dependent, negligible | step-scoped on eager calls; retained for capture-eligible decode | raw bypass; staged K/V and scores are excluded and governed by #736 |
| `kernels/varlen_attention.rs:531` | varlen attention metadata buffer | `bytes.max(1)` | batch/sequence metadata | step-scoped | raw bypass |
| `kernels/where_op.rs:123` | Where metadata | `metadata_bytes.len()` | broadcast rank/config | step-scoped | raw bypass |
| `runtime.rs:391` | capture-error latch | `sizeof(u32)` | static | session-persistent | raw bypass |
| `weight_paging.rs:377` | lazy weight page upload | `bytes.len()` | weight tensor storage | already-governed tensor/output allocation? no; weight paging has separate residency accounting | session-persistent until page eviction |
| `weight_paging.rs:424` | async lazy weight page upload | `bytes.len()` | weight tensor storage | weight residency/page lifetime | governed by weight residency budget, not workspace contract |
| `weight_paging.rs:479` | staged async lazy weight page upload | `len` | weight tensor storage | weight residency/page lifetime | governed by weight residency budget, not workspace contract |
| `weight_paging.rs:643` | multi-region lazy QMoE weight binding | `weight.region_bytes_len()` | weight tensor storage | weight binding/page lifetime | governed by weight residency budget, not workspace contract |

#751 governs the `IndexShare` slice — routing it through
`Kernel::workspace_requirement`, prepare-only planning, `allocate_workspace`, and
`MappedGrowthGrant` rather than a kernel-owned raw scratch pool. `IndexShare` is
a real but **low-byte** governed slice, not the largest live bypass in this
table. Before #751, its two `present_key`/`present_value` staging segments (the
largest part of the reservation) were reserved but unused on the common
three-output decode path, where present K/V is written directly to output
tensors. #751 now threads the static output arity through the shared layout
helper: the three-output path reserves only scores (and optional frontier
metadata), while the one-output path retains staging because execution uses it
(`kernels/index_share.rs:603-631`, `:867-910`). In decode `q_seq == 1` with a
sparse `selected_width`, so the live bytes are small. `IndexShare` is also a
`pkg.nxrt._private` custom op used only by GLM/DSA sparse-attention families, so it is not
on the hot path for dense models (#751).

The **`GroupQueryAttention` `WS_SCORES` slot** is governed by #795: the f32
reference-attention score buffer — `batch * num_heads * sq *
present_capacity * sizeof(f32)`, quadratic in `sq * present_capacity` and the
largest remaining live GQA scratch — now routes through
`Kernel::workspace_requirement` (reporting the exact bytes), prepare-only
planning, and a prepared workspace consumed by `execute_in_context`. Planning
and execution size the reservation through the **same** `gqa_reference_scores_bytes`
helper, so they cannot drift; a shortfall errors deterministically rather than
under-allocating. Because `sq * present_capacity` is prompt-dependent, the
executor grows the session-persistent slot transactionally through a
`MappedGrowthGrant` against the device authority, and capacity refusal surfaces
as the pre-header **429** typed path (`TierExhausted` / `CapacityUnavailable`,
#743) rather than a late 500/OOM. The compatibility/opt-out path (no
executor-prepared workspace) keeps its self-owned pooled scratch.

**Lifetime, and why it differs from Attention cuBLASLt/softmax (#753).** GQA's slot
allocator grows each slot to the largest geometry seen and **retains** it across
decode/prefill steps — a standing claim held for the whole session — so
`WS_SCORES` is charged as `WorkspaceLifetime::SessionPersistent`, not the
`StepScoped` lifetime cuBLASLt/softmax's per-call scratch used. A graph mixing QMoE,
IndexShare, Attention cuBLASLt/softmax (step-scoped) and GQA (session-persistent) now
exercises both per-lifetime-class peaks; the two classes are reserved into
separate executor slots so neither peak stands in for the other.

**Route-specific attention scratch.** GQA's f32 reference route reserves a
score matrix. The fp16/bf16 cuBLASLt/softmax route also reserves a score matrix,
plus cuBLASLt workspace, in its own region of the prepared composite. Flash
prefill does not reserve attention scratch; split-K decode reserves partial
states rather than a score matrix. This is separate from the composite's
staging and metadata regions. In Auto mode, planning uses the input-derived
length bound: if that bound selects flash prefill, shorter valid lengths do
too; otherwise the composite reserves the fallback scratch even if the actual
length selects flash prefill.

#799 governs the cuBLASLt GEMM follow-up. The initial hypothesis — one fixed
32 MiB session-persistent allocation — was conservative but still
over-reserved: `WORKSPACE_BYTES` is only
`CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES`, while the selected algorithm exposes
its actual `workspaceSize`. On the RTX 4060 Laptop GPU regression shapes,
standard `MatMul`, `Gemm`, `MatMulNBits`, `FusedMatMulBias`, and most
`FusedGemm` cases selected **0 bytes**; the largest observed selection was
**96 bytes** (`FusedGemm`, transposed operands). Planning and execution now use
the same cuBLASLt plan helper and reserve the exact selected size, with a
deterministic error if execution ever selects more than the prepared slot.

The four newly governed kernel families share one **session-persistent peak**,
not four node reservations: on the measured shapes that is 96 bytes instead of
`4 * 32 MiB` (saving **134,217,632 bytes**, ≈128 MiB). Including the already
governed Attention cuBLASLt/softmax workspace, the five-site naive accounting would be
160 MiB; measured planned cuBLASLt scratch is `32 MiB + 96 bytes`, the same
**134,217,632-byte logical-reservation saving**. Under the managed VMM's 2 MiB
physical granule, the 96-byte peak commits one granule, so the five-site physical
total is 34 MiB rather than 160 MiB — **132,120,576 bytes (126 MiB) saved**.
Attention is intentionally not folded into the persistent slot: its 32 MiB
region is live concurrently with its score matrix inside one step-scoped
composite buffer, while direct `execute` must retain the compatibility/opt-out
raw fallback. The executor therefore shares exactly where the lifetimes and
interface permit, rather than falsifying attribution to reach a nominal
one-buffer result.

#### Governed by #736: default-domain `Attention` f32 scores

The largest evidenced non-QMoE score bypass after #795/#799 is now governed:
`standard_attention.rs` (`workspace_requirement` at `:614`, consumed at `:1480`).
Every default-domain `Attention` dispatch materializes
`batch * q_heads * q_seq * total_seq * sizeof(f32)` scores in device memory
(`attention_row` stages the row scores in global memory for softcap/mask/softmax/
`probs·V`, in fp32 regardless of the f32/f16/bf16 operand dtype). At
`B=1, H=32, q_seq=total_seq=2048` that is **512 MiB** — larger than the
already-governed cuBLASLt/softmax range (#753). It now routes through
`Kernel::workspace_requirement`, prepare-only planning, and a prepared workspace
consumed by `execute_in_context`; planning and execution size the reservation
through the **same** `std_attention_scores_bytes` helper, so they cannot drift,
and a shortfall errors deterministically rather than under-allocating. Capacity
refusal surfaces as the pre-header **429** typed path (`TierExhausted` /
`CapacityUnavailable`, #743) via `MappedGrowthGrant` (#748) against the device
authority. The compatibility/opt-out path (direct `execute`, no
executor-prepared workspace) keeps its self-owned scratch — pooled on the
capture-eligible route, per-call otherwise.

**Negative result — no route reports `NONE` (genuine use, unlike #751/#795).**
`attention_row` has **no** shared-memory/flash route: it always stages the score
matrix in global memory, so — unlike GQA's f32-reference-only `WS_SCORES` (#795)
or the fused Attention prefill path (#753) — *every* valid dispatch materializes
and reserves the fp32 scores; only unresolvable or non-float input metadata
reports `NONE` (execution then raises the precise error). This is recorded so the
next reader does not re-investigate expecting a route that charges zero.

**Both lifetime classes, modelled truthfully.** The score matrix is
route-dependent: a single-token decode (`batch == 1 && q_seq == 1`) is the only
shape that can take the capture-eligible pooled route whose buffer is retained
across steps, charged `WorkspaceLifetime::SessionPersistent` (small: linear in
`total_seq`, ~256 KiB at the example shape); every multi-token prefill (the
512-MiB-class quadratic worst case) and batched dispatch takes the per-call route
whose scratch is freed on each exit, charged `WorkspaceLifetime::StepScoped`.
Prepare-only planning reserves each class into its own executor slot (#753), so a
graph mixing them governs both. The classifier keys the split on static input
metadata (`batch`, `q_seq`), a conservative proxy for capture eligibility; the
frozen fixed-capacity decode path over-estimates `total_seq` by the padding rows,
which is safe (reserve ≥ consume) since execution re-derives the exact size
through the same helper and refuses on any shortfall.

**Over-reservation found: none.** The only sibling bypass — the staged-K/V and
capture-metadata slots (`:702,1396`) — is a genuinely different lifetime/geometry
from the scores and did not fall out of this change, so it is left raw and
tracked as the next candidate below.

#### Governed by #736: `GroupQueryAttention` QKV-projection staging

With the three quadratic score matrices governed (cuBLASLt/softmax #753, GQA `WS_SCORES`
#795, default-domain `Attention` #736), the largest remaining evidenced non-QMoE
workspace bypass — the **`GroupQueryAttention` packed QKV-projection staging** —
is now governed. When Q/K/V arrive **packed** (both key/value inputs absent), the
unfused prep path splits the interleaved `[B, S, (H + 2·Hkv)·D]` query tensor
into three device staging buffers before the BSH→BNSH transpose and cache append.
Those buffers cost
`align256(B·sq·num_heads·head_dim·elem) + 2·align256(B·sq·kv_num_heads·head_dim·elem)`,
with `elem = dtype.byte_size()` (f32=4, f16/bf16=2). They now share the GQA
session-persistent composite workspace with the #795 `WS_SCORES` region: the
executor reserves one slot per lifetime class and hands the kernel one view, and
the f32 *reference prefill* route needs both the staging and the score matrix
live at once, so they occupy disjoint regions of the same reservation. The
staging regions come first (offsets depend only on shape metadata, so planning
and execution agree exactly); the capacity-dependent score matrix is last and
unpadded, so its exact geometry extends into the reserved peak without perturbing
the staging offsets, and the composite total equals exactly the score bytes when
no staging is present (preserving the #795 accounting). Planning
(`workspace_requirement`) and execution (`execute_in_context` → the split
branch of `run`) size every region through the **same**
`gqa_workspace_layout`/`gqa_packed_staging_bytes`/`gqa_reference_scores_bytes`
helpers, and `gqa_carve` refuses a short view deterministically rather than
under-allocating. Growth, 429 refusal (`TierExhausted`/`CapacityUnavailable`,
#743 via `MappedGrowthGrant` #748) and the self-owned compatibility/opt-out
pooled fallback behave exactly as for `WS_SCORES`.

**Lifetime — session-persistent, verified against code, not the table.** The
staging buffers are reserved from the same `GqaWorkspace` slot allocator that
grows each slot to the largest geometry seen and **retains** it across
decode/prefill steps (`group_query_attention.rs:1191`), so — like `WS_SCORES` —
the composite is charged `WorkspaceLifetime::SessionPersistent`, a single class
(the audit table's "session-persistent growable scratch" is correct here; unlike
the default-domain `Attention` scores — whose lifetime is route-dependent and
needed both classes modelled — this lifetime is **not** route-dependent, so one
class models the truth).

**Over-reservation found (the #751 defect class).** Staging is materialized on
**exactly one** family of routes — a *packed* QKV tensor split on the unfused
prep path (`packed_qkv && !fuse_prep`). Two evidenced routes charge **zero** for
it:

- **Unpacked inputs** (Q/K/V arrive as three separate tensors) never split, so
  `want_staging` is false and the staging regions are zero-length. This is the
  primary "size from use" finding: the pre-#736 pooled allocator would grow
  `WS_PACKED_Q/K/V` on any path that reached `reserve`, but the separate-input
  route writes Q/K/V straight through and touches none of them.
- **fp16/bf16 fused decode** (`q_seq == 1` with an aliased device KV cache) fuses
  the prep into the decode kernel and never splits. Because that fusion is a
  runtime pointer comparison (`fuse_prep` aliases the present cache), it is
  **not** visible at planning time, so planning conservatively reserves staging
  for every packed dispatch; on fused decode the reserved region is tiny
  (`q_seq == 1`) and left untouched rather than corrupting. Every packed
  *prefill* genuinely splits, so this is a fallback-of-a-fallback idle, not the
  common case.

The requirement therefore reports `WorkspaceRequirement::NONE` when neither
staging nor the f32 reference scores are needed (e.g. an unpacked-input fp16/bf16
dispatch), charging the device authority nothing.

**Derived bytes.** At `B=1, num_heads=32, head_dim=128` (so `q_hidden=4096`),
`kv_num_heads=8` (`k_hidden=1024`), `sq=1024`: f32 packed prefill stages
16 MiB (Q) + 2·4 MiB (K,V) = **24 MiB**, plus the ~128 MiB f32 reference score
region when that route is taken; fp16/bf16 packed prefill halves the staging to
**12 MiB** and charges **0** scores; unpacked-input and fused-decode routes charge
**0** for staging.

#### Governed by #736: `GroupQueryAttention` BNSH transpose scratch

The `WS_Q_BNSH` and `WS_OUT_BNSH` roles now join the existing GQA prepared
composite. Planning and execution both call `gqa_transpose_scratch` and
`gqa_workspace_layout`; `gqa_carve` rejects a short prepared view instead of
falling back to an invisible allocation. Direct `Kernel::execute` remains the
compatibility/opt-out path and retains self-owned pooled slots.

**Route result — partial over-reservation, not a blanket decode `NONE`.**
`Sq==1` makes the BSH↔BNSH index transform an identity, and output already
writes directly to BSH, so `WS_OUT_BNSH` is genuinely needed only for
multi-token routes. Query has two additional roles beyond transpose:

- unpacked, non-RoPE `Sq==1` reads the input Q directly and now charges zero for
  both transpose regions (and reports `WorkspaceRequirement::NONE` when staging
  and scores are also absent);
- unpacked RoPE decode needs one writable Q copy, so its query bytes are
  genuine even though the transpose itself is an identity;
- packed decode must extract Q. Fused prep writes that extraction into the Q
  region; unfused prep consumes/rotates packed-Q staging in place. The layout
  overlays those mutually-exclusive `Sq==1` roles instead of summing them;
- every `Sq>1` route needs both Q BSH→BNSH and output BNSH→BSH buffers.

Seq-major BSNH changes only KV-cache physical strides; all attention consumers
still take Q/output in BNSH internally, so it removes neither transpose.

**Lifetime — session-persistent, verified from `GqaWorkspace`.** The old
`WS_Q_BNSH`/`WS_OUT_BNSH` slots grew to the largest geometry and were retained
by the kernel across calls. The governed replacement therefore stays in the
same `WorkspaceLifetime::SessionPersistent` class as the other GQA composite
regions; capture, success, error, and cancellation release remain owned by the
executor's prepared-workspace grant.

**Derived bytes (not measured).** For `B=1, H=32, head_dim=128, sq=1024`,
Q and output each cost 16 MiB f32 or 8 MiB fp16/bf16, so transpose scratch is
**32 MiB f32** or **16 MiB fp16/bf16**. At `sq=1`, unpacked non-RoPE costs
**0**; unpacked RoPE costs 16 KiB f32 or 8 KiB fp16/bf16 for Q only. These are
derived from `dtype.byte_size()` and the code formula, not allocator telemetry.

#### Default-domain `Attention` staged K/V result

`standard_attention.rs` `WS_STAGE_KEY` / `WS_STAGE_VALUE` are now regions of the
existing governed default-domain `Attention` composite. Dense aliased growth is
genuine use: `build_kv` changes the per-head stride from `past_seq` to
`total_seq`, so it must rebuild into disjoint key/value buffers before copying
back. Planning and execution size those regions through
`std_attention_workspace_layout`; a prepared-slot shortfall errors
deterministically rather than falling back to `alloc_raw`.

**Route result — genuine on dense alias, zero on fixed append.** The prior
allocator did not allocate these slots unnecessarily; `stage_key` /
`stage_value` were already runtime-conditional. The governance risk was
introducing a new unconditional reservation. The static classifier preserves
the split: mask-driven non-causal routes whose mask width equals the physical
past-cache capacity, no-past, and absent present-output routes add **zero**
staging bytes; dense in-op-cache routes reserve only present outputs that exist.
The composite itself is not `NONE`
because this kernel always materializes fp32 scores — “zero” here is the staged
K/V component, not the independently genuine score region.

**Lifetime — both classes, verified from use.** Dense `B=1, Sq=1` growth is
capture-eligible and previously retained `WS_STAGE_KEY` / `WS_STAGE_VALUE` in
`StdAttnWorkspace`, so its governed composite is
`SessionPersistent`. Multi-token or batched dense growth allocated owned
per-call buffers and freed them on success or error, so it is `StepScoped`.
Executor-owned prepared slots now preserve those same release boundaries,
including cancellation. Direct `execute` remains the compatibility/opt-out path
with self-owned scratch.

**Derived bytes (not measured).** Each staged region is
`B · Hkv · present_seq · head_dim · element_bytes`; both K and V are live
simultaneously. At `B=1, Hkv=8, present_seq=2048, head_dim=128`, staging is
**16 MiB f32** or **8 MiB fp16/bf16** total for K+V, plus at most 255 bytes of
alignment before each region. Fixed-capacity append is **0 staged bytes**.

#### Next slice (chosen from this table): `MatMulNBits` f32 dequantized weights

The next evidenced non-QMoE bypass is the general/grouped
`MatMulNBits` fallback at `matmul_nbits.rs:3986`: it allocates
`K · N · sizeof(f32)` bytes, dequantizes the packed weight, uses it for one
cuBLAS GEMM, synchronizes, and frees it. This is a model-dimension-sized
step-scoped allocation already adjacent to the #799 governed cuBLAS workspace
contract, and it is route-dependent: direct GEMV and tuned accuracy-4 tiled
routes return before the allocation. Derived examples are **64 MiB** at
`K=N=4096` and **172 MiB** at `K=4096, N=11008`.

### KV layout and residency

This is the single authoritative home for KV layout, VMM geometry, residency,
and the measurements behind the design. Investigation notes link here rather
than copying conclusions, following the anti-staleness rule established in
#781.

**Status, as of 2026-08-12:**

- **Implemented:** head-major BNSH remains the default. PR #782 landed the
  seq-major BSNH fused fp16 single-token decode append/read pair, and #792
  replaced its layout enum with a symbolic stride descriptor and static
  per-layout NVRTC specialization. Flash prefill now uses the same descriptor
  for cache preparation and reads, enabling full seq-major prefill + fp16
  decode generations when the fused-flash shape gate applies. Unsupported
  readers and writers still fail rather than silently mis-index. The engine KV
  *growth byte geometry* is now layout-faithful (bsnh-fixed-stride): under
  in-place VMM growth a seq-major buffer grows on its capacity-independent
  `kv_heads × head_dim` stride and moves **0** KV bytes, measured end to end on a
  real model (see "KV layout and residency" below). The BNSH binding *metadata*
  shape is retained deliberately for both layouts — the GQA node reads
  `present_capacity` from BNSH axis 2 regardless of the `kv_layout` attribute and
  `DeviceIoBinding` requires matching axis order (#801) — so seq-major lives in
  the byte geometry, not a permuted shape. Growth invalidation is now
  **conditional** (#811): the engine no longer invalidates the captured graph on
  every KV bucket growth. Seq-major fixed-stride growth **keeps** the captured
  graph — device pointers and physical shapes are unchanged, batch-0 addressing
  is capacity-independent, and the mask is fully committed — so its
  growth-attributable invalidations fall **3 → 0**. Head-major still invalidates,
  correctly, because it re-strides every head stripe and moves 688,576 bytes on
  growth. Both are proven by the process-isolated parity test
  (`mobius_seqmajor_growth_parity_native_cuda.rs`), including a negative oracle
  that fails if a graph is kept across a growth that genuinely moved bytes.
- **Measured, not implemented:** token-major across all layers. Its residency
  floor and 192 KiB-stride read cost were measured in #787, but no production
  kernel or binding layout uses it.
- **Proposed, in progress:** make layout selection a per-EP, per-platform
  capability (#783). Binding views, layout negotiation, prefix multi-map,
  staggering, and commit-ahead policy described below remain design intent,
  not present-tense capabilities.

#### Governing rule: layout controls residency

`cuMemMap` maps a whole granule-aligned **window** of virtual address space onto
a whole physical granule. Partial mapping does not exist:

```
VA: |<------ granule ------>|<------ granule ------>|<------ granule ------>|
       window 0                 window 1                 window 2
       mapped or not            mapped or not            mapped or not

committed bytes = granule × (number of windows containing at least one live byte)
```

The allocator cannot compact live bytes that the tensor layout scattered across
VA windows. This is the same unsurprising behavior as a sparse file: writing one
byte at offsets 0, 1 MiB, and 2 MiB can consume three filesystem blocks for
three live bytes. Nothing is malfunctioning; the placement selected three
allocation units.

In the diagrams below, `X` is live KV, `.` is reserved but not live, and each
bracketed span is one physical-mapping window.

**Head-major BNSH scatters one live prefix per head stripe:**

```
one layer-side buffer, four heads shown:

 head 0              head 1              head 2              head 3
|X.................|X.................|X.................|X.................|
[==== window 0 ====][==== window 1 ====][==== window 2 ====][==== window 3 ====]
      COMMIT               COMMIT               COMMIT               COMMIT

Four tiny live fragments open four complete physical windows.
```

Each head owns its full `max_seq × head_dim` stripe. Across the model, the
near-empty floor is therefore `layers × 2 × kv_heads` windows — **but only when
the per-head stride is a fixed full context.** The engine grows a packed bucket
instead, so this figure does not describe its head-major path; see the floor
table below and #841.

**Seq-major BSNH is dense within each buffer, but K and V remain separate for
every layer:**

```
one layer-side buffer:

|XXXXXXXX........................................................|
[==== window 0 ====][==== window 1 ====][==== window 2 ====]
      COMMIT              unmapped              unmapped

all layer-side buffers:

layer 0 K: [X...][ ][ ]  COMMIT
layer 0 V: [X...][ ][ ]  COMMIT
layer 1 K: [X...][ ][ ]  COMMIT
...
layer 47 V:[X...][ ][ ]  COMMIT        (96 independent buffers on qwen14b)
```

The live prefix is dense, but every independent reservation has its own window
zero. The floor is `layers × 2` windows.

**Token-major across all layers makes the complete sequence one dense run:**

```
one reservation, with every layer's K and V interleaved by token:

| token 0: all layers | token 1: all layers | token 2 ...               |
|XXXXXXXXXXXXXXXXXXXXXX..................................................|
[========== window 0 ==========][========== window 1 ==========]
             COMMIT                           unmapped
```

The per-layer bindings become views into that reservation. The floor is one
window per sequence. This was measured, but that binding model is not built
(#787).

**A paged-attention block is fully allocated regardless of its internal
layout:**

```
pre-committed block pool:
 [ blk 0 ][ blk 1 ][ blk 2 ][ blk 3 ] ...
     ^        ^                 ^
   seq A    seq B             seq A       (selected through a block table)

inside any allocated block, the same bytes are occupied:
 BNHS [head][dim][token]   BNSH [head][token][dim]   BSNH [token][head][dim]
```

Paging therefore decouples physical residency from internal layout: layout is a
compute-side choice because the allocation unit is already fully used. Flat VA
plus VMM couples them: a window is only as full as the layout makes it (#783).

#### Measured floor progression

For qwen14b (`48` layers, K+V, `8` KV heads, head dimension `128`, fp16) on the
measured 2 MiB CUDA granule:

| Layout | Floor unit | Near-empty floor | Evidence/status |
|---|---:|---:|---|
| BNSH head-major, **fixed full-context stride** | `layers × 2 × kv_heads = 768` | ~1.5 GiB | Geometry measured in #772/#776/#787 — but **the engine never instantiates this stride**; see below |
| BNSH head-major, **as the engine actually runs it** | `layers × 2 = 96` | ~192 MiB | **Measured on qwen14b** (#841): head-major grows a *packed* bucket, so it already sits on the dense floor |
| BSNH seq-major | `layers × 2 = 96` | ~192 MiB | Driver-level residency (`vmm_kv_layout_residency_gpu`); **byte-identical to head-major end to end** (#841) |
| token-major across all layers | `1` per sequence | ~2 MiB | **768× measured reduction**, #787; not implemented |

> **The 768-granule head-major figure is the wrong baseline for the engine, and
> the `kv_heads×` ("8×") saving seq-major was pursued for does not exist on the
> path the engine actually runs.** Measured end to end on qwen14b in #841, with
> on-demand commit *active* (`growth_events ≥ 1`, i.e. not the pinned-knob
> artifact of #834): head-major and seq-major commit **byte-identical** physical
> KV (402,653,184 B at both bucket 512 and 1024), with byte-identical tokens.
>
> The mechanism is in `native_decode/cuda.rs`: head-major sets
> `new_shape[2] = new_capacity` on growth, so its per-head stride is *the current
> bucket*, not a fixed full context. It therefore re-packs **dense** and lands on
> the same `layers × 2` granules as seq-major. The 768-granule floor is a property
> of a *fixed full-context-stride* head-major layout — each head stripe
> `max_len × head_dim × elem` apart, so a short prefix scatters one granule per
> head — and the engine deliberately never builds that. Head-major runs at
> **0.25× of the 768 figure**, not 4× above the seq-major floor.
>
> **Seq-major's real, measured advantage is growth cost, not committed bytes:**
> on the 512→1024 step head-major moved `kv_bytes_moved = 100,667,392 B` and
> invalidated its captured graph, while seq-major moved **0 bytes** and kept the
> capture (`growth_keeps`). That is what the layout chain (#782/#792/#794/#797/
> #801/#812/#827) actually bought, and it is worth having — it is simply not a
> residency saving.
>
> **Lesson.** The `layers × 2 × kv_heads` floor was derived from layout geometry
> and then compared against the engine without first checking which stride the
> engine builds. `cuda.rs` had said "head-major grows a *packed* bucket whose
> per-head stride is `new_capacity` (the bucket, not a fixed full context)" since
> #827 — the arithmetic was right, the baseline was not. Before quoting a floor,
> confirm the code instantiates the geometry that floor assumes.

> **These floors are properties of the layout geometry, not of what the runtime
> currently commits on the end-to-end engine path.** Measured in #794 on both
> qwen2.5-0.5b and qwen14b, head-major and seq-major commit **identical**
> physical bytes (100,663,296 B and 402,653,184 B respectively), because the
> native CUDA bindings allocated bucket-sized packed shapes and committed flat
> bucket ranges without consuming the KV layout metadata — so seq-major changed
> **kernel indexing only**, not reservation or commit geometry. #787 reached the
> same conclusion from the other direction: the read path is free, and the cost
> sits on the binding layer.
>
> **Update (kv-binding-views).** The layout-aware commit *geometry* is now built
> and measured directly at the driver level. A `KvCommitLayout`-driven commit
> path (`crates/onnx-genai-engine/src/native_decode/kv_commit.rs`, unit-tested)
> computes, per binding, the live-prefix commit ranges the layout implies on a
> **fixed full-context stride**: seq-major is one dense run
> `0..ceil(live_bytes/granule)`; head-major stays one live fragment per head
> stripe. The GPU test `vmm_kv_layout_residency_gpu` (in `onnx-runtime-cuda-memory`)
> maps those ranges on the real 2 MiB granule and confirms, deterministically:
>
> | Model | Per-binding head-major | Per-binding seq-major | Ratio | Model-wide head-major | Model-wide seq-major |
> |---|---:|---:|---:|---:|---:|
> | qwen2.5-0.5b | 4 MiB (2 granules) | 2 MiB (1 granule) | **2× = kv_heads** | 192 MiB (96 granules) | 96 MiB (48 granules) |
> | qwen14b | 16 MiB (8 granules) | 2 MiB (1 granule) | **8× = kv_heads** | 1536 MiB (768 granules) | 192 MiB (96 granules) |
>
> **This ratio is real but does not transfer to the engine.** It is measured on a
> *fixed full-context stride*, as the paragraph above states. The engine's
> head-major path grows a **packed** bucket instead (`new_shape[2] =
> new_capacity`), so end to end the two layouts commit byte-identical physical KV
> (#841). See the floor table earlier in this section.
>
> The same test also grows a seq-major fixed-stride binding **under a captured
> replay** (granule 0 → 3 at a stable VA) and observes **0 re-captures** — the
> stable-stride win #782 could not demonstrate end to end, shown here on hardware.
>
> **Update (bsnh-fixed-stride).** The engine growth *byte geometry* is now
> layout-faithful, and a real seq-major generation runs end to end. Two findings
> refine the earlier "structural gap" note precisely:
>
> 1. **The KV binding metadata shape must stay BNSH for both layouts.** The CUDA
>    GQA node validates `past_key`/`past_value` as `[batch, kv_heads, seq,
>    head_dim]` and reads `present_capacity` from axis 2 *regardless of the
>    `kv_layout` attribute* (only the kernel's stride arithmetic re-specializes),
>    and `DeviceIoBinding` requires the logical and physical shapes to share axis
>    order. So `persistent_state_shapes` is *correctly* BNSH for seq-major too —
>    a permuted binding shape cannot express seq-major. Seq-major is realized in
>    the **growth/commit byte geometry** (`kv_growth_byte_layout`,
>    `apply_vmm_growth`, `build_grown_buffers`), which now maps the BNSH shape to
>    its BSNH byte layout `[batch, capacity, kv_heads, head_dim]` (grow axis 1)
>    and drives the copy/zero primitives over that. Head-major is byte-identical
>    to before (grow axis 2, one stripe per head).
>
> 2. **The "0 bytes moved on growth" fixed-stride property holds only on the
>    in-place VMM growth path**, not on the default bucket-*reallocation* path. A
>    reallocation fills a fresh buffer, so it copies the live prefix either way;
>    seq-major's win there is one contiguous copy instead of `kv_heads` stripes,
>    not a smaller byte count. On the VMM arena (`commits_on_demand`,
>    growth maps granules onto the same base VA) the capacity-independent
>    `kv_heads × head_dim` per-token stride keeps the prefix in place.
>
> **Measured end to end** on `qwen2.5-0.5b-q4_0-mobius` (stock BNSH export vs a
> copy whose 24 GQA nodes carry `kv_layout=1`), forcing growth with
> `ONNX_GENAI_KV_MIN_BUCKET=8` and generating 48 greedy tokens (3 growth events,
> 8→16→32→64), test
> `crates/onnx-genai-engine/tests/mobius_seqmajor_growth_parity_native_cuda.rs`:
>
> | Growth path | Capture | Tokens | Physical committed bytes (head = seq) | d2d KV copy bytes head | d2d KV copy bytes seq |
> |---|---|---|---:|---:|---:|
> | in-place VMM (default since #798) | OFF | byte-identical | 100,663,296 | 688,576 | **0** |
> | in-place VMM (default since #798) | ON | byte-identical | 100,663,296 | 688,576 | **0** |
> | legacy realloc (`ONNX_GENAI_LEGACY_ALLOCATOR=1`) | OFF | byte-identical | 786,432 | 688,576 | 688,576 |
>
> The capture-ON default-VMM row was measured with **every layout/configuration
> in its own process**, interleaving head-major then seq-major in the same
> session. Since #811 made growth invalidation **conditional**, the two layouts
> no longer share a row:
>
> | Layout | Growth events | Captures | Replays | Invalidations | Growth keeps |
> |---|---:|---:|---:|---:|---:|
> | head-major | 3 | 4 | 39 | 4 | 0 |
> | seq-major | 3 | 1 | 45 | 1 | 3 |
>
> A same-generation, no-growth control (`min_bucket=64`) measured `1 capture,
> 45 replays, 1 invalidation` for each layout. Head-major's three bucket growths
> therefore add exactly three invalidations and three captures (it moves 688,576
> bytes per growth and must re-capture). Seq-major's forced-growth accounting now
> collapses **onto that no-growth control** — `1 capture, 45 replays, 1
> invalidation` — because #811 keeps the captured graph across every growth and
> records one `growth_keep` per growth (3 total). This is attributable in code as
> well as by counter delta: after `apply_vmm_growth`,
> `DecodeCudaState::ensure_capacity` compares a `binding_growth_signature`
> (device pointer + physical shape per binding) before and after the commit; on
> the seq-major fixed-stride path the signature is unchanged, so it calls
> `record_growth_decision(true, …)` with the named reason ("seq-major fixed
> full-context stride: device pointers and physical shapes unchanged, batch-0
> addressing capacity-independent, mask fully committed") and **keeps** the graph;
> head-major (and any signature change) invalidates. #797's driver-level `0
> re-captures` result is thus now **demonstrated end to end** through the engine's
> bucket-growth path. A negative oracle in the same test fails if a graph is ever
> kept across a growth that genuinely moved bytes.
>
> The 48-token stream is byte-identical head-major vs seq-major in every row —
> the first real seq-major generation that exercises *growth*. (#794's 32-token
> run never crossed the 256-token bucket, so it validated kernel indexing only.)
> Since #798 made managed no-spill VMM the default, the **default** growth path is
> in-place VMM, so seq-major now grows moving **0 KV bytes by default**; the
> legacy reallocation allocator (which copies the live prefix to a fresh buffer
> either way) is reachable only via the #755 opt-out. One residency caveat
> remains orthogonal to this shape/stride change:
>
> * **The dense-prefix commit is now wired into the live seq-major path
>   (dense-prefix-commit).** `DecodeCudaState::seq_major_kv_commit_requests`
>   consumes `kv_commit.rs::live_prefix_ranges` directly instead of duplicating
>   the byte arithmetic, so the engine's committed seq-major geometry and the
>   driver-level residency measurement (`vmm_kv_layout_residency_gpu`) are
>   single-sourced and cannot drift. Head-major stays byte-identical on its flat
>   bucket commit (`vmm_growth_requests`): on a *growing packed bucket* its
>   per-head stride is the bucket, so the `kv_heads` live-prefix fragments tile
>   the same contiguous `[0, bucket_bytes)` run — head-major's dense ranges
>   **equal** its bucket ranges, and it is left alone.
> * **Committed physical bytes remain equal head vs seq on this harness**
>   (measured `dense-prefix-commit`, process-isolated, all four vmm-inplace
>   configurations: 100,663,296 both; 786,432 both under legacy realloc), and
>   this is now understood to be the **granule floor, not an un-wired commit**.
>   On qwen2.5-0.5b (`kv_heads = 2`, `head_dim = 64`, fp16, hard-max context
>   512) a *single binding's entire reservation* is `512 × 2 × 64 × 2 =
>   131,072 B = 128 KiB`, far below the 2 MiB granule, so **both** layouts pin
>   at exactly one granule per binding — `48 bindings × 2 MiB = 100,663,296 B`,
>   which **is** the `layers × 2 = 48`-granule floor. Seq-major already sits on
>   that floor; head-major coincides because its 64-token bucket is also
>   sub-granule. The `kv_heads×` separation only materializes once a single
>   head's live stripe crosses a granule — `capacity × head_dim × elem ≥ 2 MiB`,
>   i.e. ≈8,192 tokens at head_dim 128/fp16 (the measured head-major crossover,
>   #776) — which a 512-max, 48-token run never approaches. So the dense-prefix
>   commit is correct and floor-faithful, but the driver-measured `kv_heads×`
>   residency win (`vmm_kv_layout_residency_gpu`, qwen14b at 32,768-token stride)
>   is **not** reproducible end-to-end on the qwen2.5-0.5b harness: its geometry
>   never leaves a single granule. Demonstrating it end-to-end needs a model/
>   context whose per-head stripe exceeds a granule (large `head_dim`/context),
>   not a change to this commit path.
> * **The qwen14b end-to-end measurement is now in (`qwen14b-floor`), and it
>   is a precise negative result** — the model #827 identified as the *only* one
>   whose per-head stripe reaches the granule (`8192 × 128 × 2 = 2 MiB` exactly,
>   at full context). Test
>   `crates/onnx-genai-engine/tests/qwen14b_kv_floor_sweep_native_cuda.rs` sweeps
>   the reserved KV capacity across the 2 MiB-per-stripe threshold
>   (`ONNX_GENAI_KV_MIN_BUCKET ∈ {1024, 2048, 4096, 8192}`), in-place VMM,
>   head-major vs a `kv_layout=1` copy, process-isolated, same session. Measured
>   committed **physical** KV bytes:
>
>   | Reserved capacity | Head-major committed | Seq-major committed | Ratio | Tokens |
>   |---:|---:|---:|---:|:--|
>   | 1024 | 402,653,184 B (192 gr) | 402,653,184 B (192 gr) | 1.00× | byte-identical |
>   | 2048 | 603,979,776 B (288 gr) | 603,979,776 B (288 gr) | 1.00× | byte-identical |
>   | 4096 | 1,006,632,960 B (480 gr) | 1,006,632,960 B (480 gr) | 1.00× | byte-identical |
>   | 8192 | 1,811,939,328 B (864 gr) | 1,811,939,328 B (864 gr) | 1.00× | byte-identical |
>
>   The `kv_heads×` floor **does not separate at equal committed length**: both
>   layouts commit byte-identically, ramping together.
>
>   **The mechanism is a property of this harness, not of the engine — and the
>   original write-up of this table got that wrong.** The sweep sets
>   `ONNX_GENAI_KV_MIN_BUCKET = capacity` at every point, and
>   `onnx_genai_kv::kv_capacity_bucket(len, hard_max)` is
>   `len.next_power_of_two().max(min_bucket).min(hard_max)`. Pinning
>   `min_bucket == capacity` *forces* `initial_bucket_len == capacity`, hence
>   `committed_len == capacity`. Concluding from that same number that "the engine
>   commits the full KV bucket eagerly" is circular: the knob produced the
>   observation. Re-running the identical child at the engine's **default**
>   `ONNX_GENAI_KV_MIN_BUCKET=256` yields, for seq-major, `committed_len = 256`
>   with `max_len = 8192` — a live-prefix commit far short of the bucket. **The
>   engine does commit on demand.**
>
>   Seq-major's fixed full-context stride is confirmed active (`max_len == 8192` at
>   every capacity vs head-major's `max_len == capacity`) and the token streams
>   match, so the seq-major kernel and layout resolution are correct; a fixed
>   stride makes *growth* free (#797's 0 bytes moved) and keeps the captured graph
>   (#811/#812). The head-major committed count is close to the predicted
>   `layers × 2 × kv_heads = 768` granules at full context (measured 864, the extra
>   ~96 being non-granule-aligned reservation bases spanning one extra granule per
>   binding); seq-major sits on the *same* number only because this harness pinned
>   it to the same committed length.
>
>   **Separation requires two conditions at once, and every measurement so far has
>   violated one of them:**
>   1. head-major capacity large enough that its per-head stripe reaches a granule
>      (`capacity × head_dim × 2 ≥ 2 MiB`, i.e. capacity ≈ 8192), **and**
>   2. the seq-major committed dense prefix left free to stay small — i.e.
>      `ONNX_GENAI_KV_MIN_BUCKET` *not* pinned to the capacity.
>
>   The sweep above violates (2) by construction. At the default bucket 256 both
>   layouts commit 192 granules because (1) is violated instead — a 256-token head
>   stripe is 64 KiB, sub-granule. The regime where the 8× can appear is small
>   bucket *and* long live prefix, and is measured separately. The test asserts
>   the equality as a #812-style guard, with its `committed_len` assertions
>   documented as *harness preconditions* rather than engine findings: if seq-major
>   ever commits less, the guard fires and this table must be updated — that would
>   be the win.
>
>   **Lesson (the third time this document has had to be corrected):** before
>   attributing a measured number to the system, check that no knob you set is
>   itself producing that number. See the "instrument itself" failure mode below.
> * **A fourth place the layout lives — the engine-side non-kernel KV
>   consumers — is now gated (#812, `seqmajor-physical-shape`).** Beyond kernel
>   indexing, commit geometry, and growth byte geometry, the device
>   present-KV host mirror (`DecodeCudaState::read_present_kv`) and the paged
>   prefix-reuse seed (`DecodeCudaState::seed_prefix`) stride the padded buffer
>   with hard-coded head-major (BNSH) arithmetic
>   (`capacity_head_stride = physical_shape[2] × head_dim × elem`, per-head
>   fragments). Under a seq-major (BSNH) physical buffer those offsets address
>   the wrong bytes — heads are interleaved per token, not laid out as capacity
>   stripes — so a host mirror or a shared-prefix seed would silently return or
>   write mis-indexed KV. Both now **error under seq-major** rather than
>   mis-mapping, matching the kernel-level "unsupported readers/writers fail
>   rather than silently mis-index" gate. This makes the working seq-major
>   surface a precise **condition**: seq-major is supported on the pure decode
>   path where our own GQA kernel is the sole consumer of the device KV; the
>   moment a `present_*`-reading consumer (host mirror / paged prefix reuse) is
>   engaged, the runtime refuses. Prefix sharing (#777/#809) therefore does not
>   > yet "fall out" for free under seq-major: its device seed is a head-major
>   consumer, so realizing it under seq-major requires teaching that seed the
>   BSNH byte geometry. The dense-prefix commit above does **not** address this
>   (it changes only the commit range geometry, not the seed/host-mirror stride
>   arithmetic), so the seq-major refusal on `present_*`-reading consumers still
>   stands and the BSNH seed remains a separate follow-on.
>
> Wall-clock is intentionally not reported: deterministic counters answer the
> invalidation question, while this shared box has shown large timing variance.

The small-model measurement makes the waste concrete: qwen2.5-0.5b committed
**96 head stripes × 2 MiB = 192 MiB to hold about 12 KiB** of live KV (#772).
The token-major probe repeated the comparison on qwen14b: the identical
196,608-byte one-token payload committed **1,536 MiB head-major versus 2 MiB
token-major**, the measured 768× reduction (#787).

This also preserves an important historical correction. The earlier
"tokens per granule" model was **wrong for head-major** and was publicly
retracted in #776: independently strided heads cannot pool their sub-granule
live bytes. The same model is **exactly right for token-major**, where all KV for
a token is contiguous in one reservation (#787). The granule, model, and VMM
are unchanged; only layout changes. That is the clearest demonstration that
layout is the governing variable.

#### Crossover against bucket growth

The crossover is the context length below which a fixed full-context stride
commits more physical memory than growing a packed bucket. For head-major:

```
crossover_head_major = granule / (head_dim × sizeof(dtype))
```

`layers` and `kv_heads` cancel, so this crossover is **model-size independent**.
Hardware probes spanning a 480× model-size range measured about **8,192 tokens**
at head dimension 128/fp16 and **16,384 tokens** at head dimension 64/fp16
(#776).

Seq-major changes the unit:

```
crossover_seq_major = granule / (kv_heads × head_dim × sizeof(dtype))
```

It is no longer model-independent: it scales with `kv_heads`. With the measured
2 MiB granule it is **1,024 tokens on qwen14b** and **8,192 on
qwen2.5-0.5b** (#778). Token-major has **no crossover**: packed growth and the
fixed flat view occupy the same dense byte stream, rounded once per sequence
(#787).

A live-length-bounded read leaves the reserved tail physically uncommitted,
including under captured graph replay; reading one byte into an uncommitted
tail faults. Thus reservation alone does not force commitment (#772). Layout
decides which windows the bounded live prefix touches, while an over-broad read
can additionally force the tail.

#### Granularity is the coupling, and it is platform-specific

On the development GPU,
`CU_MEM_ALLOC_GRANULARITY_MINIMUM == CU_MEM_ALLOC_GRANULARITY_RECOMMENDED ==
2 MiB`; no finer device granule is available (#776). If the granule were one
byte, layout would be irrelevant to residency. On this CUDA device, the floor
must therefore be fixed by layout rather than by tuning the allocator.

Reported minimum mapping units span roughly 500× across relevant APIs (#783):

| Platform/API | Typical minimum unit | Consequence |
|---|---:|---|
| CUDA VMM | ~2 MiB, measured here | Layout severity described above |
| HIP VMM | commonly ~2 MiB; must be queried | Re-derive for #731; do not inherit CUDA's answer |
| Level Zero / Intel device-local | ~64 KiB | Much smaller layout penalty |
| Vulkan sparse buffers | ~64 KiB | Much smaller layout penalty |
| CPU `mmap` | 4 KiB | Usually negligible |
| Metal / Apple Silicon | no direct equivalent; unified-memory regime | Re-derive residency semantics (#608) |

At 64 KiB, the head-major head-dimension-128/fp16 crossover is about **256
tokens**, so realistic contexts generally exceed it (#783). Intel's reported
BNHS preference is therefore coherent with Level Zero's much finer pages: a
layout that is severe on this CUDA device can be reasonable on Intel.

**Design intent:** granularity must be queried as a device property and feed
memory-strategy inference (#735), not be hardcoded. Layout follows from
`(platform granularity, EP capability, model geometry)`. HIP support (#731)
must measure and re-derive rather than copy the CUDA choice.

#### Read and remap costs

**Measured read cost is not the obstacle.** Seq-major/head-major decode-read
ratios were **0.80-1.02 (within 2%)** for sequence lengths 512 through 32K
(#778). The token-major probe then held bytes and occupancy constant while
raising the token stride to 192 KiB: at a 6 GiB working set the bandwidth ratio
was **1.000**, about **207 GB/s (~80% of peak)** (#787). On this device the reads
are DRAM-bandwidth-bound independently of stride; 2 MiB-backed device memory
keeps the 192 KiB stride within TLB reach.

**Measured remap cost is a burst, not a per-token tax.** A granule supplies
about 8,192 tokens of headroom per head-major stripe or 1,024 per seq-major
buffer on qwen14b. Amortizing remaps across those tokens yields about 0.1% of a
step, but hides the user-visible event: all aligned buffers cross together on
one token. The measured qwen14b boundary burst was **49.5 ms head-major versus
4.5 ms seq-major** (#778).

Lockstep is an alignment artifact, not an inherent VMM requirement.
**Proposed, not built:** stagger buffer phases or commit ahead of the write
frontier. Commit-ahead is graph-safe because VMM preserves the virtual address;
bucket growth changes the address/stride and forces graph re-capture (#778).

#### Paged attention is the alternative architecture

Paged attention avoids layout-dependent residency by making every kernel follow
a block table. Its per-sequence allocation quantum is not merely one small
per-layer block: a vLLM-style 16-token growth step needs a block in every layer.
For qwen14b:

```
196,608 bytes/token × 16 tokens = 3 MiB per sequence
```

The equivalent VMM calculation is:

| Model | `granule / KV bytes per token` | 16-token paged quantum | Token-major VMM quantum |
|---|---:|---:|---:|
| qwen14b | 10.67 tokens | ~3 MiB | 2 MiB |
| qwen2.5-0.5b | 170.67 tokens | ~0.19 MiB | 2 MiB |

These arithmetic comparisons were verified in #787. Token-major plus VMM
matches or slightly beats the paged quantum for qwen14b without adding a block
table to every kernel, but is honestly coarser on the small model. It also keeps
physical memory returnable. The compared vLLM policy pre-commits a pool (about
90% of VRAM by default) for the process lifetime rather than returning unused
capacity to the system (#783).

#### Quantization is a split result

Because VMM's quantum is byte-denominated, token-major density automatically
scales with quantization on qwen14b: **10.7, 21.3, and 42.7 tokens per granule**
for fp16, fp8, and int4, with no tuning (#787). However, the per-sequence
**byte** floor stays 2 MiB at every dtype, while the waste in a token-denominated
16-token paged design shrinks with bytes per token. Under aggressive
quantization, paging can therefore have the smaller partial-allocation waste.

The durable design conclusion is narrower:

- Head-major makes KV quantization and residency **antagonistic**: halving bytes
  per token doubles the crossover in tokens (#776/#787).
- Token-major makes them **independent**: there is no crossover; the one-window
  floor remains one window at any dtype (#787).

#### Prefix sharing is the concurrency-scaled prize

The floor is a constant that amortizes with context length. Shared-prefix
savings scale with concurrent requests, the axis multi-request serving in #750
cares about.

**Shareability is arithmetic, not a layout (#777).** Sharing maps whole
granules, so a prefix is shareable exactly when each contiguous fragment is at
least one granule:

```
fragment_bytes = prefix_len × (contiguous bytes per fragment in that layout)
shareable      = fragment_bytes ≥ granule
multi_map_ops  = fragments × floor(fragment_bytes / granule)
```

Layout sets `fragment_bytes` (and the cost) but **not** the possibility. The two
genuine requirements are a **VMM-backed** KV buffer and `fragment_bytes ≥
granule` on the platform, with the granule **queried** from the driver rather
than assumed (#822). This is a tested predicate,
`onnx_runtime_memory_governor::shareability::evaluate_prefix_shareability`, that
replaces any "is this seq-major" check; a KV path refuses with a reason when the
arithmetic says a configuration is not shareable rather than making N private
copies. Layout only sets fragment size and cost:

- Head-major: a prefix is `layers × 2 × kv_heads` scattered fragments, each
  `head_dim × dtype` per token. On qwen14b that is *not* shareable at a 2 MiB
  granule below an **8,192-token** prefix (`granule / (head_dim × dtype)`), but
  *is* shareable at or above it, and shareable at any realistic prefix on a
  finer-granule EP (~64 KiB Level Zero/Vulkan, 4 KiB CPU `mmap`).
- Seq-major: `layers × 2` contiguous layer-side ranges (`kv_heads × head_dim`
  per token) — shareable at 2 MiB from a ~2,048-token prefix on qwen14b, at
  `floor` = 1 granule per fragment, i.e. 96 multi-map ops.
- Token-major: **one contiguous range covering every layer** — shareable at the
  smallest prefix, one physical-handle multi-map per sequence (cheapest cost).

The full shareability grid across layout × granule × prefix-length for both
qwen14b and qwen2.5-0.5b, and the derivation, live in
[`PREFIX_SHARE_INVESTIGATION.md`](PREFIX_SHARE_INVESTIGATION.md). At this
device's measured 2 MiB granule (#776), token-major remains the cheapest and
seq-major the practical middle, but "head-major cannot share" is only true
*below the 8,192-token threshold at 2 MiB* — corrected from the earlier absolute
phrasing.

For a 2,000-token shared prompt and eight concurrent qwen14b requests, avoiding
the seven duplicate copies saves about **2.56 GiB** (#777/#787). This uses the
multi-map primitive proven in #727, but detection, lifetime, read-only/COW
enforcement, and 1:N handle bookkeeping are **not yet implemented**.

The #777 isolating GPU probe validates N-way multi-map, charge-once accounting,
dummy-page composition, and the measured copy-on-write boundary cost. Its
production-shaped kernel-store probe clarifies the protection contract: writing
a `PROT_READ` alias is a fail-stop CUDA illegal-address error, not a recoverable
kernel fault. Measured answers are in
[`PREFIX_SHARE_INVESTIGATION.md`](PREFIX_SHARE_INVESTIGATION.md).

**First production consumer landed (#777).** A pooled CUDA allocator exposes
`create_shared_prefix`/`commit_shared_prefix` through the optional
`SharedMapping` capability; pool-less allocators report `None`. The
**seq-major** fused fp16 GQA GPU parity test
(`crates/onnx-runtime-ep-cuda/tests/gqa_shared_prefix_parity_gpu.rs`) drives the
real kernel over shared-prefix VMM KV and proves two sharing requests plus one
private-fallback request, each decoded for two interleaved steps, produce
**byte-identical** output to independent GPU caches and the CPU reference.
Measured at KV_HEADS=8, HEAD_DIM=128, f16, 1024-token prefix + 1024-token private
tail per sequence: independent = 12 granules (25,165,824 B), shared-plus-fallback
= 10 granules (20,971,520 B); the prefix is
charged **once** (`incremental_owned_bytes_for_shared_prefix` = 0) and the second
sharer's admission is **only its private bytes** (4,194,304 B = its two private
tails), so sharing removes `(C−1)×(K_prefix+V_prefix)` = 2 granules.
`commit_shared_prefix_pair` makes K/V admission all-or-private: when the V map
is rejected, it decommits the successful K map before permitting private
fallback. A rollback failure is explicitly non-fallbackable.

**What remains structural.** The *engine generation loop* cannot yet call this
seam automatically: `persistent_state_shapes` in
`native_decode/cuda.rs` builds a hard-coded BNSH physical KV shape and no model
declares a seq-major end-to-end fixed-stride physical shape (#794 showed
seq-major changed only kernel indexing, not commit geometry). A BNSH/seq-major
fixed-stride physical-shape build is therefore the prerequisite for auto engine
use. Hash-based automatic detection, token-major (one multi-map per sequence),
and copy-on-write at divergence remain the later increments named below. The
delivered consumer is explicit (a caller declares the shared prefix) and is
restricted to prefixes that are read-only for the sharers' lifetime.
This test and transaction API prove the allocator/governor seam; the live server
request path does not yet consume physical shared-prefix metadata.

#### Layout belongs to the KV owner

Layout is a per-EP, per-platform capability, not a global constant (#783).
ONNX Runtime GQA is BNSH-only on every dispatch path:
`group_query_attention_helper.h` hardcodes
`past_kv_format = Q_K_V_BNSH`. The native backend may use seq-major while ORT
remains BNSH because each backend owns its KV buffers and neither reads the
other's bytes (#522, #726).

A per-step transpose bridge is disqualified: decode reads the complete live KV
every step, so a bridge adds a second full KV pass on the hot path (#783). For
heterogeneous multi-EP placement (#603), the design rule is therefore:
**the owner of the KV buffer chooses the layout; another EP must accept that
layout or not participate in that KV.** The proposed stride descriptor and
capability negotiation are tracked in #783. The fixed-stride/dummy-tail work in
#759 remains complementary fault-safety machinery; it cannot repair residency
that a layout has already scattered.

**Weight offload and CUDA graph capture no longer force each other off on the
managed no-spill path (#716).** The legacy pager's alloc/copy/free operations are
capture-illegal because each page-in returns a different device pointer and a
captured graph bakes pointers into its recorded nodes, so on that path enabling
offload still disables capture (see the module docs in
`crates/onnx-genai-engine/src/native_decode/cuda.rs`). **#716** removes the
mutual exclusion for the managed no-spill authority path: each retained weight
`key` is served from a **reserved-once device virtual address** whose physical
granules are committed on page-in and decommitted on eviction under the same VA
(mechanism proven survivable by #727; isolated end-to-end for a captured read
that tracks repaged granules in
`crates/onnx-runtime-cuda-memory/tests/vmm_stable_va_weight_slot_gpu.rs`, and at
the residency level in `weight_paging.rs`'s
`vmm_retained_weight_key_keeps_a_stable_virtual_address_across_repage`). Physical
granules still come from the #740 authority-scoped pool through `carve()`
suballocation and are charged once on the global `0→1 / 1→0` granule-ref
attribution — no second allocator, no per-weight reservation (the mistake that
made #733 net-negative). The addressing change is strictly underneath #723's
`StableResident` policy, which is unchanged. Gating: capture is kept ON under
offload only when `weight_offload_enabled && managed_no_spill` (the explicit
byte `--vram-limit` authority that installs the VMM arena + physical pool); the
pointer-unstable `alloc_raw`/`free_raw` compatibility path keeps the old
capture-off exclusion. This unblocks the capture-fragmentation wins that #708 and
#728 landed — those took 35B-A3B decode from **154 to 34** graph segments — for
large models that need offload, and was the hard prerequisite for #755 (managed
no-spill VMM as the default with automatic weight streaming), which has since
landed: managed no-spill is now the native CUDA default and over-budget loads
auto-enable streaming. Ordering rule the
safety relies on, enforced in code rather than by comment: page-ins (and thus the
eviction-driven `decommit` of any stable slot) run entirely under the residency
mutex, whole-step capture is capture-once/replay-many with no page-ins during
replay, and the engine additionally declines capture when a step reports a
bypass/eviction — so no `decommit` of a baked VA can occur while a replay is in
flight (the case #727 explicitly did not prove safe).

**Sequential weight prefetch does not work and was deleted (#715, #718).** It was
implemented, measured to produce no usable compute/transfer overlap on the dev
box, and removed in PR #715. AirLLM's own analysis (#718) reaches the same
conclusion independently — the bottleneck is disk/transfer bandwidth, not a lack
of overlap — and rates prefetch at ~10% by their own account. On a model that
does not fit there is not enough independent compute to hide the transfer behind,
so any doc presenting prefetch/compute overlap as the plan, the lever, or an
existing capability is stale. The withdrawn `h2d_enqueue_copy_ms` = 1.7% figure
that once retired this line of work is corrected to **18.8%** by CUDA-event
measurement (see the instrument-failure narrative below).

### The platform is part of the memory system

On Windows WDDM, `cudaMalloc` does not fail when it exceeds dedicated VRAM — the
driver spills into "Shared GPU Memory" backed by system RAM (47.8 GB on the
development machine, against 8 GiB of real VRAM). `cuMemGetInfo` reports only the
8 GiB, so **nothing in our code can see that it happened**.

Three consequences worth internalising before measuring anything here:

- **VRAM-floor comparisons are invalid on WDDM.** The non-arena arm is not bounded
  by VRAM, so "the arena needs a higher limit" says nothing about the arena.
  Measure **committed bytes**, which the driver bounds on both paths.
- **A load that "works" may be running out of system RAM.** That is a latency
  cliff, not a capability, and the governor cannot account for it.
- **The arena failing where the baseline succeeds is the arena being correct.**
  `cuMemCreate` allocates physical device pages and cannot pretend otherwise.
- **Allocating device pages is not the same as keeping them — WDDM pages *our*
  granules out too (#863, measured).** `cuMemCreate` cannot fake the allocation,
  but it confers no pin. Proven single-process: a `cuMemCreate` + `cuMemMap` +
  `cuMemSetAccess` allocator mirroring the engine arena committed **and touched
  every byte** of 9,984 MiB on an 8,188 MiB card; device-resident stayed capped at
  ~7,942 MiB while the process host working set reached 9.49 GB — roughly 2 GB of
  our own committed granules spilled to host RAM.

  Therefore **`peak_committed_physical_bytes < managed_limit_bytes` and
  `oversubscribed_bytes == 0` are guarantees about our ledger, not about physical
  residency.** Every "no WDDM spill" claim in this document and in PR validations
  (including #836's) should be read that way: the accounting is correct; the
  residency implication is not. The spill is a **latency** effect, transparent to
  kernel correctness — it does not corrupt results, and it is not the #851 fault.

  Two practical consequences. Our no-spill accounting keeps total committed under
  the resolved budget, so we do not normally provoke this ourselves; the exposure
  is **system-wide** pressure, which our ledger cannot see. And our residency is
  **advisory on WDDM exactly as the driver's is** — we can choose *what* to keep
  and in what order, and we know the layer walk where the driver is blind, but we
  cannot force anything to stay. It is also the best explanation for this box's
  wall-clock spreads (identical work: 24–223 s, 700–1,383 s; 3.9–28 tok/s).

  **Scoped to WDDM.** Under TCC, `cuMemCreate` should fail at the physical limit
  rather than spill; do not let this propagate to other platforms (the #783
  lesson). Repro: `bench-bins/vram_hog_vmm.py`.

Users can opt out via NVIDIA Control Panel → *CUDA — Sysmem Fallback Policy* →
*Prefer No Sysmem Fallback*, which makes floors measurable again. The better
long-term answer is #712: enforce our own limit before the driver ever reaches
its spill threshold, which works identically on every platform.

### How this area fails

Not with wrong code. With code that is right, tested, and never reached — and
with tests that cannot fail. Recording the pattern because it has cost more
here than any bug:

- The CUDA VMM arena was installed, logged that it was installed, and committed
  **zero bytes** for a full generation. The hook fired at governor adoption,
  which on the native path is after the session has built every tensor it will
  use. Found only by printing a byte count on drop (#659).
- Forty-four GPU test files skipped silently on a machine with a working GPU,
  because the Rust path had no NVIDIA wheel discovery. A skip and a pass look
  identical in `cargo test` output (#636).
- An allocation counter stopped counting when EP allocations were rerouted, and
  about twenty-five assertions quietly became `0 == 0` (#635).
- `onnx-genai-ort` was never in any CI test step, so seven merged pull requests
  went unmeasured (#631).
- A test asserting the activation planner's load-time and run-time figures agree
  held vacuously: its fixture contained no view-producing op, and that equality
  is exactly what a view breaks (#671).
- A test asserting a recurrent-state cache hit produces byte-identical output
  held vacuously: the fixture's vocab dimension was 1, so argmax always returned
  token 0, and its recurrent state was `Identity`, so it never evolved. The
  restore function could have been replaced with `Ok(())` (#672).

Two habits follow, and they are cheap:

**Measure a quantity, not an event.** "The arena is installed" and "the arena is
being used" are different claims, and only the second is worth making. A byte
count, a hit rate, a commit count — something that can read zero when the
feature is inert.

**Before trusting a correctness test, break the code and watch it go red.** Both
vacuous tests above were counted as coverage. Deliberately stubbing the function
under test takes a minute and is the only thing that would have caught either.

### The same failure, one level up: results

The pattern is not confined to code. A *measurement* can be right, reproducible,
and still support a conclusion it does not license. Two instances, both caught
only because someone asked a second question:

- **A prefetch A/B compared demand fallback against itself.** At a 96 MiB
  budget the guard silently declined every prefetch, so both arms ran the same
  path. The counters that would have shown it did not exist yet, and "the
  feature is enabled" was inferred from the absence of an error (#673).
- **The VMM arena appeared to reach a lower VRAM floor than `cuMemAlloc`**
  — 2.56 GiB against 2.60 GiB — and that 40 MiB was about to justify deleting
  the `cuMemAlloc` path. Re-running the sweep showed the arena floor is
  **non-monotonic**: it passes at 2.34–2.36 GiB, *fails* at 2.37–2.47, and
  passes again at 2.48. Every run that passed below the failure band did so
  while printing `the memory ledger refused the arena's committed bytes ... the
  ledger understates device use`. The arena did not fit in less memory; it
  proceeded while the ledger was knowingly wrong. **The measurement and the bug
  (#694) were the same event.**

So a third habit, for numbers rather than code:

**Ask what else could produce this number.** Name an alternative mechanism and
rule it out, or say that you could not. In both cases above the alternative was
"the feature was not actually doing what the arm's name says", which is the
first thing to check and the easiest to skip.

Two corollaries worth stating because both cost time here:

- **A run that warns about its own accounting is a failed run.** The floor test
  above could pass while printing that the ledger had rejected it — as a floor
  test, it could fail to fail.
- **Check the binary is the one you think it is.** A finding in #693 that the
  arena had committed 18.8 GiB on an 8 GiB card was measured with a stale
  `target/release` build and had to be retracted. On Windows, `Copy-Item`
  preserves the source mtime, so restoring a file from a `.bak` can leave cargo
  reusing a stale artifact.

### A third failure mode: the instrument itself

The two above are about code that never runs and numbers that mean something
else. There is a third, and it cost the most: **an instrument that runs, reports
a plausible number, and measures the wrong thing.**

`h2d_enqueue_copy_ms` reported host-to-device transfer at **1.7%** of decode step
time. That figure retired an entire line of work — prefetch depth, pinned versus
pageable staging, transfer overlap — and was published on #705 and #718.

It was wrong by an order of magnitude. The arithmetic gives it away: the same
step stages **7.33 GiB**, and 7.33 GiB in 30 ms would be ~250 GB/s, roughly ten
times this machine's PCIe link. The counter bracketed an *asynchronous enqueue
returning*, not a transfer completing.

The first repair renamed it `copy_wait_ms` and pointed it at
`compute_wait_fence`, whose own doc comment reads *"a stream-ordered, **non
host-blocking** cross-stream wait."* The same non-measurement survived under a
name that invited the wrong reading more strongly than before. Measured properly
with CUDA events — start event on the copy stream before `cuMemcpyHtoDAsync`, end
event after, host-block to read `cuEventElapsedTime` — transfer is **18.8%**.

Two habits, both cheap:

**Divide the bytes by the time and ask whether the answer is a real bandwidth.**
A number near link speed, near memcpy speed, or ten times either is telling you
what the counter actually bracketed. This is what caught it, and it takes
seconds.

**State, in a comment on every timing counter, exactly what lies between start
and stop and whether anything there blocks the host.** A host-side `Instant` span
around a stream-ordered call must never carry a name suggesting it waited for
device work. Enforced in `weight_paging.rs` since #715.

The corollary is about naming, not timing: a counter whose name overstates what
it brackets is worse than no counter, because it is believed. The same is true of
a counter that is emitted with nothing writing it — a row reading `0.00` cannot
be distinguished from a row that was never measured, which is why #715 removed
the dead ones and added a test that every emitted counter has a live writer.

**Two more instances of this mode landed on 2026-08-12, both in accounting
rather than timing.**

*The instrument measured a real thing that was not the thing named.*
`total_weight_bytes` reported the **file size** of the external-data blob, and
`qwen14b-zp`'s blob is **50.0% dead space** — 920 initializers reference
8,329,906,176 bytes of a 16,652,453,888-byte file, contiguously, with the first
blob at offset 8,322,547,712 (an orphaned prefix from a re-export that never
truncated). So the runtime believed the model had **2.00× more weights than it
has**, and strategy inference, budget resolution and `fits_resolved_device_budget`
all consumed that. The model is over the resolved device budget by **0.599 GB**,
not the ~8.9 GB that number implied — a 14× error in the margin, and the
difference between "nearly fits" and "stream the whole model forever". Fixed in
#856 (#853): the loader now sums what initializers reference and warns when file
size exceeds it by >10%.

**What caught it was arithmetic that could not close.** Measured traffic was
4.11 GB/step against a theoretical floor of 10.53 GB/step for a full per-step
scan — *below* the floor, which is impossible. Same habit as dividing bytes by
time: compute the bound the number must obey, and when it is violated, suspect
the instrument before the system.

*The number was right and the conclusion drawn from it was not.* Raising the
weight budget moved the residency `hit_rate` from **57.09% to 81.31%** — while
the gap to the streaming floor **widened** from 1.78× to 2.30×. The count-based
rate weights a 10 KiB norm like an 11 MiB projection, and misses skew large
(~11.9 MB average page-in). `htod_bytes` is what decode pays for, so a
byte-weighted rate was added alongside it; optimizing the count-based number can
improve the report while moving no bytes at all. **A rate over a population whose
members have wildly different costs is not a cost metric.**

### The pattern underneath all three

Telemetry that never reaches the operator, three times in one subsystem:
documented environment variables that nothing reads (#688); counters computed,
used to gate a profile section, and then never printed (#719); counters printed
with nothing writing them (#715).

The #719 case is the sharpest. A residency cache paging at a **0% hit rate**
printed a weight-offload section in which **every visible row read `0.00`** — and
the first reading of that output was that the cache was inert. The opposite was
true, and provably so: the section printing at all required one of the three
*hidden* counters to be non-zero. The instrument reported the exact inverse of
what it measured.

After the third instance the response should be a guard, not more vigilance.

The `Challenger` role (`.squad/agents/challenger/charter.md`) exists to apply
this systematically to any result that would change technical direction.

### A fourth failure mode: order-dependent test state

The three above are about telemetry that never reaches the operator. There is a
fourth that reaches the operator loud and clear, and is worse for it: **a test
result that depends on the order the tests ran in, reported as a real finding.**
Because the memory and capture work is measurement-driven, a wrong number does
not merely fail — it redirects the design. Two of these landed in one week.

**#804 (carried into #794 / #801): process-frozen configuration.**
`RuntimeConfig` is a process-wide snapshot frozen on first read (an `OnceLock` in
`onnx-genai-runtime-config`). A capture-OFF phase set `ONNX_GENAI_CUDA_GRAPH=0`
*after* that snapshot was already frozen, so the mutation had no effect and every
later phase in the same process inherited the frozen policy. The forced-growth
harness then reported `captures=0` and it was attributed — in a merged PR body —
to the model *structurally declining* CUDA graph capture. It does not: with each
policy phase isolated in its own process, the model captures (`captures=4`). Two
PRs (#794, #801) failed to reproduce an end-to-end measurement on this exact
mistake before #804 found it.

**#797: a context warmed by an earlier sibling subtest.** A residency GPU test
failed ~50% of the time on a *cold* CUDA context and passed otherwise. It looked
exactly like a correctness bug in growth-under-capture. The cause was a
test-harness ordering defect: the baseline fill and the readback ran on the
legacy **default stream** while the captured memset ran on a created
**non-blocking stream**, and those two are *mutually exempt from implicit
synchronization* — so the readback raced the memset and returned partial fills
**with no CUDA error**. `cuCtxSynchronize` did **not** fix it (synchronizing the
context imposes no order between two mutually-exempt streams), which is what
refuted the obvious race theory. It had only ever "passed" because an
alphabetically-earlier sibling subtest warmed the context first.

Both are the same family: **state that is frozen or warmed once per process,
making a result depend on test order.** The two remedies are as specific as the
two mechanisms:

- **Process isolation for anything that reads process-frozen config.** A test
  phase that needs a different `RuntimeConfig` value must run in its own process
  — set the environment, then spawn a child that reads it fresh — never mutate
  the environment after the snapshot may have frozen. `mobius_seqmajor_growth_
  parity_native_cuda.rs` does this (child-process-per-mode); it is the pattern,
  not the exception.
- **Single-stream discipline for device tests.** Route *every* device operation
  a test performs — baseline fills, captured-graph launches, memsets, readbacks,
  tail writes — through one stream, so a single `cuStreamSynchronize` is a total
  order. `onnx-runtime-cuda-memory::test_support::TestStream` makes this the easy
  path and documents the default-vs-non-blocking exemption at the call site.

After the second instance in a week the response is, again, a guard rather than
more vigilance. `runtime_config()` records the environment it froze from and, in
debug/test builds only (`debug_assertions`, so the release path is untouched and
cost-free), **panics loudly** if any variable that fed the frozen snapshot is
later observed to differ — a test can no longer silently believe it set a knob
that was already frozen (`onnx-genai-runtime-config`, this PR). The single-stream
helper is the guard for the second mechanism: a test written against `TestStream`
cannot reintroduce the default-stream/non-blocking split.

The discipline that catches both before they mislead is one line: **run any test
you touch in isolation as well as in the full suite, and confirm both pass.** An
order-dependent result is exactly the one that passes in a suite and fails alone
(or the reverse), so this is the property that names the defect.

### Keeping the documentation from going stale

The same discipline applies to the prose, not just the code and the counters.
Most of the staleness this subsystem accumulates is a *performance claim written
in the present tense that a later measurement overturned* — prefetch overlap
(#715), the 1.7% h2d figure (#718), the 0% residency cache (#723), the
"tokens per granule" KV framing (#776). Three rules keep it from recurring:

- **A performance claim in docs must cite the measurement that produced it.** A
  number with no PR/issue behind it is a guess, and a guess ages into a false
  fact. If you cannot name where it was measured, mark it as an estimate.
- **When measurement overturns a claim, correct it in place and say what
  superseded it** — do not silently delete the old claim. A reader who remembers
  the old number must be able to see it was tested and retired, with the PR/issue
  that did it. That traceability is what makes the docs trustworthy.
- **Distinguish measured fact from design intent from not-yet-built.** Aspirational
  design written in the present tense is the most common failure mode: a design
  document may describe an intended design, but must not claim it is implemented
  or measured when it is not.

The last five rows are newer than the layers above them and move fastest, so
each says where it actually is. "Decided" and "in `main`" are different states
and a reader should not have to guess which one a row means.

Two rows deliberately record something working as *not finished*. A contract with
no caller and a planner with no consumer are both easy to read as done — the
type is there, the tests pass — and both were found that way rather than
reported. `VirtualBuffer` is exercised only by a GPU test; nothing on the KV path
maps through it yet.

Two things follow that are worth stating plainly, because both are the kind of
gap that reads as "already handled" from the prose:

- **`HostGovernor`'s first caller is `HostLeaseGovernor`** (#598), which adapts
  it to the lease contract in §1.1. Before that it had no callers at all outside
  trace-event definitions: the ticketed protocol, its TLA+ model, and its
  priority/aging arbitration were all real and all unreached. The engine still
  charges a private ledger; swapping that for the adapter changes runtime
  behaviour and is deliberately a separate change.
- **Activations can now be sized, and still are not.** §4.6's
  `VramBreakdown.activations_bytes` is hardcoded to `0`. `onnx-runtime-memory`
  is a liveness-based activation planner, and it now has
  `peak_activation_bytes_at_bounds` so it can answer for a *dynamic* graph —
  planning from static shapes alone defers on any symbolic dimension, which is
  every LLM, so a reservation built on it was always zero. The planner still has
  no callers in the engine. Every budget derived from the device ceiling
  continues to assume activations are free.

There is also a tension between §3's weight tiering and what the engine does
today. `model_weight_bytes` measures the whole package and the governor
subtracts it wholesale, falling back to `reservation_applied: false` when that
leaves no room — with a comment that the reservation "must never be the reason a
model refuses to start". So for a model larger than VRAM, the reservation is
silently dropped rather than triggering streaming. The mechanism that should
turn "weights do not fit" into "stream them" instead turns it into "pretend they
are free". §3 is the design that fixes this, and it is unimplemented.

Related: #596 (decisions taken while implementing the first slice of L3), #598,
#608, #514 (wire the activation planner), #628 (native KV page size unit),
#620 (how this plugs into ORT and the native runtime).

---

## Table of Contents

1. [Overview](#1-overview)
2. [Layer 1: EP Memory (Device-Local)](#2-layer-1-ep-memory-device-local)
3. [Layer 2: Weight Residency (Per-Session)](#3-layer-2-weight-residency-per-session)
4. [Layer 3a: DeviceGovernor (Per Compute Unit — Exclusive Memory)](#4-layer-3a-devicegovernor-per-compute-unit--exclusive-memory)
5. [Layer 3b: HostGovernor (Per Machine — Shared Memory)](#5-layer-3b-hostgovernor-per-machine--shared-memory)
6. [Layer 4: ClusterCoordinator (Cross-Node, genai-server)](#6-layer-4-clustercoordinator-cross-node-genai-server)
7. [Communication Layer](#7-communication-layer)
8. [Heterogeneous Device Support](#8-heterogeneous-device-support)
9. [Hardware Topology Variants](#9-hardware-topology-variants)
10. [Decision Log](#10-decision-log)
11. [Phased Implementation](#11-phased-implementation)
12. [Resolved Questions](#12-open-questions)
13. [References](#13-references)

---

## 1. Overview

### 1.0 One memory management path

The target, stated by the repository owner and recorded here because it decides
arguments this document would otherwise have to relitigate:

> 我们只需要一份内存管理就行 — we only need one memory management.
> Once the VMM work is complete it becomes the default, and the non-VMM path is
> deleted if VMM subsumes it.

Two consequences worth reading before adding anything to this design:

**A second authority for a question the ledger already answers should be
removed rather than wired.** `placement.rs` carried its own coordinated
weight/KV/scratch VRAM arbitration, landed deliberately as Phase 3a with wiring
left to Phase 3b. It was deleted rather than wired, because connecting it would
have *created* the second authority the ledger exists to end. Its placement
planner stayed: deciding *which* layers live on the device is a different
question, and it now takes its budget as an argument so it can ask the governor
for one.

**A reservation stops being needed the moment something else accounts for the
bytes truthfully.** The fixed device reservation covered weights, activations
and runtime overhead because nothing else knew about them. When the allocator
commits physically on demand and leases each granule, it knows about the
weights — so that half of the reservation is released at adoption, and only the
half nothing else accounts for is kept. Holding both charged the same memory
twice and made the ledger refuse the arena.

**Workspace lifetime is not physical mapping ownership.** Step-scoped and
session-persistent workspace remain distinct content/lease categories, but
allocations packed into one VMM arena use one `WorkspaceZone` mapped allowance.
The zone charges global granule transitions `0→1` and refunds `1→0`, so the
last surviving allocation may perform the refund regardless of which lifetime
first mapped the granule. An arena rejects a grant from another mapped zone
before physical allocation. The current native provider also suballocates KV
from that arena, so KV and workspace content metrics remain distinct while
their physical mapped attribution uses the same arena-zone allowance. Weight
paging has separate storage and mapped attribution.

Transactional mapped growth assigns authority capacity that belongs to no
mapped zone before asking a registered holder to shrink or reclaim. A failed or
overestimated grant returns that newly assigned allowance, while committed
growth keeps it with the mapped zone until that zone is dropped (or, for a zone
registered as reclaimable, a later request transfers it).

Mapped-zone refund is an allocator/provider responsibility, not a workspace
caller responsibility. Every VMM deallocation observes the arena's actual
global granule transition `1→0` and refunds the canonical arena allowance
itself. This includes ordinary executor buffers that happen to be the final
reference to a granule first mapped by governed workspace; specialized
workspace cleanup must not issue a second refund. Retained physical-pool
handles remain authority-owned—the refund concerns virtual mapped-zone
attribution only.

### 1.1 The lease contract, and who may replace it

Memory management in onnx-genai is organized as a five-layer hierarchy. Each layer
has a distinct scope, a distinct owner, and a distinct reason to exist:

```text
┌──────────────────────────────────────────────────────────────────────────┐
│  Layer 4: ClusterCoordinator  (cross-node, genai-server)                │
│  ┌────────────────────────────────────────────────────────────────────┐  │
│  │  Layer 3b: HostGovernor  (per MACHINE — shared host RAM + disk)    │  │
│  │  ┌──────────────────────────────────────────────────────────────┐  │  │
│  │  │  Layer 3a: DeviceGovernor  (per DEVICE — exclusive VRAM)     │  │  │
│  │  │  ┌────────────────────────────────────────────────────────┐  │  │  │
│  │  │  │  Layer 2: WeightResidencyManager (per-session)         │  │  │  │
│  │  │  │  ┌──────────────────────────────────────────────────┐  │  │  │  │
│  │  │  │  │  Layer 1: EP Memory (device-local allocate/free) │  │  │  │  │
│  │  │  │  └──────────────────────────────────────────────────┘  │  │  │  │
│  │  │  └────────────────────────────────────────────────────────┘  │  │  │
│  │  └──────────────────────────────────────────────────────────────┘  │  │
│  └────────────────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────────────────┘
```

**Why five layers?**

| Layer | Scope | Question it answers |
|---|---|---|
| 1. EP Memory | One device, one allocation | "Where do these bytes live on this device?" |
| 2. Weight Residency | One session, one model | "Which weight regions are cold/warm/hot?" |
| 3a. DeviceGovernor | One device, all sessions | "How much VRAM/device memory can each session use?" |
| 3b. HostGovernor | One machine, all devices | "How much host RAM and disk can all devices share?" |
| 4. ClusterCoordinator | All machines, all nodes | "How should memory be coordinated across machines?" |

**Why the governor split?** A device's VRAM is exclusive — only that GPU uses it. But
host RAM and disk are shared across ALL devices on the same machine. With 8 GPUs, 8
independent per-device governors each managing `host_ram_limit` would fight over the
same physical RAM. The `HostGovernor` provides a single machine-wide authority for
shared resources, while each `DeviceGovernor` manages only its exclusive device memory.

Layers compose bottom-up: the cluster coordinator calls into host governors, host
governors coordinate device governors, device governors constrain residency managers,
and residency managers allocate through EPs. No layer bypasses the one below it.

> **Mapping to DESIGN.md §26.11:** The `ResourceGovernor` described in §26.11 maps to
> what is now called `DeviceGovernor` (per-device exclusive memory). The `host_ram_limit`
> and `disk_spill_limit` fields of `ResourceLimits` are delegated to the `HostGovernor`
> (per-machine shared memory). The §26.11 interfaces and semantics remain canonical;
> this document refines the ownership boundaries.

### 1.1 The lease contract, and who may replace it
The layers above describe *authorities*. This section describes the one
mechanism they all share, because a design where every layer invents its own
accounting is a design where two authorities disagree about the same bytes.

A component does not "allocate". It **leases**: it asks a `MemoryGovernor` for
bytes on a tier for a stated role, and holds a `MemoryLease` for as long as it
occupies them. Dropping the lease returns them.

**The ledger accounts for reservations, not allocations.** This is a deliberate
boundary rather than an unfinished edge, so it belongs here before anyone goes
looking for a bug that is not there: `used(Device)` will read lower than
`nvidia-smi`, and that is correct.

What is charged is a *standing claim* — something taken once and held: the
fixed weight and overhead reservation, weight residency, KV page pools, the
native decode path's KV tensors, recurrent state. What is not charged is
per-inference transients: workspaces, scratch buffers, an execution provider's
internals. Those appear and disappear inside one kernel, they are bounded by the
activation budget, and counting them exactly would put a governor round-trip on
every `Alloc` an execution provider makes — including ONNX Runtime's, which
allocates far more often than "once per tensor" suggests.

The rule that follows: **charge a claim at the point it becomes standing, never
per allocation.** Implementing `DeviceAllocator` therefore does *not* make an
allocator governed; that trait is about how you obtain device memory, not about
who is charged for it.

```rust
trait MemoryGovernor {
    fn reserve(&self, tier: Tier, bytes: u64, role: MemoryRole, holder: HolderId)
        -> Result<MemoryLease, MemoryError>;
    fn available(&self, tier: Tier) -> u64;
}
```

Four invariants, stated as the properties tests are written against:

- **G1** For every tier, live leases never exceed that tier's limit. There is no
  advisory mode; a limit that can be exceeded is not a limit.
- **G2** A lease is released exactly once, by `Drop`. There is no `release`
  method, because an explicit one can be skipped by an early return.
- **G3** The governor never *takes* memory. Under pressure it asks; the holder
  decides how much to give, and zero is a legitimate answer.
- **G4** A refused reservation leaves every existing lease undisturbed.

**Substitutability is the point, and it is enforced by where the tests live.**
A third party must be able to supply their own manager — that is what makes the
two backends interchangeable rather than merely parallel. `MemoryLease` is
therefore built over a `LeaseAccounting` trait rather than over this crate's own
ledger, and `MemoryLease::new` is public: an implementor charges their own books
and wraps the result, so G2 holds for their leases too.

This was not true when the contract was first written. `MemoryLease` held the
built-in ledger and had no public constructor, so `MemoryGovernor` was a trait
nobody outside the crate could implement — the accounting *had* to be ours. Every
test passed, because every test lived inside the crate where private fields are
reachable. The proof now lives in `tests/`, where it sees exactly what a third
party sees and stops compiling if the contract closes again.

Phases 1-5 of #1186 establish the dependency, capability, binding-lifetime,
ordered-release, and process-transaction boundaries.
`onnx-runtime-memory-api` owns `Tier`, `MemoryRole`, `MemoryError`, the primitive
allocation/prefix types, the minimal `DeviceAllocator`, `HostAllocator`, and the
optional `VirtualBacking`/`SharedMapping` traits. It also owns the narrow
`BindingRegistry`: manager-issued registration/binding identity and the
lifetime pins needed to keep one selected mechanism usable. Governor-specific
capacity tokens, holder identities, ledgers, grants, leases, pressure
responders, shareability analysis, and policy remain in
`onnx-runtime-memory-governor`; its former paths re-export the memory-API public
surface for compatibility.

Capability coherence is a trusted part of the raw-pointer allocator boundary.
Any capability returned from an allocator reference must operate on that same
selected mechanism and device, and whole-allocation release always returns
through `DeviceAllocator`/the owning EP. In-tree mechanisms satisfy and test
that contract. Rust does **not** structurally prove that an adversarial wrapper
delegates ordinary allocation, optional capabilities, and release to one inner
object; runtime identity heuristics are not used as a fake proof.
`BindingRegistry::register_trusted_composite` is therefore an explicit unsafe
attestation for a transparent/split-inner bundle, not a claim that the type
system proved it coherent.

`VirtualBacking` capability presence alone does not assert governed accounting.
The separate `DeviceAllocator::commits_on_demand()` signal is `true` only when a
mechanism both maps physical memory lazily and charges a governor as it commits;
eager and ungoverned-capability implementations retain the safe `false`
default. Likewise, `SharedMapping` rejects foreign device/pool-authority
prefixes before reporting incremental owned cost, so an unmappable prefix can
never appear free to admission control.

#### Phase 3 binding identity, lifetime, and teardown

`BindingRegistry` is deliberately smaller than `ProcessMemoryManager`. It owns
no budget, lease, holder, transaction, eviction, or victim policy. The process
manager embeds it as the only mechanism registry; it does not copy the
registration or selection ledger.

The registry, rather than `DeviceAllocator`, `VirtualBacking`, or
`SharedMapping`, issues all identity used at the binding boundary:

| Identity | Meaning |
|---|---|
| `ProviderContextIdentity` | one registered provider/context lifetime |
| `AuthorityIdentity` | one registered accounting-authority lifetime |
| `MechanismIdentity` | one ordinary allocator plus its registered coherent optional capabilities |
| `BindingId` + `BindingGeneration` | one lookup of one mechanism/context/authority tuple |
| `AllocationGeneration` | a never-pointer-derived cookie for one allocation at one binding |

Each `MemoryBinding` holds one `Arc<MechanismEntry>`. That entry holds the
selected `Arc<dyn DeviceAllocator>`, provider-context `BindingResource`, and
authority `BindingResource`. `BoundAllocation`, `BoundMemoryView`, and bound
capability handles clone that same binding. Dropping a session/EP front-end or
the registry therefore cannot destroy the context while any bound metadata or
active operation still references it. Within that entry the allocator and its
two pins live in one resource owner whose field order is load-bearing: the
allocator is destroyed first, so a third-party allocator that releases device
state from `Drop` still observes a live provider context and authority, and the
provider context — the deepest resource — is released last.
`BoundAllocation` has no `Drop` release;
whole-allocation release remains explicit through `MemoryBinding::release` and
the original `DeviceAllocator`. Phase 3 calls canonical `deallocate` and does
not expose the EP's mapped-attribution refund from `deallocate_with_unmapped`;
EP adoption must wait for Phase-4 accounting reconciliation.

Changing the selected mechanism affects only later `bind(device)` calls. An old
binding remains pinned to its original mechanism and explicitly releases there.
Retiring a mechanism rejects new bindings/capability work while permitting
existing allocations to release. Two separately issued bindings do not become
interchangeable merely because they name the same device or allocator:
cross-binding, cross-mechanism, cross-authority, and cross-device metadata is
rejected before a capability or validated device callback runs. When a virtual
address is reused, its new `AllocationGeneration` differs and a stale view
fails validation.

Selection publishes a candidate and then re-checks it, because a mechanism can
be retired or lost in between. Withdrawing a failed candidate never leaves a
dead selection behind. A candidate is withdrawn only while it still owns the
device's selection, so a losing candidate cannot overwrite a newer selection
published concurrently. The previous selection is restored only while it is
still registered **and** `Active`, so a concurrently retired, lost, or removed
predecessor is never resurrected. Otherwise the selection is cleared, because an
absent selection is the only state a later registration self-heals — a stale
identity left in the slot would wedge the device permanently. A restored
predecessor is re-checked exactly like the candidate was, and that retry carries
no further fallback. Withdrawal changes identity state only: it makes no
allocator callback and, like every other registry path, releases the registry
lock before each mechanism lifecycle snapshot.

Retirement and device loss cooperate with that re-check by making the lifecycle
terminal **before** dropping the selection. Because the registry lock and a
mechanism lock may never be held together, dropping the selection first would
leave a window in which a `select` that already validated the mechanism
publishes it after the clear and still observes `Active` at its own re-check —
wedging the device on a retired or lost selection that no later registration can
heal. Retiring first closes that window: any selection published afterwards must
have validated earlier, so it fails its re-check and withdraws itself. Device
loss drops only a selection naming a mechanism it actually invalidated, so a
registration that lands after the call returns is never deselected by it; one
that lands mid-call may be left unselected, which fails closed and heals on the
next registration or explicit selection.

Device loss removes the current selection and makes every affected binding
return an explicit `DeviceLost` error, including on attempted release. That path
does **not** call the allocator, free physical memory, release a lease, or refund
delegated quota. After the owner has observed provider-context/process
termination and all active callbacks have quiesced,
`confirm_context_terminated` makes allocation identities terminal; the
accounting authority separately reconciles charge only at its required
termination boundary. Normal retirement and device loss are intentionally
different: a valid retired mechanism can still release, while a lost device
cannot be assumed callable.

The registry has two lock classes and never nests them:

1. the registry lock protects registration and current selection;
2. one per-mechanism lock protects lifecycle and live allocation identities.

Lookup copies an `Arc` and releases the registry lock before inspecting a
mechanism. Allocation, capability, validated-device, and deallocation callbacks
run with neither lock held. Invalidation never waits; termination confirmation
returns `ContextNotQuiescent` while callbacks remain, so callers wait or poll
outside registry/governance locks. Resource removal is a separate non-callback
step after mechanism registrations are quiescent and removed.

At the Phase-3 boundary there is no deferred-free queue, fence/event scheduling, owning allocation
RAII, physical-release completeness state, partial-unmap recovery, quarantine,
or pointer-only retry API. `BoundSharedPrefix` teardown is still drop-driven,
not lifecycle-gated by the registry; field order only guarantees that its
provider-context/resource pin outlives physical-prefix destruction. Allocator
teardown carries the same limit: field order guarantees only that the
provider-context and authority pins outlive the allocator's destructor, not that
the destructor's device work is ordered against a stream. True stream-ordered,
partial-failure-safe teardown remains Phase 4 work.

#### Phase 4 owning release, deferred ordering, and quarantine

Phase 4 adds ownership and release ordering without moving policy into the
allocation handle. `OwningAllocation` wraps one exact `BoundAllocation`; it is
not `Clone` or `Copy`, and its final release consumes the binding identity plus
`AllocationGeneration`. `OwnedView` is cloneable borrowed metadata only. A live
view blocks release, and neither a view nor a raw pointer has a release method.
The execution-facing `DeviceBuffer` can carry this owner directly. Its raw
escape hatch refuses to discard the owner, and the ORT plugin allocator retains
the exact EP-issued buffer until `Free` rather than reconstructing release
authority from a pointer and size.

The lifecycle is explicit:

```text
live/mapped
  | prepare_release(binding + allocation generation)
  v
queued -- both compute/copy fences complete --> released-or-pooled
  | enqueue refusal / abandoned request
  +-----------------------------------------> quarantined
  | device loss
  +-----------------------------------------> device-lost quarantine

partially unmapped
  | residual mappings/handles/VA/context stay owned
  +-----------------------------------------> quarantined (never reusable)
```

Preparation removes the live generation exactly once under the mechanism lock
and returns a `PreparedAllocationRelease` that pins the allocator, authority,
and provider context. Dropping either an unreleased owner or an unexecuted
prepared request does not free and does not wait: it records quarantine.
`MemoryBinding::release(BoundAllocation)` remains the migration adapter, but it
uses the same generation-checked preparation and cannot retry a pointer after
virtual-address reuse.

CUDA owns one `CudaDeferredReleaseQueue` per provider context. Production does
not reject already-existing ownership solely because earlier fences are still
pending; custom/test queues may set a finite capacity to exercise fail-safe
`Full` handling. Enqueue
records one event at the current compute-stream tail and one at the current
copy-stream tail, then returns without a stream or device synchronization. A
worker uses non-blocking event queries and executes ready releases outside the
queue lock. Provider `Drop` and shutdown initiate a non-blocking drain; already
accepted work keeps the queue, streams, context, and exact ownership alive.
Queue refusal returns the exact request. Device loss stops event queries and
allocator calls and retains pending ownership without a refund. Explicit
partial decommit is different: its caller asks for the range to be unavailable
before proceeding, so it waits only on freshly recorded events for these two
streams, never on the whole device.

CUDA VMM release has two independent accounting axes:

| observed transition | mapped attribution | physical ownership / lease |
|---|---:|---:|
| `cuMemUnmap` failed | unchanged | unchanged |
| unmap succeeded, handle returned to retained pool | refund actual unmapped bytes | pool remains charged |
| unmap and `cuMemRelease` succeeded | refund actual unmapped bytes | release owned bytes |
| unmap succeeded, pool return / handle release failed | refund actual unmapped bytes | retain exact handle and charge in quarantine |
| rollback remapped every block | unchanged | unchanged |
| rollback/remap failed | refund only mappings that stayed removed | retain the whole poisoned span and every residual |

Zero unmapped bytes is therefore a valid `Complete` result, not an error
sentinel. `AllocationReleaseOutcome` distinguishes `Complete`, `Quarantined`,
and pre-mutation `Failed`; after any CUDA mutation the only non-complete answer
is `Quarantined` with actual accounting and residual ownership.

The VMM arena never returns a span to its free list until release reaches a
consistent terminal state. Failed unmaps leave exact mappings recorded.
Successfully unmapped handles that could not be returned enter a pool
quarantine that is never checked out. Transactional decommit retains handles
through its unmap phase so it can restore the original mapping and access
protection. A remap failure moves the whole allocation out of the live set,
poisons its granules, retains its VA/mappings/handles/context/lease, and rejects
all later commit, decommit, or release attempts. Shared-prefix handles keep
their cross-reservation mapping reference count, so the physical backing
survives until the last owner or mapping retires.

Production CUDA EP allocation, committed allocation, mapped-capacity adoption,
weight paging, stable weight slots, reservation teardown, provider shutdown,
and the ORT plugin allocator use this lifecycle. Mapped refunds and provider
free counters are applied by observers only after the structured release
outcome is known. Stable slots remain pending until their deferred decommit
settles and become permanently poisoned after incomplete or refused release.
Authority-driven reclaim and admission that require immediate headroom wait
with a finite deadline for the relevant deferred queue; a timeout fails closed
without claiming capacity that is still charged.

The lock order remains leaf-oriented:

1. Registry lock: registration and selected mechanism only.
2. Per-mechanism lock: lifecycle, live generations, queued count, quarantine.
3. CUDA arena and physical-pool bookkeeping locks.
4. Deferred queue state and execution gate.

Registry and mechanism locks are never nested. Queue locks are never held
across event recording/query, allocator or observer calls, governor/allowance
calls, release execution, or waits. CUDA driver operations do not run under a
physical-pool state lock. Any bounded admission/reclaim wait occurs outside
registry and governance locks.

At the Phase-4 boundary there is not yet a `ProcessMemoryManager`, plugin ABI,
adapter removal, eager-CUDA removal, or allocator-selection default change.
Phase 5 adds the manager described below; the other items remain later phases.

#### Phase 5 process manager and scoped allocation transactions

`ProcessMemoryManager` centralizes process-local registration, current mechanism
selection, binding issuance, authority/holder identity, parent-quota
delegation, and allocation transaction coordination. It does **not** become a
second state owner:

| concern | source of truth |
|---|---|
| context/authority/mechanism registration, selection, lifecycle, allocation generation | embedded `BindingRegistry` |
| local capacity, policy, leases, mapped-growth grants | `MemoryGovernor` / physical authority |
| what may be reclaimed and how | registered holder / `PressureResponder` |
| stream, copy, commit/decommit, fence, deferred-release ordering | execution provider context |
| process parent quota and transaction settlement | `ProcessMemoryManager` |

A `ScopedMemoryBinding` pins one device, mechanism, provider context, and
canonical authority. It exposes transaction-only allocation and
non-allocating bound capability operations; it does not hand callers the raw
registry or a raw allocation path. Registering the same
`MemoryAuthorityId` again recovers the canonical authority registration, so two
sessions or UMA/shared aliases cannot create independently grantable capacity
for one physical pool. A mechanism switch affects only later bindings; existing
allocations and queued releases retain the original allocator/context/authority
path.

Each provider context also owns a manager transaction gate (policy metadata,
not a second registration ledger). Allocation commit/publication, weight
page-in, and other provider-owned device work hold a context operation token.
The context lifecycle is monotonic (`active -> retiring/lost -> terminated`):
normal teardown and device loss reject new tokens, then wait for existing
tokens with no manager/registry/governor lock held. A process-wide weak listener
set broadcasts device loss to every same-device provider queue before registry
invalidation, so sibling contexts cannot continue fence queries or allocator
calls after only one queue learned of loss.

The allocation state machine is:

```text
preflight pressure/delegation (no reservation held)
  -> reserve process parent quota (unless already delegated)
  -> reserve local authority lease (unless allocator-managed/compatibility)
  -> allocate through the scoped binding
  -> provider commit/map
  -> publish allocation identity + independent accounting axes
```

Every failure before allocation drops provisional reservations exactly once.
Every failure after allocation rolls back through `OwningAllocation` and the
Phase-4 structured release. A complete rollback returns the reservation; a
partial/failed rollback retains the exact residual charge and never makes the
span reusable. If physical ownership exists but an allocation identity could
not be issued, provisional tokens are deliberately retained rather than
manufacturing a refund.

`ManagedAllocation` keeps the authority lease and process reservation attached
to physical ownership. Preparing a deferred release moves the same settlement
token into the provider queue. The queue observer settles from the actual
`AllocationReleaseOutcome`: complete release returns the charge, quarantine
returns only the released portion and retains the residual, and device loss
returns nothing. Enqueue refusal and abandoned prepared actions also report a
quarantine outcome. Invalidation alone never refunds; only externally confirmed
context/process termination discharges device-loss ownership.

Snapshots keep these axes independent:

| axis | meaning |
|---|---|
| charged bytes | bytes attributed to an authority/holder/role |
| process-reserved bytes | live parent quota, excluding fixed authority delegation |
| physical bytes | known owned backing, deduplicated by `SharedPhysicalIdentity` |
| mapped bytes | per-mapping attribution; aliases may legitimately sum above physical |
| unattributed bytes | compatibility allocations whose physical presence is known but whose authority charge is not |

No snapshot infers residency from charge. Shared aliases reuse one
authority-scoped physical identity and therefore count physical bytes once.
Allocator-managed VMM transactions report delegated charge but do not take a
transaction-scoped process lease: retained physical-handle pools can outlive one
allocation, so refunding parent quota at allocation release would be false.
Callers that need a finite process cap delegate a fixed parent-quota slice to
the local authority once; the local governor then arbitrates within that slice
without a second grant. Finite limits require the whole local authority extent
to fit the slice; raising the local extent past it blocks further transactions,
and lowering the parent below live slices is rejected.

The manager lock order is:

1. the registration gate may enter the registry for non-callback registration;
2. manager state is copied and released before any registry/governor/holder call;
3. registry and mechanism locks follow their existing never-nested rule;
4. process quota and governor claims are completed independently;
5. holder pressure, allocator/device work, queue callbacks, observers, and waits
   run with manager/registry/governance locks dropped.

Settlement tokens hold the allocation charge book, not the manager/registry, so
the queue cannot form a manager → context → queue → manager `Arc` cycle.
Manager teardown may precede a live/queued allocation; the token and binding
pins keep settlement resources alive. If all coordination objects disappear
without a terminal physical outcome, the implementation fails closed by
retaining accounting rather than refunding possibly resident bytes.

Confirmed CUDA context termination has explicit no-driver-call reconciliation:
manager-published charges, mapped allowances (including every clone),
weight-residency leases, and the matching physical-handle pool lease are
discharged only after context operations quiesce. The pool is keyed by the
stable CUDA context identity, not an `Arc` wrapper address. Later destructors
observe the terminated marker and cannot call CUDA or release the same
accounting twice.

### 1.2 Two directions, both backends

"Bring your own memory manager" needs traffic in both directions, and a backend
that supports only one is not substitutable for a backend that supports both.

| direction | ORT backend | native backend |
|---|---|---|
| the runtime allocates; we govern it | `GovernedAllocator` registered on the environment | the EP allocator, already ours |
| we allocate; the runtime borrows it | `Value::from_external_memory` | `Session::device_binding_from_external_memory` |

Two things about the ORT side are not obvious and cost real time to discover:

- **Registering an allocator governs nothing on its own.** A session must also
  set `session.use_env_allocators`, or ORT silently builds its own. The symptom
  is a governed allocator that installs cleanly and reports zero bytes forever —
  indistinguishable from a model that does not allocate. `SessionOptions`
  therefore sets it by default, and exposes it as a typed method rather than a
  string for callers to guess.
- **ORT will not wrap a custom allocator in its own arena.**
  `CreateAndRegisterAllocator` builds ORT's *own* allocator; it does not take
  ours. ORT's rejection message says as much — *"register the allocator as
  OrtDeviceAllocator even if the provided allocator has arena logic built-in"*.
  Whatever is registered **is** the per-request path, and has to be fast enough
  to be there.
- **The ORT backend's KV does not route through an allocator we can back with
  VMM.** `CreateAllocator` selects by *device*, not by implementation
  (`crates/onnx-genai-ort/src/allocator.rs:232`, `for_session_device` wraps the
  session's own EP allocator), the dynamic decode path lets ORT allocate
  `present.*` itself, and `RegisterAllocator` is fronted by ORT's BFC arena
  (§1.3). So the VMM residency and prefix-sharing wins land on the **native**
  backend; on the ORT backend the one viable route is a VMM-arena KV buffer bound
  via `CreateTensorWithDataAsOrtValue` + `IoBinding`. That route is **scoped, not
  implemented**. Running our own Rust EPs *inside* upstream ORT through the
  plugin-EP C ABI (`RegisterExecutionProviderLibrary`) landed for the CPU EP in
  **#762** (merged); the CUDA plugin shim compiles but is unvalidated on
  hardware, so plugin-EP-hosted VMM KV remains in-progress design intent, not a
  shipped capability.

### 1.3 Why the host allocator has no arena, and the device one will need one

An arena was built for the host path and then deleted, because it lost. The
numbers, on one machine, release build, alloc+free of decode-shaped sizes:

| design | cheap governor (atomics) | governor that takes a lock |
|---|---|---|
| per-request + side table | 18.0 ns | 30.9 ns |
| per-request + header | **15.2 ns** | 30.3 ns |
| bulk-leasing arena | 31.5 ns | 31.3 ns |

Two reasons, both of which generalise:

1. **`malloc` is already an arena, with per-thread caches**, so its fast path
   takes no lock. An arena layered on top adds one.
2. **The arena moved the lock rather than removing it.** Trading the governor's
   lock for the arena's own nets zero. Winning requires *no* lock on the hot
   path — thread-local free lists, i.e. reimplementing mimalloc to beat mimalloc.

The actual cost was the **side table** that recovered an allocation's size at
free time, since ORT's `Free` passes only a pointer. Storing the lease in a
64-byte header before each block removes the table and keeps G2: `Free` reads
the lease out, which moves ownership, so `Drop` still returns the bytes exactly
once.

**This does not generalise to device memory.** `cudaMalloc` is a synchronising
driver call in the microseconds with no thread cache — three orders of magnitude
worse than host `malloc`. That is why ORT ships a BFC arena for CUDA and not for
CPU, and a device-backed allocator here will need one too. The measurement above
argues that *host* memory already has an arena, not that arenas are wrong.

The benchmark is a warm single-threaded loop. It does not measure fragmentation
over a long run, cold page faults, RSS, or contention across ORT's intra-op
threads, and the default should not be considered settled on it alone.

### 1.5 Using the allocator ABI fully

`OrtAllocator` is more than `Alloc`/`Free`/`Info`, and the optional slots are
not decoration — two of them carry information we were otherwise inventing.

| slot | what ORT uses it for | ours |
|---|---|---|
| `Alloc` | allocations during `Run` | charged to the **run** role |
| `Reserve` | allocations while **building** a session (since 1.18) | charged to the **initialization** role |
| `Info` | which device this allocator serves | the memory info it was built with |
| `GetStats` | `Limit`, `InUse`, `TotalAllocated`, `MaxInUse`, `NumAllocs`, `NumReserves` | reported from the governor and our counters |
| `Shrink` | release memory held but not in use (since 1.25) | honest no-op: this allocator pools nothing |
| `AllocOnStream` | stream-aware device allocation (since 1.23) | null — this allocator owns host memory, which has no stream |

**`Reserve` is a free `MemoryRole` signal.** ORT documents it as existing so a
custom allocator can separate session setup from `Run`. Session setup is weights
and plan state; `Run` is activations. That is exactly the distinction eviction
ordering needs — weights go before KV because they are immutable and re-readable
from disk — so charging both to one role makes the cheapest thing to evict look
as expensive as the most.

Verified rather than assumed: building a session over the `tiny-llm` fixture
makes **15 allocations, all 15 through `Reserve`**. `AllocationRoles::split()`
is therefore the default; `AllocationRoles::uniform` restores single-role
charging for an allocator where the split does not apply.

**`GetStats` makes governed memory visible through ORT's own interface**, so
tooling that already reads allocator statistics sees it without knowing this
crate exists. `Limit` is what the governor will still grant plus what we hold —
the ceiling as this allocator experiences it, not the machine's.
`NumArenaExtensions` and `NumArenaShrinkages` are *omitted* rather than reported
as zero, because a zero would read as "an arena that never extended" rather than
"no arena".

**`Shrink` is implemented as a no-op that succeeds**, which is what ORT's own
documentation specifies for a non-arena allocator. Implemented rather than left
null because null and "nothing to give" are different answers, and because when
a device-backed allocator lands it *will* have an arena — this is the hook its
pressure response belongs in, and it is the same shape as G3.

### 1.6 One allocator per lifetime, not one allocator

The mistake worth naming: treating "the allocator" as one thing. There are four
kinds of memory here with genuinely different lifetimes, and what unifies them
is the lease contract above — not a shared allocator.

| memory | lifetime | pattern | structure | paged or streamed? |
|---|---|---|---|---|
| activations, workspace | one step | same shapes every step, thousands per step | header + `malloc` (§1.3) | no — freed each step |
| KV cache | per sequence | fixed-size pages, shared, forked, migrated | paged pool | **yes** — device↔host↔disk |
| weights | model lifetime | immutable, huge, re-readable from disk | mmap + residency manager (§3) | **yes** — weight streaming |
| large logically-contiguous buffers | per step or persistent | one address range over scattered pages | `VirtualRange` | **yes** — pages remapped under a stable address |

An arena serves none of the last three: it hands out physically contiguous
blocks with no identity, which is the opposite of what paging needs, and it
would pin weights in RAM, which is the opposite of what streaming needs.

---

## 2. Layer 1: EP Memory (Device-Local)

The `ExecutionProvider` trait exposes raw device memory operations. This is the
lowest layer — purely local, no cross-session awareness, no policy.

**Reference:** `crates/onnx-runtime-ep-api/src/provider.rs`

```rust
pub trait ExecutionProvider: Send + Sync {
    /// Allocate `size` bytes of device memory.
    fn allocate(&self, size: usize, alignment: usize) -> Result<DeviceBuffer>;

    /// Free a previously allocated device buffer.
    fn deallocate(&self, buffer: DeviceBuffer) -> Result<()>;

    /// Copy bytes between host and device, or device-to-device.
    fn copy(&self, src: &DeviceBuffer, dst: &mut DeviceBuffer, size: usize) -> Result<()>;

    // ... other EP methods (execute, supports_op, etc.)
}
```

Every higher layer ultimately calls through these primitives. The EP knows nothing
about weight tiers, budgets, or other sessions.

### 2.1 Kernel scratch/workspace governance audit (#736)

There are two ways a CUDA kernel can obtain device scratch:

- **Governed** — the kernel reports a size through
  `Kernel::workspace_requirement` and the session executor reserves it via
  `ExecutionProvider::allocate_workspace` (a provider-owned allocation transaction)
  *before execution*. This counts against the device authority, so a
  capacity shortfall surfaces as a pre-header **HTTP 429** (`MemoryOverload`)
  through `DriverFailure::from_engine_error`, never as a late 500/OOM.
  Prepare-only planning (#747) sizes the workspace from resolved shapes at
  admission; `MappedGrowthGrant` (#748) grows it transactionally against the
  same authority. Planning and execution size through the *same* helper.
- **Ungoverned** — the kernel calls `CudaRuntime::alloc_raw` (a thin
  `cuMemAlloc`/pool wrapper) directly. These bytes are invisible to the
  authority: under the managed no-spill path (default on native CUDA under #755,
  or an explicit `--vram-limit`) they are the residual
  `activations_bytes=unknown` (#514) and can drive a late device OOM instead
  of a clean 429.

**Measured finding: size from use, not allocation.** Five of six slices found
over-reservation rather than only an ungoverned allocation: IndexShare reserved
unreachable present-K/V staging (#751), GQA reserved `WS_SCORES` outside its f32
reference route (#795), cuBLASLt treated a 32 MiB ceiling as demand although
measured algorithms used 0–96 bytes (#799), GQA packed QKV staging is populated
only when a packed tensor is split (#736), and GQA's query BNSH slot was
unnecessary for unpacked non-RoPE `Sq==1` while its output slot is never needed
for `Sq==1` (#736). The default-domain `Attention` scores were the genuine-use
exception: every route stages fp32 scores, so none reports `NONE` (#736). The
detailed byte accounting remains in the
[site-by-site audit](#cuda-raw-allocation-audit-736-2026-08-10) above.

**Per-slice issue map and a correction to this document (#800/#802).** The
#736 governance epic ran as seven route-conditional slices, each threading a
static signal through the shared sizing helper rather than deleting bytes: the
f32-only GQA `WS_SCORES` (#795), the packed-input-only GQA QKV staging (#806),
the prefill-only staging (#810), and the dense-alias-only default-domain
`Attention` staged K/V (#813) were the over-reservation slices; the
default-domain `Attention` fp32 scores were the one slice where the bytes are
**genuinely needed** on every route (#802). Recorded so the next audit does not
re-derive it: #800 found **this document** had been wrong — it described the
Attention Phase-2a scores as fp16-sized when the kernel sizes them from the
tensor dtype (`elem_size = dtype.element_size()`,
`crates/onnx-runtime-ep-cuda/src/kernels/attention.rs:368`); the audit table and
formulas above now carry `elem_size`, not a fixed fp16 width.

**Audit guidance (design intent, derived from #751, #795, and #799):**

1. Enumerate dispatch routes and buffer reads/writes before classifying the
   allocation; `alloc_raw` identifies the source, not whether that route uses it.
2. Treat constant-sized reservations as suspect: they commonly encode an API
   ceiling, a worst-case shape, or a layout artifact rather than measured use.
3. Find the static route signal — output arity, dtype/shape dispatch, or
   single-call scope in these slices — and thread it through the shared sizing
   helper so planning and execution cannot drift.
4. Do not govern a bypass before making its reservation path-sensitive. The
   naive governed form can convert invisible waste into charged waste; #799
   would have charged five 32 MiB ceilings for algorithms using under 100 bytes.
5. Record a genuine-use result too, so the next audit does not repeat it (#736).

This is admission control, not tidiness: every byte charged against the device
authority tightens committed-granule admission (#745), reducing admissible
concurrency on the multi-request-serving axis measured by #750 and #777.

**Implemented today.** The executor has one central
`is_planned_workspace_node` predicate
(`crates/onnx-runtime-session/src/executor/bindings.rs`) covering QMoE,
IndexShare, Attention cuBLASLt/softmax, GQA (`WS_SCORES`, packed QKV-projection staging,
and BNSH-transpose scratch folded into one composite
reservation), the
default-domain `Attention` score + route-required staged-K/V composite, and the
standard/fused GEMM family
(#747, #751, #753, #795, #799, #736), rather than parallel per-feature checks.
Prepare-only planning tracks and reserves one peak per lifetime class
(`SessionPersistent` and `StepScoped`), so a graph mixing the two governs both
without summing sequential users of the same slot (#753).

**Governed today**

| kernel / node | file · site | byte formula | size class | lifetime | mechanism |
|---|---|---|---|---|---|
| `BlockQuantizedMoE` (QMoE) | `block_quantized_moe.rs` `workspace_requirement` | routing + dequant + GEMM staging over `tokens × experts × hidden` | config-derived (static per model) | session-persistent | #747 prepare-only + #748 grant |
| `pkg.nxrt._private::IndexShare` | `index_share.rs` `workspace_requirement` | selected-token scores plus only the staging actually reachable for the path | prompt/cache dependent | session-persistent | #751 + prepared workspace |
| `com.microsoft::Attention` cuBLASLt/softmax | `attention.rs` `run_attention_blas_softmax` | `align256(batch·num_heads·sq·sk·elem) + 32 MiB` cuBLASLt workspace | prompt-dependent; score matrix is ~256–512 MiB at B=1/H=32/S=2048 | step-scoped | #753 + prepared workspace |
| `com.microsoft::GroupQueryAttention` f32 reference scores | `group_query_attention.rs` `workspace_requirement` | `batch·heads·sq·present_capacity·sizeof(f32)` only on the path that materializes scores | prompt/cache dependent | session-persistent | #795 + prepared workspace |
| `com.microsoft::GroupQueryAttention` packed QKV staging | `group_query_attention.rs` `workspace_requirement` | `align256(B·sq·num_heads·head_dim·elem) + 2·align256(B·sq·kv_num_heads·head_dim·elem)` only when a packed QKV tensor is split | prompt-dependent; ~24 MiB (f32) / 12 MiB (fp16) at B=1/H=32/hd=128/Hkv=8/sq=1024; `NONE` on unpacked/fused-decode routes | session-persistent | #736 + prepared composite workspace (shares the `WS_SCORES` slot) |
| `com.microsoft::GroupQueryAttention` BNSH transpose scratch | `group_query_attention.rs` `gqa_transpose_scratch` / `gqa_workspace_layout` | Q: `align256(B·sq·num_heads·head_dim·elem)` for `sq>1`, packed Q, or RoPE; output: same only for `sq>1`; packed `sq==1` Q overlays packed-Q staging | prompt/route dependent; derived 32 MiB f32 / 16 MiB fp16 at B=1/H=32/hd=128/sq=1024; unpacked non-RoPE decode charges 0, RoPE decode Q-only | session-persistent | #736 + existing prepared GQA composite |
| `Attention` (default domain) scores + staged dense K/V | `standard_attention.rs` `std_attention_workspace_layout` / `workspace_requirement` | scores `B·Hq·Sq·Sk·sizeof(f32)` always; staged K/V each `B·Hkv·present_seq·head_dim·elem` only for reachable dense aliased growth | prompt/cache/route dependent; derived scores ~512 MiB at B=1/Hq=32/S=2048; derived K+V staging 16 MiB f32 / 8 MiB fp16 at B=1/Hkv=8/S=2048/D=128; fixed-capacity append staging 0 | step-scoped (per-call prefill/batched) **and** session-persistent (capture-eligible single-token decode) | #736 + one prepared composite; route-sized through the shared helper |
| `MatMul`, `Gemm`, `MatMulNBits`, `FusedMatMulBias`, `FusedGemm` cuBLASLt scratch | `blas.rs` shared planner; `fused_gemm.rs`, `gemm.rs`, `matmul.rs`, `matmul_nbits.rs` | selected heuristic `workspaceSize`, bounded by the 32 MiB preference ceiling | measured 0–96 bytes on #799 shapes; algorithm dependent | session-persistent shared peak | #799 exact plan/execute helper + prepared workspace |

The Attention **fused** (flash) prefill path uses shared memory only and
allocates no device scratch, so `workspace_requirement` returns `NONE` for it —
the executor reserves nothing (#753). By contrast, the default-domain
`Attention` kernel (`standard_attention.rs`) has **no** flash/shared-memory
route: `attention_row` always stages the fp32 score matrix in global memory, so
every valid dispatch reserves it and none reports `NONE` (#736) — a genuine-use
result, not a missed optimization. Its staged K/V component is separate and
route-conditional: fixed-capacity append/no-past/no-present-output routes add
zero, while dense aliased growth adds disjoint key/value regions in the same
prepared composite. `attention.rs` remains outside #799's
shared cuBLASLt slot because its workspace is concurrent with the score matrix
inside the StepScoped cuBLASLt/softmax composite. The cuBLASLt/softmax route
rejects execution without caller-prepared workspace.

KV layout and residency are a separate contract; use
[KV layout and residency](#kv-layout-and-residency) rather than restating them
in this workspace table (#791).

The authoritative site-by-site raw-allocation table, measured GEMM workspace
result, byte savings, and evidence-selected next slice live in
[CUDA raw allocation audit](#cuda-raw-allocation-audit-736-2026-08-10) above.
They are not repeated here so status and byte formulas have one source of truth.

---

## 3. Layer 2: Weight Residency (Per-Session)

Treats immutable model weights as a three-tier hierarchy within a single session.
This is the design from [WEIGHT_OFFLOAD.md](WEIGHT_OFFLOAD.md), consolidated here.

> **The weight budget is what the KV reservation leaves behind, and it is never
> renegotiated (#857, open).** At load, `engine/load.rs` computes
>
> ```text
> weight_budget = resolved_device_budget − kv_bytes_per_token × max_context
> 6,116,140,442 = 7,726,753,178 − 1,610,612,736     (qwen14b-zp, exact to the byte)
> ```
>
> `max_context` is the model's **declared** `max_sequence_length` (8,192), not what
> the request uses, and `set_weight_residency_budget` is called once. So a 16-token
> run holds **1.611 GB** of device budget for KV it never commits (measured
> committed KV in that run: 402,653,184 bytes) while weights stream **3.94 GB per
> decode step** because they do not fit.
>
> Measured by changing only `max_sequence_length` 8192 → 1024, same weights
> (hard-linked, byte-identical), same binary, same prompt:
>
> | | ctx 8192 | ctx 1024 |
> |---|---:|---:|
> | weight `budget_bytes` | 6,116,140,442 | 7,525,426,586 |
> | `htod_bytes_per_token` | 3,943,690,240 | 1,850,486,784 (**2.13× less**) |
> | `page_ins_per_token` | 372 | 162 |
> | `hit_rate` | 57.09% | 81.31% |
>
> Token IDs byte-identical. So the reservation is genuinely recoverable and
> converts almost 1:1 into reduced streaming. **Shipping a smaller
> `max_sequence_length` is not the fix** — that configuration simply cannot serve
> longer sequences. The reservation exists to guarantee a sequence can reach its
> declared maximum, so the fix is an **elastic** weight budget with a guaranteed
> reclaim path, not a smaller reservation. Note the arena banner's "dynamic
> KV/weight lending" is accurate about the handle pool but overstates the lending:
> KV's *reservation* is deducted up front and never revisited.
>
> Note also the gap to the floor **widened** (1.78× → 2.30×) as the budget grew:
> policy efficiency (#837 item 3) and this budget split are independent and
> multiplicative levers.

### 3.1 Components

```text
ONNX loader / WeightStore
  owns read-only mmaps and validated WeightRef ranges
                 |
                 v
WeightRegionCatalog
  classifies shared tensors and expert subranges; records format/layout/alignment
                 |
                 v
WeightResidencyManager  <---- Resource Governor sub-budgets (Layer 3)
  cold mmap | warm host pages | hot device pages | LRU/heat | in-flight state
                 |
         +-------+--------+
         |                |
         v                v
ExpertStore facade    static layer placement
fused MoE kernels     dense/attention/embedding/lm-head bindings
```

### 3.2 Interfaces

```rust
struct WeightRegion {
    id: WeightRegionId,
    backing: ExternalRange,       // path identity + offset + length
    class: WeightClass,           // Shared or Expert { layer, expert, role }
    representation: WeightFormat, // f16, int4, MXFP4, IQ*, ...
    alignment: usize,
    transfer_page_bytes: usize,
}

trait WeightResidencyManager {
    /// Acquire a lease on a weight region. The lease pins the region in its
    /// current tier, preventing eviction until dropped.
    fn lease(&self, request: WeightRequest) -> Result<WeightLease>;

    /// Speculatively begin loading a weight region toward a warmer tier.
    fn prefetch(&self, request: WeightRequest);

    /// Report observed expert routing for heat-based admission.
    fn observe_routes(&self, layer: usize, experts: &[u32]);

    /// Current residency state for monitoring/debugging.
    fn usage(&self) -> WeightResidencySnapshot;
}

trait ExpertStore {
    /// Ensure the given experts are resident on `target` device.
    /// Returns a lease that pins them until dropped.
    fn ensure_resident(
        &self,
        layer: usize,
        experts: &[u32],
        target: WeightTarget,
    ) -> Result<ExpertLease>;
}
```

A lease contains stable mapped, host, or device views plus any readiness fence. Its
lifetime prevents eviction. Device leases remain live until stream completion, not
merely until kernel launch returns.

### 3.3 Tier Semantics

#### Cold: Read-Only mmap Backing

- Canonical bytes are ONNX external data and remain immutable.
- A cold hit returns a checked subrange of the existing mmap.
- CPU direct-compressed kernels may consume that range without a host copy.
- Clean mapped pages can be discarded after use; strict budget reporting must
  distinguish owned host-cache bytes from OS page-cache/RSS.

Inline initializers are acceptable for small shared tensors, but offloadable expert
pools must use external data.

#### Warm: Bounded Host RAM

Warm entries are optional derived copies of canonical packed pages:

- pageable aligned pages for CPU reuse;
- pinned pages for repeated H2D transfer;
- optional CPU-prepacked or dequantized panels only when their expanded byte cost is
  charged to the host budget and measured reuse justifies it.

The warm cache uses byte-based LFRU admission with hysteresis, not entry count. A miss
always falls back to mmap, so a zero-byte host cache remains functional.

#### Hot: Bounded Device VRAM

A device entry is an EP-owned allocation containing either canonical compressed bytes
or an explicitly versioned device-prepacked representation. It is keyed by
`(region, representation, device)` and charged at actual allocated bytes. Eviction is
legal only when no lease or transfer owns the entry. Failed speculative prefetch must
not displace a leased or demonstrably hotter entry.

On a fully resident plan, entries are pinned for the session and the manager collapses
to stable pointer lookup.

### 3.4 Expert Paging and Batching

For one admitted token batch:

1. Run the model-exact router and compute exact top-k IDs and aggregation weights.
2. Union selected expert IDs across all token rows.
3. Group rows by expert and compute token counts.
4. Ask `ExpertStore` for a residency plan under the current tier budgets.
5. Execute resident experts together; process the remainder in bounded waves/tiles.
6. Scatter and combine with the original aggregation weights.
7. Release CPU leases immediately and device leases after completion fences signal.
8. Record routes, bytes, stalls, and reuse for future admission/prefetch.

**Expert is the policy unit; page/tile is the capacity unit.** A whole expert is
convenient for heat and LRU decisions but may itself exceed free RAM/VRAM. Store each
expert contiguously, then divide its FC1/FC2/FC3, scale, zero-point, and bias ranges
into page-aligned transfer tiles.

- **Admission:** choose experts by heat/priority.
- **Transfer:** move bounded pages/tiles.
- **Compute:** consume direct compressed blocks or double-buffered panels.
- **Atomicity:** a logical expert lease groups all companion ranges required by the
  current kernel wave; it does not imply the whole expert is copied at once.

### 3.5 Residency Policy

> **Measured facts about the CUDA weight-residency policy (2026-08-13). Read these
> before changing admission or eviction — two of them cost a full investigation each.**
>
> **1. Decode correctness does *not* depend on eviction order (#888/#892).** Default
> LRU, MRU (reverse recency), and smallest-first all produce **byte-identical tokens**,
> the last driven to 10,816 page-ins with the count hit rate at 22%. An earlier
> speculation that "the scan-resistant recency discipline is load-bearing for
> correctness" is **refuted** — recency is load-bearing for *hit rate* only.
>
> **2. But evicting and re-admitting large stable-slot residents *does* corrupt output.**
> A byte-aware policy (#886) silently collapsed greedy generation 16 → 3 tokens whenever
> offload actually engaged, with **and without** CUDA graph capture. The corruption
> tracks the **retain flip**, not the reorder — isolated by a probe that changes only the
> eviction victim while keeping the shipped always-bypass decision. It is not captured-VA
> baking (graph-OFF corrupts too) and not a copy/compute fence (a full drain of both
> streams before every fill does not fix it). The exact value-corruption line is **not**
> isolated; settling it needs granule-level checksums across steps, and
> `compute-sanitizer` is unavailable on this box.
>
> **Design consequence — FALSIFIED 2026-08-14 (#944/#945).** This entry previously
> said a **static** hot set — retain once, never evict, never re-admit — *provably does
> not exercise the corrupting path*. That is **false**. #944 pinned a single weight,
> never evicted and never re-admitted it, and decode corrupted with the identical #886
> signature: three correct tokens, then generation stops. Pinning is not a safety
> property.
>
> What #944 established instead, and it is a far better lead than the claim it replaces:
> the trigger is **one specific tensor** — key 919, 389,283,840 B = `152064 × 5120 × 0.5`,
> the **int4-quantized lm_head / vocabulary projection**. Its own int4 scales (key 920,
> ~1/8 the size, same layer, adjacent key) pinned alone are **safe**, as is a 35 MiB block
> weight, as is pinning 67 tensors totalling 2.371 GB chosen by size threshold — the last
> of which forces *strictly more* evict-and-re-admit (`htod` +11.8%, `page_ins_per_token`
> 321 → 375) and stays byte-identical. **Churn mass is not the trigger; tensor selection
> is.** The threshold rule is safe only because it structurally never reaches 919, which
> is the last large tensor touched each step. CUDA graph is ruled out (corrupts with
> `ONNX_GENAI_CUDA_GRAPH=0`).
>
> That lm_head is the tensor also explains the *shape* of the failure, which no previous
> hypothesis did: it is the only weight that computes token identity, so everything
> upstream can be exactly right and the tokens still wrong — and a stale logits projection
> selecting EOS produces "three correct tokens then stop" rather than degenerating output.
>
> **Consequences for what rests on this.** #892's localisation (the corruption is
> *evicting and re-admitting* large stable-slot residents) is **incomplete** — it may be
> *a* corrupting path, it is not the only one. #912's hybrid safety argument invoked the
> static-hot-set claim; the hybrid's own measurements remain valid, but that particular
> justification for them does not.
>
> **Retained-page staleness — FALSIFIED 2026-08-14 (#945).** The leading hypothesis was
> that key 919's retained page is filled once and then goes stale (an incomplete fill, or
> a device copy silently invalidated) while the residency cache reports a hit. Three
> hardware experiments on `qwen14b-zp`, all env-gated and off on the shipped path, kill it:
>
> 1. **Granule checksums (experiment 2/3).** 919's 371 MiB device copy is hashed per
>    2 MiB granule on admission and re-hashed on every decode step. All **186/186 granules
>    are byte-identical to admission on every step of a run that still collapses to 3
>    tokens** — the probe's per-step full-device sync did *not* mask the bug. Since nothing
>    diverges, there is no offset to bisect (experiment 3 is subsumed: no within-tensor
>    divergence exists).
> 2. **Forced re-fill (experiment 1, the decisive one).** Re-copying the correct host
>    source into the *same* resident VA every single step (never evicting or re-admitting)
>    **does not prevent the collapse** — still 3 tokens. The fault is not in the retained
>    page's content.
> 3. **Cross-generation isolation — the actual reframe.** With `--warmups 0`, pinning 919
>    yields the **full byte-identical 16-token reference stream**. The first generation
>    with 919 retained is correct; a *subsequent* generation collapses (reproduced on the
>    measured path too: `--warmups 0 --runs 2` gives run 1 = 16 tokens, run 2 = 3). The
>    #944/#945 reproduction runs an implicit warmup, so the observed collapse is the
>    **second** generation — not a page that "goes stale as the run proceeds".
>
> **Mass/size is not the trigger (experiment 4).** 919 (389,283,840 B) is a unique ~8×
> size outlier — the next-largest tensor is 35 MiB, so no single ~371 MiB non-projection
> tensor exists to use as the control. Pinning **eleven** 35 MiB non-projection tensors
> totalling **exactly 389,283,840 B** (identical to 919) across two generations is
> **byte-identical**, as is #944's 2.4 GB threshold arm. Retaining ≈371 MiB — or 2.4 GB —
> of non-projection weight across generations is safe; retaining the lm_head projection
> specifically is not.
>
> **What the evidence supports now.** The trigger is retaining key 919 across generations,
> and the fault manifests while 919's own bytes stay perfectly correct. So the mechanism
> is a **cross-generation interaction of the retained stable-slot VA** (the #716 stable-slot
> machinery engages only for retained keys) with per-generation setup (re-prefill / KV
> reallocation under "dynamic KV/weight lending"), **not** the page content. Remaining
> candidates: (a) 919's stable-slot reservation aliases a gen-2 KV/activation buffer, so
> *that* buffer is corrupted (919 stays MATCH because a read-only weight is never written);
> (b) a consumer-side stream/pointer assumption that holds when 919 streams fresh each step
> but is violated once it is a persistent slot, exposed only after the first generation's
> teardown. Not yet pinpointed to a line; `compute-sanitizer` is unavailable on this box.
>
> What survives unchanged: any **dynamic** scheme that churns large weight pages (#866's
> elastic reclaim, #750 admission, any future byte-aware policy) **must assert token
> identity rather than assume it** — and so must any static one.
>
> **Default-path safety is by luck, not by construction — 2026-08-14 (#945 round 2).**
> This entry previously ended "the default size-blind path is safe because it never
> retains large tensors, so the buggy path is unreachable." That is **not a safety
> property**. The size-blind `StableResident` policy has **no rule** against retaining key
> 919; 919 bypasses today only because it is the **last** large tensor touched each step,
> so arrival-order first-fit spends the budget before reaching it (#944). That is an
> accident of arrival order, this budget, and this card. Measured on `qwen14b-zp`:
>
> - **Raising the weight budget cannot retain 919 on this 8 GB card.**
>   `ONNX_GENAI_WEIGHT_OFFLOAD_DEVICE_BYTES` raised to 6.5 GB: 919 still bypasses
>   (`retained_page_ins=0 bypass_page_ins=16`), baseline byte-identical. Raising the
>   physical ceiling toward holding the full 8.33 GB weight set (`ONNX_GENAI_VRAM_LIMIT`
>   0.97 / 8 GiB) **OOMs at model load** — the full weight set never fits, and 919 is
>   touched last, so natural clean-fit retention of 919 is *physically unreachable here*.
>   The default's safety on this box rests on the **VRAM ceiling**, not the policy.
> - **A non-pin residency policy that retains 919 reproduces the corruption identically.**
>   `ONNX_GENAI_WEIGHT_OFFLOAD_BYTE_AWARE=1` (retains the largest tensors by evicting
>   smaller residents; no `PIN_KEYS` allow-list) retains 919 (its 389 MiB drops out of the
>   bypass set: total `bypass_bytes_per_step` falls *below* 919's own size) and collapses
>   with the **same cross-generation signature** — run 1 byte-identical, run 2 diverges
>   ("native decode was not deterministic across measured runs"). So the collapse is **not**
>   an artifact of the `PIN_KEYS` instrument: a residency *policy* that retains 919
>   corrupts too.
>
> **Consequence, stated loudly:** any of a **larger device budget**, a **bigger card**,
> #866's **elastic budget** freeing weight space as KV occupancy falls, a **smaller model**
> that fits, or a **different layer order** that puts the projection earlier in the walk
> could make the shipped default retain 919 with **no knob set** — and users would then hit
> **silent** corruption (three correct tokens then a stop, no error). The default must
> assert token identity, not rely on the VRAM ceiling.
>
> **Two fix hypotheses eliminated (#945 round 2).** Both the `#888` fill-time drain
> (`ONNX_GENAI_WEIGHT_OFFLOAD_SYNC_BEFORE_FILL=1`) and a new reused-slot-bypass retain
> control (`ONNX_GENAI_WEIGHT_SLOT_BYPASS_RETAIN=1`, keep a re-requested slotted key
> resident instead of re-bypassing it) leave the corruption intact under both `PIN_KEYS=919`
> and byte-aware. The `#888` `stable_slot`/residency disagreement fires on every corrupting
> run and is a reliable **symptom**, but neither closing that disagreement at re-admission
> nor fencing the fill fixes decode — so the damaging event is the **earlier eviction** of
> a slotted key's physical granules (returned to the shared pool and re-mapped under the
> forced large retention), not the re-admission bookkeeping or the fill fence. The exact
> corruption line is still **not** isolated; `compute-sanitizer` / `nvcc` are unavailable
> on this box (NVRTC only), which continues to block the write-after-read localisation on
> the shared granule pool.
>
> **3. The residency gap is an *admission* problem, not an eviction problem
> (#837/#886).** ~90% of the recoverable 1.158 GB/step is bypass traffic: 11% of
> page-in events carrying **44.6% of streamed bytes**, because `StableResident` bypasses
> a tensor when `!can_fit(bytes)` (`weight_paging.rs`), which is *arrival-order
> first-fit*. Small tensors (avg 7.8 MB retained) win the free budget; large projections
> (avg 49.9 MB) then fail `can_fit` on every subsequent step and re-stream forever,
> **never entering the eviction population at all**. That is the mechanical reason an
> eviction reorder cannot close the gap — it cannot promote a tensor refused admission.
>
> **4. Judge policy on the byte-weighted hit rate.** The count-based rate weights a
> 10 KiB norm like an 11 MiB projection: raising the budget once moved `hit_rate`
> 57.09% → 81.31% while the gap to the streaming floor **widened** 1.78× → 2.30×.
> `GlobalOffloadStats::byte_hit_rate()` exists for this (#869).
>
> **Open (#893):** MRU measured *better* than the shipped LRU on `qwen14b-zp` —
> page-ins 3,008 → 2,160, `byte_hit_rate` 70.16% → 79.15%, byte-identical — which is
> plausible since a cyclic layer scan is the textbook LRU pathology (#723 measured plain
> LRU at 0 hits / 6,936). Not acted on: one model, one budget, and favourable.

- Shared attention, router, normalization, embeddings, and other dense weights have
  higher base priority than routed experts because they are touched predictably.
- Expert admission combines frequency, recency, bytes, measured load cost, and tokens
  served while resident. Use hysteresis to avoid ping-pong.
- A page used by an in-flight kernel or transfer is non-evictable.
- Derived dequantized/prepacked entries are disposable and never the sole copy.

### 3.6 Cache Policy and Prefetch

Track, per layer and expert:

- frequency and last-use step;
- bytes and current tier;
- load latency by source tier;
- in-flight/pinned/leased state;
- prefetch hit/miss/waste;
- tokens served while resident.

Default admission should be LFRU-like with hysteresis. Prefetch sources, ordered from
least speculative to most speculative:

1. exact routes already computed for the current fused op;
2. union of routes across the admitted batch;
3. recent per-layer heat;
4. predicted next-layer routes.

Prediction must be optional and budgeted. It must not evict a leased expert or a
demonstrably hotter resident expert merely to chase a weak prediction.

### 3.7 The CPU path holds a dequantised f32 copy, and nothing checks whether it fits

Measured 2026-08-14 on a 20-CPU / 63.8 GiB Windows box, CPU-only native build
(`--no-default-features --features native-backend`), peak `PeakWorkingSet64`
sampled to process exit.

The CPU `MatMulNBits` kernel keeps a **session-resident** dequantised f32 copy of
the weights (`weight_nk: OnceLock<Vec<f32>>`), built on the first `m == 1` decode
step. The original packed int4 stays resident alongside it — added, not swapped.

qwen2.5-0.5b int4, 353 MB on disk:

| tokens generated | peak working set | ratio |
|---|---|---|
| 1 (prefill only, cache not yet built) | 982 MB | 2.87× |
| 4 | 2,752 MB | **8.05×** |
| 20 | 2,751 MB | 8.04× |

Flat with token count, so this is a one-time resident materialisation rather than
a per-token or prefill-only spike. 8.05× is exactly int4 → f32.

> Historical implementation snapshot: the packed-cache inventory and dispatch
> conditions below describe the original experiment. In particular, `mlas_packed`
> and the MLAS integration have since been removed; these measurements and code
> excerpts do not describe the current native cache inventory.

**Partly a deliberate trade, but the trigger is a coverage gap.** `matmul_nbits.rs`
carries several packed paths (`packed_int4_weight`, `packed_int4_n16_weight`,
`packed_kai_qsi4_weight` for ARM SDOT, `packed_u8_weight`, `mlas_packed`), and the
first branch of the decode dispatch is a **zero-copy borrowed int4 kernel** that
reads packed weights in place with no expansion at all.

That branch is gated on the **presence of a `zero_points` input**:

```rust
if self.bits == 4 && self.accuracy_level == 0 && !self.weight_prepacked
    && group_indices.is_none()
    && let Some(zero_points) = zero_points     // fails for symmetric models
```

So **symmetric** int4 — whose zero point is the implicit midpoint and needs no
input — falls past every packed path into the f32 cache. `borrowed_affine_int4_matmul`
and its aarch64 NEON-dot sibling are the only borrowed int4 kernels, and there is
no symmetric variant. The mathematically *simpler* case gets the most expensive
fallback (#979).

The table below is a comparison of the two code paths as a user meets them, not
of two quantisation schemes on their merits:

| model | on disk | peak WS | ratio | decode |
|---|---|---|---|---|
| qwen05b-q4 (**symmetric**, 3 inputs) | 353 MB | 2,752 MB | 7.80× | **105.4 ms/tok** |
| qwen2.5-0.5b-q4_0 (**asymmetric**, 4 inputs) | 362 MB | **430 MB** | **1.19×** | 248.5 ms/tok |

Note the direction: the model that expands 8× is the *symmetric* one. Naming is
not a reliable guide here — `qwen14b-zp` is symmetric despite the `-zp` suffix.

**The gap is closable losslessly.** Adding a constant `zero_points = 8` tensor —
a mathematical identity for 4-bit symmetric weights — moves the model onto the
borrowed path with **byte-identical output over 64 tokens**:

| model | peak WS | ratio |
|---|---|---|
| qwen0.5b symmetric, as shipped | 2,753 MB | 7.80× |
| + constant `zero_points = 8` | **452 MB** | **1.28×** |
| qwen14b symmetric, as shipped | ~66 GB (pages) | ~8× |
| + constant `zero_points = 8` | **8.24 GB** | **0.99×** |

Contrast with `accuracy_level = 4`, which reaches a *different* packed path and
also cuts footprint (2,752 → 1,313 MB) but **diverges** on a long prompt: it is
int8-activation compute, and this codebase's own comments call ORT's
int8-activation path "fast-but-wrong". Those two levers are not
interchangeable — one is lossless, the other buys memory with accuracy. A budget
may take the first automatically; it must never take the second without the user
asking.

So the cache buys ~2.4× decode for ~8× footprint.

**The defect is that the trade is taken unconditionally.** Its value inverts
violently with fit:

- Fits: worth ~2.4×.
- Does not fit: 8.33 GB of int4 becomes ~66 GB, the box pages, and decode collapses
  to ~102 s/token — roughly **50× worse** than not caching. This is the whole of the
  14B cliff recorded in #959, and it is neither a kernel nor a threading problem.

Two consequences for everything above in this chapter:

1. **`total_weight_bytes` is not the resident size.** It reports the on-disk int4
   figure (8,330,595,870 for the 14B) while the session resides at ~8× that for
   asymmetric models. Every fit/no-fit verdict, and the KV budget derived from
   "capacity minus weights", is computed against a number 8× too small.
2. **Enforcing a memory limit (#955) would therefore enforce the wrong number.**
   Truthful accounting is upstream of enforcement, not parallel to it.

Tracked in #971. The intended fix is to make the cache a governed decision — take
it when the expanded footprint fits the budget, fall back to on-the-fly
dequantisation when it does not, and report which was chosen — rather than removing
it (which would cost 2.4× on every model that does fit).

**Workaround available today:** add a constant `zero_points = 8` tensor to every
`MatMulNBits` node. It is a mathematical identity for 4-bit symmetric weights, the
output is byte-identical, and it moves the model onto the borrowed zero-copy path:
1.28× instead of 7.80× on the 0.5B, and a measured **8.24 GB instead of ~66 GB**
on the 14B. The cost is the tensor itself, `N × ceil(block_count/2)` bytes per
node — about 138 MB for the 14B, ~1.6% of the model.

An earlier revision of this section recommended "use symmetric quantisation
rather than zero-point". That was **wrong and backwards**: it was inferred from
model directory names rather than from the graphs, and symmetric is the case that
expands. Corrected here rather than silently edited, because the wrong version was
acted on.

**Not established:** whether the expansion is f32 for every tensor (8.05× is
consistent with it, but was derived from a whole-process peak, not per-tensor);
and why ORT's own CPU path also peaks at 5.9× on the same model.

### 3.7.1 MLAS SQNBit packing is a second full copy, and the ledger cannot see it
The f32 cache is not the only unaccounted weight expansion on the CPU path. Routing
`MatMulNBits` int4 nodes to MLAS SQNBit (PR #1027) is a large decode win and a large
memory regression at the same time, and only the first half was being reported.

Measured on the RTX 4060 laptop box (20 logical CPUs, 68.5 GB RAM, AVX2 + FMA +
F16C + AVX-VNNI, no AVX-512), same binary toggled with
`ONNX_GENAI_CPU_MM_MLAS_QNBIT=0/1`, `--backend native`:

Historical flag notice: `ONNX_GENAI_CPU_MM_MLAS_QNBIT` has been removed and is not implemented in the current tree. The preceding settings describe only the original experiment, not an active runtime API.

| model | borrowed path | MLAS route | decode |
| --- | --- | --- | --- |
| qwen05b-symzp (367 MB weights) | 380 MB peak | 993 MB peak | 146 → 54.4 ms/token |
| qwen14b-symzp (8.55 GB weights) | 8.17 GB peak | **25.5 GB peak** | not isolated |

The packed buffer is flat across 2/4/8/16 threads, so it is not per-thread sharding.
It is a private copy of the weights, packed to roughly 2× the int4 bytes, held
**beside** the still-resident mapped file rather than replacing it. Generated text is
byte-identical either way, and the one-time pack costs ~1.05 s on the 0.5B — repaid
after about 11 tokens, so the speed case is genuine.

Two lessons, both instances of the same recurring defect:

- `resident_f32_cache_bytes` read **0** in both modes. The field exists, it is
  printed on every load, and it does not observe MLAS's allocation at all. A memory
  ledger that only counts the one expansion we already knew about will keep
  reporting zero while the process triples.
- The PR argued "#979 is preserved" from `weight_nk` staying empty. That is a proxy
  for the footprint, not the footprint. A regression test asserting that a field
  stays empty passes straight through a different allocation of the same bytes.

The policy this implies is the same one §3.7 asks for: the route must be **admitted**
against the budget, exactly like the f32 cache, and must decline to the borrowed path
when the packed buffer does not fit. A 2.7× decode win is worth taking on a machine
with headroom and is not worth 17 GB on a machine without it — which of those applies
is a runtime question, so it cannot be answered by a compile-time gate.

**Resolved (#1051).** The route is now admitted through the same
`f32_weight_cache_admitted` verdict as the f32 cache, and declines to the borrowed
zero-copy path when it does not fit. Measured after the fix, same box and method:

| model | config | peak RSS | accounted | admitted |
| --- | --- | --- | --- | --- |
| qwen05b-symzp | `QNBIT=0` | 390 MB | 0 | true |
| qwen05b-symzp | `QNBIT=1` | 1002 MB | 603.6 MB | true |
| qwen14b-symzp | `QNBIT=1`, default ceiling | **8189 MB** | 16.7 GB | **false** |

On the 0.5B the accounted/measured ratio is **0.99**. On the 14B the plan states
honestly what the route would cost, declines, and lands at 8.0 GB rather than
25.5 GB — preserving the §3.7 result that makes that model runnable at all.

Two details of the root cause are worth keeping, because both are traps that will
recur:

- **The packed buffer retains an owned copy of the scales** (~+25%), so its cost is
  not `sqnbit_packed_b_size` alone.
- **The executor's `KernelCache` is shape-keyed**, so a `MatMulNBits` node is
  instantiated separately for prefill (`m > 1`) and decode (`m == 1`), and **each
  instantiation packs its own full copy** — a factor of 2 that no per-node model of
  the allocation will predict. It was found by counting: 169 boundaries packed 169
  buffers on a 1-token run and 338 on a 48-token run.

1.25 × 2 = 2.5, which is the discrepancy the first accounting attempt showed (it
reported 247 MB where the true steady-state growth was ~592 MB). **Under-reporting
is worse than not reporting**: a ledger that reads 0 is obviously blind and gets
caught, while one that reads 40% of the truth passes the admission check and then
overruns the budget. Deduplicating the packed buffer across the two shape-keyed
instantiations would roughly halve the cost (14B: 16.7 GB → ~8.4 GB), which would
likely flip that model from declined to admitted; that is tracked as follow-up
work, correctly sitting behind honest accounting rather than in front of it.

---

## 4. Layer 3a: DeviceGovernor (Per Compute Unit — Exclusive Memory)

The DeviceGovernor is the engine-level byte-budget authority for a single
accelerator's **exclusive** memory (GPU VRAM, NPU on-chip SRAM, etc.).
**CRITICAL: there is exactly one DeviceGovernor per DEVICE, not per session.**
It is shared across all sessions on that device.

### 4.0 Ownership Model

```rust
/// Process-level singleton that owns all governors.
/// Constructed once at process startup, lives for the process lifetime.
pub struct MachineRuntime {
    host: Arc<dyn HostGovernor>,
    devices: Vec<Arc<dyn DeviceGovernor>>,
    topology: MemoryTopology,
}

/// Process-unique identity for one physical allocation. IDs are allocated
/// monotonically with checked exhaustion and are never reused while any handle,
/// alias, or outstanding operation can reference them.
#[derive(Clone, Copy, Hash, Eq, PartialEq)]
pub struct PhysicalAllocationId(u64);

pub struct DeviceAllocation {
    pub id: PhysicalAllocationId,
    pub size: usize,
    pub device: LocalDeviceId,
    lease: AllocationLease,
}

pub struct HostAllocation {
    pub id: PhysicalAllocationId,
    pub size: usize,
    pub class: HostMemoryClass,
    lease: AllocationLease,
}

pub enum HostMemoryClass {
    Pageable,
    PinnedDma,
}

/// Sessions do not own governors. They hold budget leases.
pub struct SessionBudgetLease {
    device: LocalDeviceId,
    vram_reserved: usize,
    host_reserved: usize,
    /// Dropped on session end → budget returns to pool.
    _guard: LeaseGuard,
}
```

**Ownership rules:**

- `MachineRuntime` is a process-level singleton (one per server process). It owns
  all `DeviceGovernor` and `HostGovernor` instances directly.
- Sessions request a `SessionBudgetLease` from the governor, not direct access to
  the governor's allocation primitives. The lease represents a reserved portion of
  the device's budget.
- **Single-process deployment:** `MachineRuntime` owns everything directly. The
  existing `EngineResourceGovernor` becomes a facade that delegates to the
  `MachineRuntime`'s `DeviceGovernor` for the relevant device.
- **Multi-process (future):** Would require shared-memory coordination or a
  dedicated governor process — deferred to Phase 4.
- The governor enforces limits; sessions cannot exceed their lease. Every allocation
  is charged to both the physical pool (governor-level) and the session lease.

> **Mapping to DESIGN.md §26.11:** The `ResourceGovernor` described in §26.11
> corresponds to what is now called `DeviceGovernor`. The §26.11 interfaces,
> reconfigurability semantics, and error contracts remain canonical; this section
> refines scope to **device-exclusive memory only**. The `host_ram_limit` and
> `disk_spill_limit` fields of `ResourceLimits` are delegated to the
> `HostGovernor` (§5).

### 4.1 DeviceGovernor Scope

The DeviceGovernor owns **only** resources exclusive to one compute unit:

| Resource | Example | Owned by |
|---|---|---|
| Accelerator VRAM | GPU HBM, NPU SRAM | DeviceGovernor |
| Host RAM (shared) | DDR for offload, staging | HostGovernor (§5) |
| Disk spill (shared) | SSD cold tier | HostGovernor (§5) |

### 4.2 User-Facing Limit Model

The device-memory limit is expressible three ways — absolute bytes, fraction, or auto:

```rust
#[derive(Debug, Clone, Copy)]
pub enum ResourceLimit {
    Bytes(u64),
    Fraction(f32),   // of detected tier capacity
    Auto,            // sane default (90% VRAM)
}
```

The `ResourceLimits` struct splits across governor layers:

```yaml
serving:
  memory:
    limits:
      # DeviceGovernor (per device — exclusive memory)
      vram_limit: "8GiB"          # or fraction or auto

      # HostGovernor (per machine — shared across all devices)
      host_ram_limit: "16GiB"
      disk_spill_limit: null
```

### 4.3 Live Reconfigurability

```rust
impl DeviceGovernor {
    pub fn set_vram_limit(&self, limit: ResourceLimit) -> Result<ReconfigureOutcome, ResourceError>;
    pub fn snapshot(&self) -> DeviceSnapshot;
}
```

Limits can change mid-session without restart. The governor holds limits behind
`ArcSwap<ResolvedLimits>` for lock-free reads on the hot admission path;
`reconfigure` serializes writers with a mutex.

### 4.4 Cross-Session Invariant

```rust
// Invariant checked on every reconfigure:
//   sum(session.max_pages or actual) ≤ budget.total_pages
//   interactive_reserve = round(reserve_fraction × budget.total_pages)
//   every per-session cap ≤ budget.total_pages − interactive_reserve
```

A single runaway session cannot blow the device's VRAM budget — all allocations go
through the same `can_allocate` gate, which the DeviceGovernor bounds in bytes.

### 4.5 Tiered Eviction on Lowering

When a VRAM limit is lowered below current usage, the DeviceGovernor drives
existing eviction tiers in order:

1. Drop **background** sessions' KV (cheap to re-prefill).
2. Offload **paused standard** sessions' KV to the warm tier — **requesting host
   RAM quota from HostGovernor** (§5) before copying.
3. Preempt **running standard** sessions (recompute from last checkpoint on resume).
4. **Interactive** sessions and `interactive_reserve` are touched last.

The eviction sequence follows a two-phase protocol:

**Phase 1 (reversible):** Mark candidate pages/experts for eviction, reduce soft
ceiling. Reserve destination-tier capacity (host RAM or disk) via HostGovernor. If
any reservation fails, unmark all candidates and restore the soft ceiling. No data
has moved yet.

**Phase 2 (commit):** Actually evict/copy marked data to the reserved destinations.
Once commit begins, partial progress is acceptable — some pages may be evicted while
others are still in flight. The invariant is that `sum(usage) ≤ ceiling` holds at
the END of the sequence, not at every intermediate point. After all evictions
complete, the new ceiling is published to sessions.

**Failure semantics:** Eviction is NOT transactional in the database sense. The
guarantee is: if Phase 1 (planning/reservation) fails, the ceiling reverts and no
side effects occur. If Phase 2 (execution) fails partway through, the old ceiling
remains advertised, but completed reclaim actions (KV already dropped, data already
offloaded) are irreversible and reported in the outcome. The API returns
`ReconfigureOutcome` which lists all completed reclaim actions regardless of
overall success or failure.

If the target cannot be met after exhausting all tiers, the governor returns
`ResourceError::CannotSatisfyLoweredLimit` with the list of actions already taken.

**Offload flow (DeviceGovernor → HostGovernor interaction):**

```text
GPU 0 VRAM full → DeviceGovernor: "need to evict to host"
    → MemoryTopology: transition_to_host(source_allocation, priority, deadline)
    → discrete: await charged HostAllocation, copy_async, publish, release source
    → unified: reclassify the same PhysicalAllocationId, no copy
    → caller receives the committed HostAllocation
```

### 4.6 VramBreakdown

The DeviceGovernor decomposes device memory usage into trackable components:

```rust
pub struct VramBreakdown {
    pub model_weights_bytes: u64,      // dense weights
    pub hot_expert_cache_bytes: u64,   // hot expert cache (from ExpertStore)
    pub kv_cache_bytes: u64,           // KV cache pages
    pub activations_bytes: u64,        // peak activation working set
    pub ort_overhead_bytes: u64,       // arena / session / EP overhead
    pub total_bytes: u64,
}
```

**Constraint:** `dense_weights + hot_expert_cache + kv_cache + activations + overhead ≤ ceiling`

### 4.7 Sub-Budget Coordination: KV vs Expert LRUs

Independent KV and expert LRUs must not race for the last bytes. The DeviceGovernor
assigns coordinated sub-budgets and can rebalance them with hysteresis:

```text
VRAM ceiling = resident shared weights
             + hot expert/device cache
             + KV cache
             + activations and routing scratch
             + EP/runtime overhead
```

Both the `WeightResidencyManager` and KV cache manager receive sub-budgets from
the DeviceGovernor and return usage. On lowering a live limit: cancel speculative
reservations, evict unleased weight pages, demote KV, reduce batch/scratch, and
return an actionable minimum-working-set error if still impossible.

> See [DESIGN.md §26.11](../architecture/DESIGN.md) for the full governor design including
> config surfaces (YAML + Rust API + Python), error experience
> (`ResourceError` with what/why/how), and implementation status.

> See [DESIGN.md §43.2](../architecture/DESIGN.md) for the declaration that expert weights
> are "not KV cache" and the rationale for separate APIs with shared concepts.

### 4.8 Config Surface

**YAML** (device-specific limits in the `memory:` block):

```yaml
serving:
  memory:
    limits:
      vram_limit: "8GiB"            # absolute; or "0.9" (fraction); or "auto"
      allow_runtime_override: true   # permit live reconfigure via API
    interactive_reserve_pct: 20
    eviction_policy: priority_then_lru
```

**Rust:**

```rust
let engine = GenAiEngine::load(model, EngineConfig { limits, .. })?;
engine.device_governor(device_id).set_vram_limit(ResourceLimit::Bytes(6 << 30))?;
let snap = engine.device_governor(device_id).snapshot();
```

**Python:**

```python
engine.set_vram_limit("6GiB")          # default device
snap = engine.resource_snapshot()       # dict: per-tier used / limit / headroom
```

### 4.9 Error Experience

```rust
pub enum ResourceError {
    VramOverBudget {
        requested_bytes: u64,
        limit_bytes: u64,
        available_bytes: u64,
        breakdown: VramBreakdown,
        tier: Tier,
        suggestions: Vec<Remedy>,
    },
    CannotSatisfyLoweredLimit {
        requested_limit_bytes: u64,
        floor_bytes: u64,
        breakdown: VramBreakdown,
        reclaimable_bytes: u64,
        suggestions: Vec<Remedy>,
    },
    SessionLimitExceedsGlobal {
        session: SessionId,
        requested_pages: usize,
        global_pages: usize,
    },
    HostQuotaDenied {
        device: LocalDeviceId,
        requested_bytes: u64,
        host_available_bytes: u64,
        suggestions: Vec<Remedy>,
    },
}
```

---

## 5. Layer 3b: HostGovernor (Per Machine — Shared Memory)

The HostGovernor is the machine-level authority for **shared** memory resources
that all devices on a single physical host contend for. There is exactly **one
HostGovernor per machine**, regardless of how many devices it has.

### 5.1 Why a Separate Governor?

Host RAM and disk are **shared across all devices** on the same machine:

- When GPU 0 offloads weights from VRAM → host RAM, it uses the same physical
  DDR that GPU 1-7 also use for offload.
- If 8 independent DeviceGovernors each manage `host_ram_limit` independently,
  each thinking it has 25% of host RAM, they collectively claim 200% and OOM.
- Pinned memory pools, DMA staging buffers, and disk spill paths are
  machine-global OS resources.

The HostGovernor provides a **single source of truth** for shared memory.

### 5.2 HostGovernor Interface

```rust
trait HostGovernor: Send + Sync {
    /// Request host RAM pages for offload (VRAM → host).
    /// `device` is a local ordinal — HostGovernor is per-machine, so local
    /// identification suffices. In distributed contexts, ClusterCoordinator
    /// maps `GlobalDeviceId` → `(ClusterNodeId, LocalDeviceId)` before dispatching
    /// to the appropriate node's HostGovernor.
    ///
    /// This call briefly locks the ledger and returns immediately. The Future
    /// resolves either to an allocation already charged to the ledger or to an
    /// error; a wakeup without a reservation is never exposed to callers.
    fn request_host_pages(
        &self,
        request: HostPageRequest,
    ) -> PressureTicket;

    /// Release previously granted host pages.
    fn release_host_pages(&self, alloc: HostAllocation) -> Result<()>;

    /// Current host RAM limit.
    fn host_ram_limit(&self) -> ResourceLimit;

    /// Current disk spill limit (None = disabled).
    fn disk_spill_limit(&self) -> Option<ResourceLimit>;

    /// Reconfigure host RAM limit live.
    fn set_host_ram_limit(&self, limit: ResourceLimit) -> Result<ReconfigureOutcome>;

    /// Reconfigure disk spill limit live.
    fn set_disk_spill_limit(&self, limit: Option<ResourceLimit>) -> Result<ReconfigureOutcome>;

    /// Global view: per-device host RAM usage breakdown.
    fn snapshot(&self) -> HostSnapshot;
}

/// A pending-or-granted request. Implements:
/// `Future<Output = Result<HostAllocation, ResourceError>>`.
pub struct PressureTicket {
    request_id: PressureRequestId,
    generation: PressureGeneration,
    governor: Weak<HostGovernorInner>,
    /// Cleared when Future output is claimed or cancellation is linearized.
    armed: bool,
}

pub struct PressureRequestId(pub u64);
pub struct PressureGeneration(pub u64);

pub struct HostPageRequest {
    pub device: LocalDeviceId,
    pub bytes: usize,
    pub class: HostMemoryClass,
    pub priority: Priority,
    pub deadline: Instant,
}

/// Canonical identity types are defined in DISTRIBUTED_RUNTIME.md §7.1.
/// HostGovernor consumes only `LocalDeviceId` because its scope is one node.

/// Snapshot of machine-wide shared memory usage.
pub struct HostSnapshot {
    pub host_ram_limit_bytes: u64,
    pub host_ram_used_bytes: u64,
    pub host_ram_headroom_bytes: u64,
    /// Per-device breakdown of host RAM usage.
    pub per_device_host_usage: Vec<(LocalDeviceId, u64)>,
    pub disk_spill_limit_bytes: Option<u64>,
    pub disk_spill_used_bytes: u64,
    pub pinned_memory_bytes: u64,
}
```

### 5.3 Host Allocation Lifecycle

When a DeviceGovernor needs to offload data from device memory to host RAM:

1. **Request:** DeviceGovernor calls
   `host_governor.request_host_pages(HostPageRequest { ... })` and receives a
   `PressureTicket`.
2. **Arbitrate:** HostGovernor checks total host RAM usage across all devices.
   If the request fits, it charges an allocation and returns a ready ticket.
3. **Pressure:** If over budget, HostGovernor can:
   - Ask other DeviceGovernors to release their host pages (cross-device pressure).
   - Cascade to disk spill (if enabled): move cold host pages to SSD.
   - Deny the request with `HostQuotaDenied` error.
4. **Grant:** Resolve the ticket only after `HostAllocation` is charged.
5. **Release:** DeviceGovernor calls `release_host_pages()` when data is
   promoted back to VRAM or no longer needed.

### 5.3.1 Deadlock Prevention: Ticketed Non-Blocking Pressure Protocol

**INVARIANT: No thread ever WAITS while holding a governor lock.**

The earlier "lock ordering" approach (Host → Device[0] → Device[1]) is
insufficient because: a HostGovernor lock serializing requests means a waiting
request holds the lock, but a reclaiming device needs that same lock to release
pages — deadlock.

Instead, requests use a ticketed, non-blocking state machine:

```rust
enum PressureState {
    Pending(HostPageRequest),
    /// The allocation is already charged before the ticket is woken.
    Granted(HostAllocation),
    /// The Future claimed the allocation; ticket drop is now a no-op.
    Claimed,
    Cancelled,
    Failed(ResourceError),
}
```

**Linearization and ownership rules:**

1. `request_host_pages()` rejects zero/oversized or impossible pinned-pool
   requests, then briefly acquires the HostGovernor ledger lock. If
   capacity is available, it creates and charges `HostAllocation` immediately
   and returns an already-ready ticket. Otherwise it inserts one `Pending`
   request with a unique `PressureRequestId`, releases the lock, and enqueues
   non-blocking reclaim notices.
2. Reclaim workers never run under the HostGovernor lock. They evict at their
   own pace and call `release_host_pages()`, which briefly updates the ledger.
3. After every release, the governor applies deterministic priority/FIFO
   arbitration. For each satisfiable request it first reserves bytes and stores
   `Granted(HostAllocation)` under the ledger lock, then wakes the ticket.
   Fresh requests cannot steal those bytes. FIFO applies within a priority;
   bounded aging raises the effective priority of an older satisfiable request,
   so continuous high-priority arrivals cannot starve it indefinitely.
4. Awaiting a ticket holds no governor lock. A successful poll atomically
   replaces `Granted(allocation)` with `Claimed`, disarms the ticket, and returns
   that allocation. A ticket can yield a grant at most once.
5. Ticket drop sends a non-blocking, lossless
   `cancel(request_id, generation)` command to the governor's cancellation
   mailbox. Because the queue does not own the caller's cancellation capability,
   drop is observable. The cancellation slot is reserved when the request is
   created, so Drop does not allocate or discard cancellation under backpressure.
   Cancel, timeout, grant, and reconfigure are serialized under the ledger lock:
   if grant wins, cancellation releases that exact allocation; if cancellation
   wins, a later grant is forbidden.
6. `PressureGeneration` identifies the HostGovernor configuration generation,
   not an individual request. Reconfigure increments it and explicitly
   revalidates or fails pending requests from the prior generation.

The invariant is therefore stronger than "no lock across await": **no caller is
woken successfully until capacity is atomically charged to an owned
allocation**.

The grant/cancel/timeout/reconfigure linearization points and capacity ledger
are modeled in
[`PressureProtocol.tla`](../../specs/tla/PressureProtocol.tla).

**Test scenario — two devices simultaneously requesting under pressure:**

1. GPU 0 receives pending ticket A for 10 GB; GPU 1 receives pending ticket B
   for 8 GB. Neither task holds a lock while awaiting.
2. Reclaim workers release 12 GB. Under the ledger lock, arbitration grants one
   ticket according to priority/FIFO and charges its allocation before wakeup.
3. A fresh 12 GB request cannot consume the reserved bytes.
4. A later 6 GB release permits the second ticket to be granted and charged.
5. A timeout racing either grant has one ledger-ordered winner; no allocation
   is leaked and no waiter proceeds without ownership.

### 5.3.2 Implementation Refinement and Ledger Audit

The implementation must conform to the action mapping and trace contract in
[`specs/tla/REFINEMENT.md`](../../specs/tla/REFINEMENT.md). In particular, the
following are one ledger-locked transition each, not a sequence of observable
partial updates:

- charge exact bytes and publish `Granted` before wakeup;
- claim the granted `PhysicalAllocationId` and disarm cancellation;
- cancel or time out a grant and return that exact allocation;
- increment configuration generation and resolve every prior-generation
  pending request; and
- credit reclaimed bytes before reconsidering queued tickets.

Test traces identify tickets by `PressureRequestId` and allocations by
`PhysicalAllocationId`; queue indices and addresses are not stable identities.
The trace records checked byte extents, owner `LocalDeviceId`, configuration
generation, previous/new ticket state, and the ledger counters after the
transition.

Debug and conformance builds independently recompute:

```text
host_ram_used
  = reclaimable allocations
  + granted-but-unclaimed allocations
  + claimed live allocations
  + other explicitly classified host allocations
```

The recomputed total must equal the sum of authoritative
`PhysicalAllocationId` entries and remain within the configured limit. A
counter matching its own previous value is not sufficient evidence. Overflow,
duplicate physical identity, negative headroom, wakeup without a charge, and a
terminal ticket retaining an allocation are immediate failures.

The deterministic test campaign covers multiple variable-sized tickets per
device, exact-capacity admission, cancellation-mailbox saturation,
grant/claim/cancel/timeout/reconfigure races, priority aging, and reclaim by the
requesting device itself. Each failing schedule records a replayable scheduler
decision trace.

### 5.4 Config Surface

**YAML** (machine-wide shared limits in the `memory:` block):

```yaml
serving:
  memory:
    limits:
      # HostGovernor (per machine — shared across all devices)
      host_ram_limit: "auto"        # default: detected RAM minus os_memory_reserve (or explicit bytes / fraction)
      os_memory_reserve: "8GiB"     # optional explicit OS safety reserve (default: adaptive per-OS headroom, capped at 16GiB on macOS / 4GiB on headless Linux)
      disk_spill_limit: null         # null = disabled (default)
      allow_runtime_override: true
    offload_to_cpu: true             # enables warm tier offload via HostGovernor
```

**Rust:**

```rust
engine.host_governor().set_host_ram_limit(ResourceLimit::Bytes(16 << 30))?;
let snap = engine.host_governor().snapshot();
println!("Host RAM: {} / {} bytes across {} devices",
    snap.host_ram_used_bytes, snap.host_ram_limit_bytes,
    snap.per_device_host_usage.len());
```

**Python:**

```python
engine.set_host_ram_limit("16GiB")
snap = engine.host_snapshot()  # dict: used / limit / per_device_usage
```

### 5.5 Cross-Device Arbitration

With multiple devices, the HostGovernor must decide **which device gets host RAM**
when the pool is contested:

- **Priority-based:** Interactive sessions' offload requests outrank background.
- **Proportional:** Each device gets a fair share by default, but can borrow
  from idle devices.
- **Pressure cascade:** When host RAM is full, the HostGovernor can trigger
  disk spill for the coldest host-resident data across any device.

```text
8×GPU system, 256GB host RAM, host_ram_limit = 200GB:
  GPU 0: 40GB host usage (weight offload)
  GPU 1: 35GB host usage (KV offload)
  ...
  GPU 7: 25GB host usage
  Total: 180GB / 200GB → 20GB headroom

  GPU 3 requests 30GB offload → only 20GB available
  → HostGovernor: pressure GPU 0 to spill 10GB coldest pages to disk
  → or: deny with HostQuotaDenied + suggestion to raise host_ram_limit
```

---

## 6. Layer 4: ClusterCoordinator (Cross-Node, genai-server)

### 6.1 When Is This Needed?

- **Single-machine, single-session:** Not needed. DeviceGovernor + HostGovernor (Layers 3a/3b) are sufficient.
- **Single-machine, multi-session:** DeviceGovernor enforces per-device budgets; HostGovernor
  arbitrates shared host RAM. No additional coordination layer is required for correctness.
- **Single-machine, cross-session optimizations:** The ClusterCoordinator (running locally)
  provides shared weight dedup, KV prefix sharing, and expert migration.
- **Multi-node distributed deployment:** The ClusterCoordinator coordinates across
  HostGovernors on different machines.

**Key clarification:** For single-machine deployments, the DeviceGovernor (§4) handles
per-device budgeting and the HostGovernor (§5) handles shared memory arbitration. The
ClusterCoordinator adds value only for cross-session *optimizations* or multi-node coordination.

### 6.2 Architecture

```text
┌─────────────────────────────────────────────────────────────────┐
│                     genai-server                                 │
│                                                                  │
│  ┌────────────────────────────────────────────────────────────┐  │
│  │  ClusterCoordinator (global, cross-session)                │  │
│  │                                                            │  │
│  │  ┌──────────────┐  ┌──────────────┐  ┌─────────────────┐  │  │
│  │  │ Weight Dedup  │  │ KV Pool      │  │ Budget Arbiter  │  │  │
│  │  │ (shared mmap) │  │ (prefix      │  │ (rebalance      │  │  │
│  │  │               │  │  sharing)    │  │  sub-budgets)   │  │  │
│  │  └──────────────┘  └──────────────┘  └─────────────────┘  │  │
│  └───────┬───────────────────┬───────────────────┬────────────┘  │
│          │                   │                   │               │
│    ┌─────▼─────┐       ┌─────▼─────┐       ┌─────▼─────┐       │
│    │ Session 0 │       │ Session 1 │       │ Session N │       │
│    │           │       │           │       │           │       │
│    │ Governor  │       │ Governor  │       │ Governor  │       │
│    │ Residency │       │ Residency │       │ Residency │       │
│    │ KV cache  │       │ KV cache  │       │ KV cache  │       │
│    └───────────┘       └───────────┘       └───────────┘       │
└─────────────────────────────────────────────────────────────────┘
```

### 6.3 ClusterCoordinator Interface

```rust
/// Global memory coordinator across sessions (single-machine optimizations
/// or multi-node coordination).
///
/// Sits above DeviceGovernors and HostGovernors, adjusting their budgets
/// and providing cross-session optimizations.
trait ClusterCoordinator: Send + Sync {
    // ── Shared Weight Deduplication ──

    /// Register a weight region for deduplication. Returns a handle
    /// that multiple sessions can use without each allocating a copy.
    /// Uses CUDA IPC / mmap for zero-copy sharing.
    fn register_shared_weight(
        &self,
        region: &WeightRegion,
        device: GlobalDeviceId,
    ) -> Result<SharedWeightHandle>;

    /// Acquire a read-only view of a shared weight. Ref-counted;
    /// the weight stays resident as long as any session holds a view.
    fn acquire_shared_view(
        &self,
        handle: &SharedWeightHandle,
        session: SessionId,
    ) -> Result<WeightView>;

    // ── Cross-Session KV Cache ──

    fn request_kv_pages(
        &self,
        session: SessionId,
        num_pages: usize,
        priority: PagePriority,
    ) -> Result<Vec<PageHandle>>;

    fn release_kv_pages(&self, pages: Vec<PageHandle>);

    fn lookup_prefix(
        &self,
        token_hash: u64,
        num_tokens: usize,
    ) -> Option<PrefixCacheHit>;

    // ── Expert Migration ──

    fn migrate_expert(
        &self,
        expert: ExpertId,
        from: SessionId,
        to: SessionId,
    ) -> Result<()>;

    fn report_expert_heat(
        &self,
        session: SessionId,
        layer: usize,
        activations: &[(ExpertId, u32)],
    );

    // ── Budget Arbitration (drives Layer 3 governors) ──

    fn memory_pressure(&self) -> MemoryPressure;

    /// Rebalance sub-budgets across sessions.
    /// Pushes adjustments down to each session's DeviceGovernor
    /// via `governor.reconfigure()`.
    fn rebalance(&self) -> Vec<BudgetAdjustment>;

    fn set_session_limit(
        &self,
        session: SessionId,
        limit: ResourceLimit,
    ) -> Result<ReconfigureOutcome>;
}

struct BudgetAdjustment {
    session: SessionId,
    new_kv_budget_bytes: usize,
    new_expert_cache_bytes: usize,
    reason: AdjustmentReason,
}

enum AdjustmentReason {
    KvPressure { requesting_session: SessionId },
    ExpertHeatShift,
    GlobalPressure,
}
```

### 6.4 How ClusterCoordinator Calls Down Into Governors

```text
ClusterCoordinator.rebalance()
  │
  ├── reads: device_governor[0].snapshot() → {used: 120GB, limit: 141GB, headroom: 21GB}
  ├── reads: device_governor[1].snapshot() → {used: 139GB, limit: 141GB, headroom: 2GB}
  │   └── GPU 1 under pressure!
  │
  ├── decides: GPU 1 needs 15GB for KV. GPU 0 has 21GB headroom.
  │   Migrate cold expert 742 (3GB) from GPU 1 → GPU 0.
  │   Lower GPU 1's expert sub-budget by 3GB, raise KV sub-budget.
  │
  ├── calls: device_governor[1].reconfigure({vram_kv: +3GB, vram_expert: -3GB})
  │   └── DeviceGovernor triggers tiered eviction on expert cache
  │
  └── calls: device_governor[0].reconfigure({vram_expert: +3GB})
      └── DeviceGovernor admits the migrated expert
```

The coordinator never sets a per-session limit that would violate the global ceiling.
If it tries, the DeviceGovernor rejects with `ResourceError::CannotSatisfyLoweredLimit`
and the coordinator rolls back.

### 6.5 Three Progressive Strategies

#### Strategy 1: Static Isolation

Each session gets a fixed budget. No cross-session coordination. The per-device
`DeviceGovernor` operates unchanged. Identical to running independent processes.

#### Strategy 2: Shared Weights + Shared KV Pool

Deduplicate shared weights (attention/router/embed stored ONCE via CUDA IPC);
unify KV cache pool. This is where `register_shared_weight()` and
`request_kv_pages()` become active.

```text
8×H200, 1128 GB total:
  Shared weights (attention/router/embed): 50 GB (stored ONCE via CUDA IPC)
  Expert weights (per-session shard): 700 GB
  KV cache (global pool): 350 GB  ← was 8×43=344 GB, now unified
  Scratch: 28 GB
  Savings: 7 × 50 GB = 350 GB freed from weight duplication
```

#### Strategy 3: Dynamic Expert Migration + Replication

The coordinator monitors expert heat and actively rebalances — replicating hot
experts across GPUs and evicting cold ones. Extends the `observe_routes()`
mechanism from the per-session residency manager.

### 6.6 Cross-Node Memory Coordination

For multi-node (e.g., Mac Studio cluster), the coordinator splits into:

- **LocalCoordinator** per machine — handles CUDA IPC / mmap sharing.
- **ClusterCoordinator** in genai-server (global role) — handles cross-node expert
  migration (via Communicator), cross-node prefix cache lookup, and global budget
  arbitration.

```text
┌─ Node 0 ─────────────────┐    ┌─ Node 1 ─────────────────┐
│ LocalCoordinator          │    │ LocalCoordinator          │
│ ├── Session 0 (GPU 0)     │    │ ├── Session 2 (MLX)       │
│ └── Session 1 (GPU 1)     │    │ └── Session 3 (MLX)       │
└───────────┬───────────────┘    └───────────┬───────────────┘
            │                                │
            └───────── ClusterCoordinator ──────┘
                       (in genai-server)
```

Cross-node expert migration transfers weights via the Communicator (§7). Within a
node, shared weights use zero-copy IPC. The `ClusterCoordinator` delegates intra-node
sharing to the `LocalCoordinator`.

---

## 7. Communication Layer

The `Communicator` trait is the runtime-level communication abstraction for
distributed inference. It lives alongside EPs in the runtime — EPs produce
tensors; the Communicator moves them between devices.

> See [DISTRIBUTED_RUNTIME.md §3.1](../distributed/DISTRIBUTED_RUNTIME.md) for the canonical
> `Communicator` trait definition (including `CommHandle`, `all_to_all_v`,
> `exchange_counts`). This section summarizes the interface and focuses on how
> communication interacts with memory governance.

### 7.1 Core Trait (Summary)

The canonical `Communicator` trait (defined in DISTRIBUTED_RUNTIME.md §3.1)
provides:

- **Collectives:** `all_reduce`, `all_to_all`, `all_to_all_v`, `all_gather`,
  `broadcast`, `reduce_scatter`, plus ticketed `exchange_counts`
- **Point-to-point:** `send`, `recv` with `CommHandle` for async completion
- **Synchronization/failure:** asynchronous `barrier`, communicator-wide `abort`
- **Metadata:** world `rank()`, ordered `members()`, `group_size()`,
  `group_id()`, `backend_name()`

### 7.2 Memory Integration Requirements

Backend inventory, capability, and performance claims live only in
[DISTRIBUTED_RUNTIME.md §4](../distributed/DISTRIBUTED_RUNTIME.md#4-communicator-backends).
From the memory architecture's perspective:

- Direct-device transports register complete read and write
  `PhysicalAllocationId` lease sets before enqueue and retain them until the
  local `CommHandle` is terminal. Read/read aliasing is legal; a write lease
  excludes all other access to that allocation.
- Host-staged transports obtain staging capacity through `PressureTicket`; an
  enqueue cannot begin with uncharged staging memory.
- Unified-memory transports alias one ledger entry and do not create a second
  host charge.
- Communicator abort transitions outstanding handles to terminal errors before
  their retained allocation leases are released.
- Test builds emit the lossless lease lifecycle required by
  [`specs/tla/REFINEMENT.md`](../../specs/tla/REFINEMENT.md); allocator reuse before
  terminal release is rejected even when a new view has a different address.

### 7.3 Communicator Supersedes DispatchTransport

> **DEPRECATED:** The `DispatchTransport` trait from
> [MOE_EXPERT_PARALLELISM.md §8](../quantization/MOE_EXPERT_PARALLELISM.md) is superseded by
> `Communicator`. `DispatchTransport` was MoE-specific (send/recv/all_reduce/all_to_all
> scoped to expert dispatch). `Communicator` generalizes this to support tensor
> parallelism, pipeline parallelism, and expert parallelism through a single interface.
>
> **Use `Communicator` for all new work.** `DispatchTransport` remains in
> MOE_EXPERT_PARALLELISM.md for historical reference only.

The key differences:

| Aspect | DispatchTransport (deprecated) | Communicator |
|---|---|---|
| Scope | MoE expert dispatch only | All distributed patterns |
| Buffer type | `Tensor` (opaque) | `DeviceBuffer` with explicit dtype/len |
| Sub-groups | None | `CommGroup` for hybrid TP+EP strategies |
| Device awareness | Implicit | Explicit `TransportCapability` for staging |
| Backends | 3 (CUDA IPC, Host, Network) | 5 (NCCL, Gloo, TB5, RDMA, InProcess) |

### 7.4 Buffer Location Awareness

`TransportCapability` is defined only in
[DISTRIBUTED_RUNTIME.md §3.3](../distributed/DISTRIBUTED_RUNTIME.md#33-buffer-location-awareness).
Its staging location is a `GlobalDeviceId`; conversion to `LocalDeviceId`
occurs only after rank-local dispatch.

---

## 8. Heterogeneous Device Support

Because communication lives outside EP, different EP types coexist naturally.
Full design in [DISTRIBUTED_RUNTIME.md §5](../distributed/DISTRIBUTED_RUNTIME.md).

### 8.1 Format Negotiation at Boundaries

> See [DISTRIBUTED_RUNTIME.md §5.2](../distributed/DISTRIBUTED_RUNTIME.md) for the canonical
> `TensorFormat` definition, including shape, strides, logical/wire dtype,
> quantization parameters, alignment, and ownership.

The runtime inserts format conversion nodes at EP boundaries automatically.
Conversion placement (`convert_on: GlobalDeviceId`) is determined by the graph
partitioner based on bandwidth and compute cost heuristics.

### 8.2 Mixing Scenarios

| Scenario | Devices | Communicator | Use Case |
|---|---|---|---|
| Multi-GPU single node | 8× H200, CUDA EP | NCCL | TP + EP for large models |
| Mac Studio cluster | 4× M3 Ultra, MLX EP | Thunderbolt | EP across Macs |
| Hybrid GPU+Mac | H200 + Mac Studio | Gloo (TCP) | Overflow to Mac for cold experts |
| NPU + GPU | NPU EP + CUDA EP | InProcess | NPU handles attention, GPU handles FFN |
| Multi-vendor GPU | ROCm EP + CUDA EP | Gloo/RDMA | Rare but architecturally possible |
| Dev/test | Multiple CPU EPs | InProcess | Verify distributed logic locally |

---

## 9. Hardware Topology Variants

Different hardware configurations require different governor topologies. The engine
selects the appropriate topology at startup based on hardware probing.

### 9.1 MemoryTopology (Trait-Based, Not Enum)

The topology is a **struct with trait-object fields**, not a closed enum. This
ensures new hardware configurations (future NPU architectures, CXL-attached memory,
etc.) can be added without modifying upper-layer code.

```rust
/// Engine constructs at startup based on hardware probing.
/// Upper layers access only via trait methods — never match on TopologyKind.
struct MemoryTopology {
    /// Per-device governors. Empty = CPU-only.
    devices: Vec<Arc<dyn DeviceGovernor>>,

    /// Per-machine shared memory. Always present.
    host: Arc<dyn HostGovernor>,

    /// Informational only — for logging, metrics, config validation.
    /// Never use for control flow.
    kind: TopologyKind,
}

/// Descriptive, not prescriptive. New variants added freely.
#[non_exhaustive]
enum TopologyKind {
    CpuOnly,
    SingleGpu,
    MultiGpuDiscrete,
    GpuWithNpu,
    UnifiedMemory,
    // future variants added without breaking changes...
}
```

**Key design points:**

- **Upper layers use allocation methods for new storage and
  `MemoryTopology::transition_to_host()` for existing storage**, never match on
  `TopologyKind`.
- **`TopologyKind` is for logging/metrics/config validation only.** Adding a new
  variant is not a breaking change thanks to `#[non_exhaustive]`.
- **Unified memory:** `UnifiedGovernor` implements *both* `DeviceGovernor` and
  `HostGovernor` traits. The same `Arc` is placed in both `devices` and `host`:

```rust
// Apple Silicon / DGX Spark construction
let unified = Arc::new(UnifiedGovernor::new(total_mem, recommended_working_set));
MemoryTopology {
    devices: vec![unified.clone()],  // it IS a DeviceGovernor
    host: unified.clone(),           // it IS also a HostGovernor
    kind: TopologyKind::UnifiedMemory,
}

// 8×H200 construction
MemoryTopology {
    devices: gpu_governors,  // 8 independent DeviceGovernors
    host: host_governor,     // 1 shared HostGovernor
    kind: TopologyKind::MultiGpuDiscrete,
}

// CPU-only construction
MemoryTopology {
    devices: vec![],         // no accelerator
    host: host_governor,     // HostGovernor manages everything
    kind: TopologyKind::CpuOnly,
}
```

### 9.2 Variant 1: CPU-Only

**Example:** Inference on a server with no GPU.

- No `DeviceGovernor` — there is no exclusive device memory to manage.
- `HostGovernor` manages **all** memory (host RAM for weights, activations, KV cache).
- The warm and hot tiers collapse: everything lives in host RAM.
- Disk spill provides the cold tier.

```text
MemoryTopology::CpuOnly
└── HostGovernor (manages host RAM as both "device" and "host" memory)
    ├── host_ram_limit: "32GiB"
    └── disk_spill_limit: "100GiB"
```

### 9.3 Variant 2: Single GPU + CPU

**Example:** Desktop with one discrete GPU.

- 1 `DeviceGovernor` for the GPU's VRAM.
- 1 `HostGovernor` for host RAM offload and disk spill.
- The simplest discrete topology. No cross-device arbitration needed.

```text
MemoryTopology::Discrete
├── HostGovernor (host RAM + disk)
└── DeviceGovernor[GPU 0] (VRAM)
```

### 9.4 Variant 3: Multi-GPU Discrete

**Example:** 8×H200 server.

- N `DeviceGovernor`s, one per GPU, each managing exclusive VRAM.
- 1 `HostGovernor` arbitrating shared host RAM across all N devices.
- HostGovernor prevents 8 GPUs from collectively over-committing host RAM.
- `ClusterCoordinator` optional for cross-session optimizations (weight dedup,
  expert migration).

```text
MemoryTopology::Discrete
├── HostGovernor (256GB DDR shared across all GPUs)
├── DeviceGovernor[GPU 0] (141GB HBM)
├── DeviceGovernor[GPU 1] (141GB HBM)
│   ...
└── DeviceGovernor[GPU 7] (141GB HBM)
```

### 9.5 Variant 4: GPU + NPU

**Example:** Intel Core Ultra with Arc GPU + NPU, or Qualcomm with Adreno GPU + Hexagon NPU.

- Each accelerator gets its own `DeviceGovernor`.
- NPU device memory is typically tiny (a few MB of on-chip SRAM); it relies heavily
  on host DMA for weight streaming.
- The NPU requests `HostMemoryClass::PinnedDma` through HostGovernor. These
  leased pages **must not be evicted** by GPU offload pressure.
- HostGovernor tracks pinned and pageable pools separately; a pinned request
  never silently degrades to pageable memory.

```text
MemoryTopology::Discrete
├── HostGovernor (host RAM, with pinned vs pageable tracking)
├── DeviceGovernor[GPU] (VRAM: 8GB)
└── DeviceGovernor[NPU] (on-chip SRAM: 4MB, relies on host DMA)
```

### 9.6 Variant 5: Unified Memory (Apple Silicon, DGX Spark)

**Example:** M4 Ultra Mac Studio, NVIDIA DGX Spark (Grace Blackwell).

On unified memory architectures, "device memory" and "host memory" are the **same
physical DRAM**. The GPU/NPU and CPU share a single memory pool with hardware
coherence. Separate DeviceGovernor and HostGovernor would create a false dichotomy.

- `UnifiedGovernor` replaces both DeviceGovernor and HostGovernor.
- Manages **logical partitions** within unified memory:
  - Device working set (what the GPU/NPU is actively using)
  - Host working set (what the CPU is actively using)
  - Shared weight pages (accessible by both without copying)
- No copy between "host" and "device" — just pointer sharing.
- Apple's `recommendedMaxWorkingSetSize` provides the device partition hint.

**Double-accounting prevention via one physical-allocation ledger:**

Every governor allocation handle carries a `PhysicalAllocationId`. On discrete
memory, copying VRAM to host creates a new physical ID and retires the old one
after copy commit. On unified memory, both trait interfaces resolve to the same
ledger and a residency transition preserves the ID:

```rust
pub struct UnifiedGovernor {
    total_capacity: usize,
    allocations: HashMap<PhysicalAllocationId, AllocationEntry>,
    /// Physical bytes are charged exactly once per ledger entry.
    physical_used: usize,
    device_wired: usize,
    host_pageable: usize,
    shared_coherent: usize,
}

#[derive(Clone, Copy)]
pub struct ResidencyCounters {
    device_wired: usize,
    host_pageable: usize,
    shared_coherent: usize,
}

pub struct AllocationEntry {
    pub size: usize,
    pub residency: UnifiedResidency,
    /// Access leases do not create another physical charge.
    pub cpu_readers: u32,
    pub device_readers: u32,
    pub writer: Option<AccessOwner>,
    pub owners: HashSet<AllocationOwner>,
}

#[derive(Clone, Copy)]
pub enum UnifiedResidency {
    DeviceWired,
    HostPageable,
    /// Coherent pages intentionally active from both CPU and accelerator.
    SharedCoherent,
}

impl UnifiedGovernor {
    /// Transactional ledger transition; no copy and no new allocation.
    pub fn reclassify(
        &mut self,
        id: PhysicalAllocationId,
        target: UnifiedResidency,
    ) -> Result<()> {
        let (size, source) = self.lookup(id)?;
        // Compute and validate the complete next state before publishing any
        // counter or entry mutation.
        let next = self.counters()
            .checked_transition(source, target, size)?;
        self.validate_counters(next)?;
        self.device_wired = next.device_wired;
        self.host_pageable = next.host_pageable;
        self.shared_coherent = next.shared_coherent;
        self.allocations.get_mut(&id).unwrap().residency = target;
        Ok(())
    }

    pub fn snapshot(&self) -> UnifiedSnapshot {
        // Every mutation checked these invariants before publication.
        UnifiedSnapshot {
            total: self.total_capacity,
            device_wired: self.device_wired,
            host_pageable: self.host_pageable,
            shared_coherent: self.shared_coherent,
            free: self.total_capacity - self.physical_used,
        }
    }
}
```

**Key invariants:**

- `physical_used == sum(unique allocation sizes)` and never exceeds capacity.
- Residency counters are a disjoint classification:
  `device_wired + host_pageable + shared_coherent == physical_used`.
- CPU/device aliases add access leases and owners to the same entry; they never
  create another physical charge and do not change residency based on a vague
  "dominant accessor" heuristic.
- Reclassification validates the destination sub-budget before mutating any
  counter and is atomic under the ledger lock.
- Release names the physical ID and owner. The entry is removed only after all
  owners and access leases are gone.

Upper layers do not call `HostGovernor::request_host_pages()` to offload an
existing allocation. They call one topology operation carrying the source
handle:

```rust
impl MemoryTopology {
    pub async fn transition_to_host(
        &self,
        source: DeviceAllocation,
        priority: Priority,
        deadline: Instant,
    ) -> Result<HostAllocation>;
}
```

- **Discrete topology:** obtain a ticketed host allocation, copy into its new
  physical ID, await the copy completion fence, publish the host handle, then
  release the device allocation. Failure before publish releases the host
  reservation and preserves the source.
- **Unified topology:** atomically `reclassify(source.id, HostPageable)` and
  transfer the consumed source lease into a host handle for the same physical
  ID. The source destructor is disarmed; no allocation or copy occurs.
- **Shared coherent use:** transition to `SharedCoherent`; CPU and device access
  leases independently protect the same entry.

```text
MemoryTopology::Unified
└── UnifiedGovernor (192GB unified pool)
    ├── device_partition: 160GB (GPU working set)
    ├── host_partition: 24GB (CPU working set)
    └── shared: 8GB (weights readable by both, no copy)
```

### 9.7 Variant 6: Multi-Node Cluster

**Example:** 4× Mac Studio cluster via Thunderbolt 5, or multi-node DGX.

- Each node runs its own governor topology (any of variants 1–5).
- `ClusterCoordinator` sits above per-node `HostGovernor`s.
- Cross-node expert migration and prefix sharing via `Communicator` (§7).

```text
┌─ Node 0 ───────────────────┐    ┌─ Node 1 ───────────────────┐
│ UnifiedGovernor (M4 Ultra)    │    │ Discrete (8×H200)           │
│ └── 192GB unified             │    │ ├── HostGovernor (256GB DDR) │
│                               │    │ └── 8× DeviceGovernor       │
└───────────────┬───────────────┘    └───────────────┬───────────────┘
                │                                │
                └──────── ClusterCoordinator ────────┘
                           (in genai-server)
```

### 9.8 Topology-Agnostic Upper Layers

Upper layers access `MemoryTopology` via trait methods on the contained governors.
They never match on `TopologyKind` — the trait dispatch handles routing:

```rust
/// Upper-layer code — topology-agnostic.
async fn load_weights(
    topo: &MemoryTopology,
    device: LocalDeviceId,
    size: usize,
) -> Result<()> {
    if let Some(dev) = topo.device(device) {
        // Accelerator present — allocate on device
        dev.request_device_memory(size)?;
    } else {
        // CPU-only — route through host governor
        topo.host.request_host_pages(
            HostPageRequest {
                device: LocalDeviceId::cpu(),
                bytes: size,
                class: HostMemoryClass::Pageable,
                priority: Priority::Normal,
                deadline: Instant::now() + DEFAULT_ALLOCATION_TIMEOUT,
            },
        ).await?;
    }
    Ok(())
}

/// Existing allocation identity is mandatory for offload.
async fn offload_to_host(
    topo: &MemoryTopology,
    allocation: DeviceAllocation,
) -> Result<HostAllocation> {
    topo.transition_to_host(
        allocation,
        Priority::Normal,
        Instant::now() + DEFAULT_ALLOCATION_TIMEOUT,
    ).await
}

/// Combined snapshot across all governors.
fn topology_snapshot(topo: &MemoryTopology) -> TopologySnapshot {
    TopologySnapshot {
        devices: topo.devices.iter().map(|d| d.snapshot()).collect(),
        host: topo.host.snapshot(),
        kind: topo.kind,
    }
}
```

This means `WeightResidencyManager`, session scheduling, and `ParallelStrategy`
never branch on hardware type — they call the same trait methods regardless of
whether the system is CPU-only, discrete multi-GPU, unified, or a heterogeneous
mix. On unified memory, the `DeviceGovernor` and `HostGovernor` trait calls both
route to the same `UnifiedGovernor` instance, which internally manages logical
partitions within the single memory pool.

---

## 10. Decision Log

Key architectural decisions and their rationale:

### D1: Governor splits into DeviceGovernor (per device) and HostGovernor (per machine)

**Decision:** One `DeviceGovernor` per physical device manages exclusive device memory
(VRAM). One `HostGovernor` per machine manages shared host RAM and disk spill.

**Rationale:** A per-session governor cannot enforce `sum(session.usage) ≤ device_capacity`.
The DeviceGovernor is the single source of truth for device byte budgets. Host RAM and
disk are shared across all devices on a machine; per-device governors managing these
resources independently would contend over the same physical memory. The HostGovernor
provides a single machine-wide authority for shared resources.

### D2: Communication outside EP, not inside

**Decision:** The `Communicator` trait lives alongside EPs in the runtime, not inside
the EP trait.

**Rationale:** EPs produce tensors; the Communicator moves them. This separation
enables heterogeneous deployment (CUDA EP + MLX EP in the same distributed graph)
and keeps EP implementations focused on compute.

### D3: Expert weights are not KV cache

**Decision:** Expert weights get a separate `ExpertStore` / `WeightResidencyManager`
API, not storage in `onnx-genai-kv`.

**Rationale:** Expert weights are immutable model data with different access patterns
(heat-based LRU, expert-major layout, read-only). KV cache is mutable, sequence-keyed,
and copy-on-write. They share *concepts* (tiering, leases, LRU, page tables) but not
identity, keys, or mutability semantics.

### D4: DispatchTransport → Communicator (superseded)

**Decision:** The MoE-specific `DispatchTransport` trait is deprecated in favor of
the general `Communicator` trait.

**Rationale:** `DispatchTransport` was scoped to MoE expert dispatch. Tensor
parallelism and pipeline parallelism need the same primitives. One trait covers
all distributed patterns with sub-groups for hybrid strategies.

### D5: Single-machine uses DeviceGovernor + HostGovernor; ClusterCoordinator only for multi-node

**Decision:** For single-machine deployments, the per-device `DeviceGovernor` manages
device memory and the `HostGovernor` arbitrates shared host resources. The
`ClusterCoordinator` adds value only for cross-session optimizations (shared weight
dedup, KV prefix sharing) or multi-node coordination.

**Rationale:** Avoid adding a coordination layer where the governor pair already
enforces all invariants. The ClusterCoordinator is an optimization layer, not a
correctness requirement for single-machine deployments.

### D6: ONNX multi-device annotations are hints, not execution constraints

**Decision:** The ONNX IR v11+ multi-device spec (`DeviceConfigurationProto`,
`ShardingSpecProto`, `NodeDeviceConfigurationProto`) is preserved in the IR as
optional annotations. The runtime reads them as **placement hints** for the graph
partitioner, but the `ParallelStrategy` makes the actual placement decision.

**What the ONNX spec provides:**
- `DeviceConfigurationProto` — model-level declaration of available device groups
  and their sizes.
- `NodeDeviceConfigurationProto` — per-node annotation of which device config it
  belongs to.
- `ShardingSpecProto` — per-tensor description of how axes are sharded across
  devices (shard vs replicate per dimension).

**How it interacts with our layers:**

```text
ONNX model (with optional sharding annotations)
    │
    ▼
Loader: parse DeviceConfigurationProto → NodeDeviceHints
    │
    ▼
IR: Node.device_hints (optional, informational)
    │
    ▼
ParallelStrategy: reads hints as ILP seed placement
    │  Hint says "TP on dim=0, 8 devices"
    │  → validate annotation feasibility (device count matches,
    │    EP supports the required ops, memory budget accommodates
    │    the sharding, communication is achievable), then generate
    │    strategy from hint — skipping the optimization *search*
    │    but not the *validation*. If validation fails, emit a
    │    diagnostic warning and fall back to automatic placement.
    │  No hint → fall back to automatic graph analysis
    │
    ▼
Communicator: executes communication (hint-agnostic)
    │
    ▼
EP: execute() (unaware of sharding)
```

**What we store in IR:**

```rust
struct NodeDeviceHints {
    /// Which device configuration this node prefers.
    pub config_name: Option<String>,
    /// Sharding specs for inputs/outputs.
    pub input_sharding: Vec<Option<ShardingSpec>>,
    pub output_sharding: Vec<Option<ShardingSpec>>,
}

struct ShardingSpec {
    /// Device IDs across which this tensor is sharded/replicated.
    pub devices: Vec<String>,
    /// Per-axis sharding description.
    pub sharded_dims: Vec<ShardedDim>,
}
```

**Rationale:**
- ONNX annotations are declarative ("SHOULD be sharded this way"), not imperative.
  They don't specify communication — that's the `Communicator`'s job.
- If Mobius or other exporters annotate models with sharding specs, the partitioner
  can skip expensive graph analysis and use the hints directly.
- The `onnx-std` crate already validates these annotations (`MultiDeviceConfigurationRule`)
  but the runtime IR (`onnx-runtime-ir`) currently drops them after parsing. The
  loader should preserve them into `NodeDeviceHints` when present.
- Without annotations, the runtime falls back to automatic placement — no regression.

**Stale annotation detection:** Annotations from a previous model version (e.g.,
model modified post-export) are detected when device counts or tensor shapes don't
match the current runtime topology. The runtime MUST NOT silently produce incorrect
results from stale hints — validation catches mismatches and falls back to automatic
placement with a diagnostic warning.

**Current status:** `onnx-std` validates; IR/loader do not yet propagate. Low priority
until real models with sharding annotations exist.

### D7: Host RAM and disk are per-machine shared resources, not per-device

**Decision:** `host_ram_limit` and `disk_spill_limit` are owned by the HostGovernor
(one per machine), not by individual DeviceGovernors.

**Rationale:** Host RAM and disk are physically shared across all devices on a machine.
If each of N devices independently manages a `host_ram_limit`, they collectively risk
claiming N× the available memory. A single HostGovernor with a global view prevents
this contention and provides fair cross-device arbitration.

### D8: MemoryTopology is trait-based, not a closed enum

**Decision:** `MemoryTopology` is a struct with trait-object fields
(`Vec<Arc<dyn DeviceGovernor>>` + `Arc<dyn HostGovernor>`) plus a `#[non_exhaustive]`
`TopologyKind` for logging/metrics. Upper layers never match on topology kind for
control flow — they use trait methods exclusively.

**Rationale:** A closed enum forces all match sites to update when a new hardware
topology appears. Trait objects let new topologies (e.g., `UnifiedGovernor`
implementing both `DeviceGovernor` and `HostGovernor`) slot in without changing
upper layers. The enum approach would break on every new device class (CXL memory,
new NPU architectures, disaggregated memory pools).

### D9: Distributed rendezvous is opt-in with token auth

**Decision:** Multi-device interconnect is off by default (`distributed.enabled: false`).
When enabled, genai-server acts as rendezvous server with pre-shared token
authentication. Default bind to `127.0.0.1`; multi-machine requires explicit
network configuration (`listen_addr` + `allowed_cidrs`).

**Security model:**

**Control plane (rendezvous, rank registration, topology exchange):**
- Requires TLS or mTLS for multi-machine deployments
- PSK token is transmitted only over encrypted channel
- Rank identity bound to session ID + topology epoch (prevents replay/replacement)
- Localhost binding for single-machine skips TLS (trusted loopback)

**Data plane (tensor transport):**
- NCCL/CUDA IPC: inherently local, no encryption needed
- Thunderbolt 5 DMA: physical link, no encryption needed
- TCP/RDMA over network: explicitly restricted to trusted isolated network segment
- If running on untrusted network, data plane requires transport-level encryption
  (performance tradeoff documented)

**Threat model explicitly covers:** interception, replay, rank replacement,
topology mismatch, and tensor-data exposure.

**Defense in depth:** opt-in + TLS/mTLS + token + binding + CIDR + epoch binding

```yaml
distributed:
  enabled: false  # default off
  rendezvous:
    listen: "127.0.0.1:18801"
    auth_token: null  # auto-generate if null when enabled
  # Multi-machine requires explicit configuration:
  # listen: "0.0.0.0:18801"
  # allowed_cidrs: ["10.0.0.0/24"]
  # auth_token: "user-provided-secret"
```

**Rationale:** Exposing a rendezvous endpoint without auth would allow unauthorized
rank registration and potential tensor injection. An attacker joining as a fake rank
could corrupt all-reduce results or exfiltrate model weights.

### D10: Model metadata hint namespace (`com.nxrt.hint.*`)

**Decision:** Runtime-advisory hints are stored in ONNX `metadata_props`
(`map<string, string>`) on `NodeProto` using a structured namespace:

```
com.nxrt.hint.{category}.{specific}
```

**Categories:**
- `placement` — device affinity, shard axis/count, pipeline stage
- `memory` — tier preference (hot/warm/cold), offload priority, residency hint
- `expert` — affinity group, activation frequency, prefetch window
- `compute` — preferred precision, kernel selection hints

**Per-config specialization (optional):**
```
com.nxrt.hint.config.{config_name}.{category}.{specific}
```

Allows the same model to carry different hints for different deployment scenarios.

**Example — same model, multiple configs:**
```
# Generic (default)
com.nxrt.hint.placement.shard_axis: "0"
com.nxrt.hint.placement.shard_count: "8"
com.nxrt.hint.expert.affinity_group: "routing_cluster_0"
com.nxrt.hint.expert.activation_frequency: "0.73"
com.nxrt.hint.memory.tier: "hot"

# 4×Mac Studio specialization
com.nxrt.hint.config.mac_cluster.placement.shard_count: "4"
com.nxrt.hint.config.mac_cluster.memory.tier: "unified"

# Single-GPU specialization
com.nxrt.hint.config.single_gpu.expert.prefetch_window: "2"
com.nxrt.hint.config.single_gpu.memory.offload_priority: "1"
```

**Resolution logic:**
```rust
fn resolve_hint(
    node_metadata: &HashMap<String, String>,
    key: &str,
    active_config: Option<&str>,
) -> Option<String> {
    // 1. Specialized config hint takes priority
    if let Some(cfg) = active_config {
        let specialized = format!("com.nxrt.hint.config.{cfg}.{key}");
        if let Some(v) = node_metadata.get(&specialized) {
            return Some(v.clone());
        }
    }
    // 2. Fallback to generic hint
    node_metadata.get(&format!("com.nxrt.hint.{key}")).cloned()
}
```

**Relationship with ONNX native sharding (D6):**
- ONNX `ShardingSpecProto` → structured TP/PP placement (protobuf fields)
- `com.nxrt.hint.*` → runtime-specific scheduling/memory/precision (metadata_props)
- Both coexist; ONNX spec handles what it standardizes, `com.nxrt.hint.*` handles
  everything else (expert affinity, precision hints, tier preferences, config
  specialization)

**Rationale:** Model exporters (Mobius, converter tools) already know deployment-
relevant information from profiling data. A structured namespace prevents ad-hoc
key proliferation, supports cross-scenario specialization without model duplication,
and keeps all hints advisory (runtime always has final say).

---

## 11. Phased Implementation

Unified across all design documents:

### Phase 1: Single-Session Weight Residency

*Maps to WEIGHT_OFFLOAD.md Phases 1-2.*

- `WeightRegionCatalog` classifies model regions (shared vs expert).
- `WeightResidencyManager` with cold/warm/hot tiers.
- `ExpertStore` facade for fused MoE kernels.
- Heat-based LRU admission for experts.
- Lease/pin lifecycle with completion fences.
- DeviceGovernor sub-budgets (KV vs expert) with hysteresis.
- DeviceGovernor is the first priority (already partially wired as `ResourceGovernor`).

### Phase 2: Governor Wiring + HostGovernor

*Maps to DESIGN.md §26.11.*

- Connect real EP/model weight usage, activation/scratch high-water marks, and
  ORT/EP allocations to the DeviceGovernor.
- `hot_expert_bytes` component in `VramBreakdown`.
- Coordinated KV + expert sub-budget rebalancing.
- Lowering-triggered live eviction (tiered: background → paused → running → interactive).
- Auto mode with real capacity detection from EP device queries.
- **HostGovernor wiring:** host RAM quota management, per-device usage tracking,
  cross-device arbitration for offload pages.
- DeviceGovernor → HostGovernor integration for VRAM eviction → host RAM offload flow.
- Exhaustively check `PressureProtocol.cfg`, then run deterministic
  grant/cancel/timeout/reconfigure/reclaim schedules through the independent
  refinement checker. Every successful ticket owns its exact charged bytes,
  every abandoned grant is released, and physical usage never exceeds the
  limit.
- Include multiple variable-sized tickets per device, fixed non-reclaimable
  charges, exact-capacity requests, and cancellation-mailbox saturation.
- Test simultaneous reclaim and allocation to prove no governor lock is held
  across await and priority/FIFO arbitration cannot starve an older request.
- Test discrete offload creates a new physical ID only after reservation, while
  unified offload preserves the ID and changes exactly one residency class.

### Phase 3: Multi-GPU Single-Node

- NCCL `Communicator` for multi-GPU collective ops.
- Shared weights via CUDA IPC (zero-copy across sessions).
- `ClusterCoordinator` Strategy 2 (shared weights + shared KV pool).
- Expert migration between GPUs based on heat.
- InProcess `Communicator` for testing.
- `MemoryTopology::Discrete` with multi-device HostGovernor arbitration.

### Phase 4: Cross-Node

- Thunderbolt 5 `Communicator` for Mac Studio cluster.
- RDMA `Communicator` for data center.
- `ClusterCoordinator` above per-node `HostGovernor`s (global cross-node role).
- Cross-node expert migration via Communicator.
- Cross-node prefix cache lookup.

> **Canonical naming:** `ClusterCoordinator` is the sole name for the
> cross-session/cross-node coordination layer. This document is canonical for
> memory ownership, governor hierarchy, and coordination policy.
> `DISTRIBUTED_RUNTIME.md` is canonical for communicator contracts, execution plan
> structure, and collective semantics.

---

## 12. Resolved Questions

All questions consolidated from source documents, with decisions.

### From weight residency / governor (WEIGHT_OFFLOAD.md, DESIGN.md)

1. **Auto mode completeness.** Auto mode must not be considered complete until real
   free/total RAM, filesystem, and device capacity are reported by the EP.
   **Decision:** Implementation detail. EP interface adds `query_device_info()`.
   Not an architectural question.

2. **Budget reporting fidelity.** Clean mapped pages (cold tier) are OS page cache,
   not owned bytes. How to distinguish in budget reporting?
   **Decision:** Implementation detail. Track clean mapped pages separately in
   budget snapshots. Not an architectural question.

### From distributed coordination (DISTRIBUTED_RUNTIME.md)

3. **Rendezvous mechanism.** How do distributed ranks discover each other?
   **Decision:** genai-server acts as rendezvous server. Off by default. Token
   auth + localhost binding + CIDR allowlist for multi-machine. Fallback to env
   vars for compatibility. See D9.

4. **Fault tolerance.** What happens when a rank crashes mid-collective?
   **Decision:** Phase 1–3: abort all ranks + restart. Optimize for fast reload:
   coordinator-owned immutable host weight mappings may survive, while device
   state and failed-group-owned allocations are rebuilt. Partial degradation is
   deferred to Phase 4+. The canonical execution failure state machine and
   ownership are defined in DISTRIBUTED_RUNTIME.md §8.5.

5. **Dynamic rank membership.** Can ranks join/leave a live session?
   **Decision:** Not needed. Topology fixed at startup. Elastic scaling via
   session group restart. **Closed.**

6. **Communicator selection.** When multiple backends are available, auto-select
   based on topology or user-configured?
   **Decision:** Auto-select based on hardware detection (NVLink → NCCL, TB5 →
   Thunderbolt, same process → InProcess). User can override via config.

7. **Quantized communication.** Send FP8/INT8 and up-cast at receiver to halve
   bandwidth?
   **Decision:** Phase 1 full precision. Phase 3+ add optional quantized wire
   formats. The sole `WireTensorSpec` and codec contract are defined in
   [DISTRIBUTED_RUNTIME.md §3.1](../distributed/DISTRIBUTED_RUNTIME.md#31-core-trait).
   Wire format is frozen during plan compilation; unsupported codecs fail
   compilation. Full precision uses `WireCodec::Identity` and zero error bound.

   Highest value for cross-node (TB5 40Gb/s bottleneck).

8. **CUDA IPC ownership semantics.** When session 0 allocates shared weights and
   sessions 1–7 map via IPC, who owns the lifecycle?
   **Decision:** genai-server manages shared weight lifecycle (reference counting).
   Session crash doesn't affect weights because genai-server outlives sessions.

9. **KV cache sharing granularity.** Different sessions may quantize KV differently
   (FP16 vs FP8). Enforce uniform format or support conversion at share boundaries?
   **Decision:** Enforce uniform format within a shared KV prefix pool. Different
   formats → different pools. Conversion at every cache hit is too expensive.

10. **ClusterCoordinator placement.** In genai-server process or separate daemon?
    **Decision:** Module inside genai-server. Separate daemon adds operational
    complexity with no benefit.

### From MoE / expert parallelism

11. **Expert-aware scheduling across sessions.** When multiple sessions share a device,
    should the governor prefer expert affinity?
    **Decision:** Model export tools (Mobius) annotate expert affinity groups at
    export time via `com.nxrt.hint.expert.affinity_group` (see D10). Runtime uses
    hints to seed scheduling; no hints → LRU fallback. Phase 3+.

12. **Prefetch speculation budget.** How many speculative prefetch bytes before the
    cost of wrong predictions exceeds the benefit?
    **Decision:** Start with 5–10% of device memory. Dynamic adjustment based on
    hit rate. Algorithm-managed, not user-configured.

### From governor split / topology (§4, §5, §9)

13. **HostGovernor pinned vs pageable allocation.** Should HostGovernor allocate pinned
    vs pageable host memory separately?
    **Decision:** Bounded pinned pool + pageable overflow. HostGovernor maintains
    a configurable pinned pool (default: 10% of host RAM).
    `HostMemoryClass::PinnedDma` is strict and fails rather than silently
    returning pageable memory; ordinary offload requests use `Pageable`.
    The pool is user-configurable and dynamically adjustable at runtime.

14. **Unified memory working set size.** How to define the GPU budget on unified
    memory devices?
    **Decision:** Three-tier fallback: (1) OS API available (Apple
    `recommendedMaxWorkingSetSize`) → use it; (2) no OS API →
    `total_memory * 0.75`; (3) user override in config → user wins.

15. **NPU DMA pinning.** How to prevent host pages being DMA’d by NPU from being
    evicted by GPU offload pressure?
    **Decision:** NPU requests `HostMemoryClass::PinnedDma`; awaiting the ticket
    returns a charged `HostAllocation` pin/lease. NPU holds it during DMA,
    eviction skips it, and release occurs after the DMA completion fence.
    **Closed.**

16. **CPU-only mode.** Should we instantiate a DeviceGovernor for CPU?
    **Decision:** No empty-shell DeviceGovernor. `MemoryTopology.devices` is empty.
    Upper layers check `devices.get(id)` — `None` means route through `host`.
    `TopologyKind::CpuOnly` is informational only. See D8.

---

## 13. References

- [DESIGN.md §26.11](../architecture/DESIGN.md) — Resource Governor: canonical design (stays in place)
- [DESIGN.md §43.2](../architecture/DESIGN.md) — MoE Expert Weights: "not KV cache" declaration
- [WEIGHT_OFFLOAD.md](WEIGHT_OFFLOAD.md) — Three-tier weight residency (redirects here for §4)
- [MOE_SUPPORT.md](../quantization/MOE_SUPPORT.md) — First-class MoE support (redirects here for §7)
- [MOE_EXPERT_PARALLELISM.md](../quantization/MOE_EXPERT_PARALLELISM.md) — Session-per-GPU MoE architecture (DispatchTransport deprecated)
- [DISTRIBUTED_RUNTIME.md](../distributed/DISTRIBUTED_RUNTIME.md) — Communicator abstraction & multi-device inference
- [SCHEDULING.md](../genai/SCHEDULING.md) — Adaptive scheduling, EP negotiation protocol
- `crates/onnx-runtime-ep-api/src/provider.rs` — ExecutionProvider trait
- `crates/onnx-genai-scheduler/src/governor.rs` — DeviceGovernor implementation (originally ResourceGovernor)

### Ordinary-lease pressure capability

`MemoryGovernor::pressure_registry(tier)` optionally exposes one
`PressureRegistry` for the physical authority/tier books used by that governor
and its leases. Built-in `LedgerGovernor` admission releases its claim gate before
asking registered idle holders, and retries actual accounting for reserve,
lease growth and sibling replacement. Registrations are weak, cancellable owned
tokens. Callback reports are advisory; they cannot create a grant. Recursive
pressure on the same authority/tier is bounded, while other claims may still
succeed from available capacity. Callback errors retain their causes.

CPU derived weights enroll one responder for their idle cache membership rather
than implementing their own authority-admission retry loop. This lets Host KV
leases reclaim unused expanded weights through the same books. Process-managed
allocations also consult the shared capability and avoid a duplicate physical
pressure pass. Authorities without the capability keep their existing bounded
admission; the capability must not be inferred from a device/vendor identity.

This synchronous bridge does not replace the ticketed host arbitration protocol,
merge independent Host/Device ledgers, fund unregistered allocations under the
process quota, or authorize revoking live holder leases.

### Optional Host workspace upgrades

The governor's `try_allocate_host_workspace` uses non-reclaiming range admission,
including exact requests. Unsupported range admission or insufficient capacity
returns no candidate; it never falls through to mandatory pressure. A known
`BackingAllocationRefused` also declines after provisional grants are refunded.
Ambiguous allocator failures, context failures, malformed ownership and retirement
failures remain errors with their typed causes.

`HostWorkspacePool::try_upgrade` retains the mandatory owner while admitting the
complete candidate, so both owners must fit simultaneously. It preserves existing
capacity and alignment, installs the candidate before physically retiring the old
owner, and retains the candidate if the old release is quarantined. Existing
sufficient owners bypass admission; this proves no issuer callbacks on that path,
not zero synchronization cost or a latency improvement. The synchronous Host EP
service exposes the same optional upgrade using the shared managed-owner restore
guard. Block uses this service for optional NN operation workspace selection.

The execution protocol now carries `ReadyWithPreference` only after required
resource admission, then sends a distinct `Upgrade` owner operation. A fitting
actual pointer/layout skips that operation entirely. Native Session, eager and
plugin adapters retain minimum backing on refusal; Session declines optional
replacement for borrowed child lanes and capture-pinned lanes. Its owner guard
reconstructs physical metadata even when retirement reports an error after a
candidate was installed. Protocol tests and real governed adapter fixtures cover
success and refusal. Ordinary Block advertises its checked dense NN preference
after successful required weight admission.

Refused upgrades now use caller-local `WorkspaceUpgradeAttempts`. It tracks the
binding-issued physical owner identity and a nondominated frontier of refused
layouts. The same or more demanding layout skips the resource service; smaller
or incomparable layouts may try. The frontier is bounded by power-of-two
alignments, rather than the number of operators or tokens. Context/ownership
errors remain errors and never enter the refusal frontier.

Session keeps this metadata in Executor, independently of the allocation wrapper:
normal CPU Run teardown may return the buffer to its pool and later recreate a
wrapper for the same physical owner. Eager keeps it in PreparedKernel and plugin
in WorkspaceLane, separately for each workspace lifetime. A changed owner resets
the state. Successful explicit Session preparation also re-arms it, including a
metadata memo hit. New eager prepared kernels and new plugin lanes start fresh.
Unrelated capacity returns do not trigger immediate retries; this is best effort
within a cold preparation epoch, not an availability notification protocol.
Real unpinned CPU Session tests run 128 warm iterations with stable issuer counts,
then release external pressure and explicitly prepare before a successful retry.
This is callback evidence, not a latency or RSS measurement. Ordinary Block now
uses the same mechanism with one prepared minimum/preferred geometry. Layout
selection checks the actual pointer and all regions before payload access;
shared dense operation eligibility (including NBits) checks address alignment as
well as capacity. Local CPU tests exercise numerical/cache/guard behavior;
x86 packed execution requires its own runtime evidence beyond cross compilation.


## Canonical allocator release and opaque device addresses

`DeviceAllocator` now requires structured `release` directly; the void and
byte-count-only migration interfaces are removed. Unpublished failed ownership
is a typed `MemoryError::AllocationOwnershipRetained`, so manager reservations
and the original mechanism survive a partial or panicking rollback. Unknown
mapped growth stays reserved instead of being reported as observed mapping,
and its operation gate is released.

ORT Host allocations retain their header fast path. Device lease metadata stays
on the Host, without dereferencing device pointers or reserving a device header.
Free failures retain both funding and the originating allocator; destruction
transfers cold retained records to a process-lifetime orphan holder. These are
fail-closed ownership rules, not proof of GPU performance, MLX-internal funding,
or completed integration of every retained pool. Full boundaries and remaining
limitations are in [ALLOCATOR_RELEASE.md](ALLOCATOR_RELEASE.md).


## Native operation resource envelopes

`KernelExecutionContext` carries two independent borrowed views: the existing
Host workspace and an optional `ExecutionResources` envelope. Replacing the
workspace with `for_workspace` preserves the envelope. Routed expert dispatch,
resident input forwarding and the plugin Compute bridge must preserve that
same envelope; a child cannot obtain its own quota issuer from this view.

`ResourceDomain` retains model identity and the actual process manager. Each
explicit `ResourceFunding` retains one registered physical authority and holder.
A model can register both Host and Device sources; missing sources fail without
falling back to another tier. Persistent preparation or the enclosing operation
reserves a `ResourceGrant` from an explicit source with an explicit role. A backend's unsafe `NativeResourceLease`
then owns the funded native backing. Its binding identifies the compatible
native ABI **and provider context**; its target device is independent of the
physical funding tier, including Host-funded UMA devices. Safe callers cannot
relabel the lease's binding, device or resource class.

A `ResourceScope` retains that lease. Borrowing it performs no admission;
cloning it retains the same lease for asynchronous completion or escaped data.
The native implementation must keep its backing, original borrowed-source
owners and provider code/context alive for all outstanding work and data.
Returning an operation's loan must not refund retained native backing. The
funding reservation is destroyed before its source holder and model domain can retire.

This execution interface does not by itself govern an EP's allocations.
Production integration must still prepare scopes from the compilation domain,
partition persistent caches from operation scratch, expose the native binding
to the plugin, and prove completion and escaped-output ownership on hardware.
A functional bounded-arena test is not a latency or throughput measurement.


### Native callback code residency

The C resource view API is negotiated with
`OrtApi.GetExecutionProviderApi("nxrt", 1, ...)`; its contract is
[`nxrt_resources.h`](../../crates/onnx-runtime-ep-api/include/nxrt_resources.h).
Borrowed views expire with their graph/Compute callback. A plugin retaining a
scope passes its original Compute context, which validates the scope's origin
and supplies its caller code image. This adds no quota request.

An async callback may release the last scope and then return into the plugin.
Dropping the last dynamic-library reference inside that release would permit
unmapping its return address. ORT provides no post-callback quiescence handshake,
so modules opting into async scope exports retain one loader reference per
loader handle until process exit. Warm retains do not lock the residency table.
Ordinary providers without async exports keep their normal unload behavior.

The code pin owns neither `PluginRuntime` nor a compiled plan. This avoids a
plan/cache-array/scope/runtime reference cycle and allows model data to retire.
The native lease must still independently own its arena/provider context and
borrowed source data; code residency alone does not establish those lifetimes.
This mechanism is not a proof of safe module unload or complete inference
memory accounting. C/C++ header checks and a native callback-return fixture
exercise the ABI boundary independently of GPU arithmetic tests.


### Explicit retained Session resources

`SessionBuilder::execution_resources` accepts an `Arc<ExecutionResources>`
prepared from the selected provider's actual model domain. It is installed
before warmup and retained for the session; this mode does not automatically
return idle native capacity after each Run. `model_graph(graph, weights)` can
supply a programmatically prepared graph and its original weight owners through
the same builder.

Construction validates the selected domain before and after placement. Root,
control-flow signature plans, native graph kernels, heterogeneous partitions,
decode/verify siblings and explicit CPU worker plans inherit the same envelope.
Their construction may clone the Arc; resident, lazy, routed and kernel-sized
execution borrow it. Native graph compilation carries that same configuration
and rejects a different envelope at execution rather than silently ignoring it.

Scope cloning grants lifetime, not exclusive access. A binding must support
concurrent shared use or serialize the full conflicting operation internally;
separate suballocations cannot overlap and recycling waits for device completion.
Allocator mutex/epoch tests alone do not prove an entire provider execution or
stream implementation can run concurrently. Operation-level serialization, when
required by a backend, belongs to its binding rather than each expert.

These paths prove delivery of caller-prepared resources. Automatic native arena
factory selection, pressure retirement and full-model throughput/residency
measurements remain separate integration work. Explicit factory preparation and
role-aware MLX consumer paths are described below.


### Explicit native arena preparation and cache lifetime

`NativeArenaFactory::load(...).prepare_scope(...)` uses the selected image's
`nxrt_get_native_arena_factory` export and the `nxrt_native_arena.h` contract.
The caller explicitly selects registered physical funding. The adapter checks
that source against the factory and queries both bounds of the explicit
`CapacityRange`. It tries a distinct rounded preference without pressure, then
admits the rounded minimum if the preference is unavailable. Only one funded
grant transfers on entry to native `create`; creation errors are never retried. Native owns that grant
on success and failure; the Host never reconstructs it from a failed result.
The lease independently pins callback code, not the compiled plan.

The resource API's `context_has_resources` reports envelope presence explicitly.
An absent envelope and a missing requested slot are distinct states: missing slots
remain errors. Consumers must not infer optional mode by parsing an error message
or treating any failed lookup as permission to use ungoverned allocation.

The MLX integration fixture allocates actual Metal backing and a real MLX array
under an allocator Loan that retains its ResourceScope. After explicit scope and
model preparation references drop, the escaped array keeps its physical grant;
cross-thread final array destruction returns the charge. This proves the factory
and escaped allocation lifetime, not role-aware full-model execution or latency.

Persistent cache integration must enter the correct scope **before construction
and first evaluation**, because MLX allocation can be lazy. Initializer copies,
constant casts and constant repacks use Weights; generated persistent auxiliaries
and trace constants use SessionWorkspace; generation-bound cross-attention copies
use KvCache; runtime operands, activations and outputs use StepWorkspace. A cache
insertion helper cannot relabel an already allocated Step array. Runtime expert
values cannot become constant merely because their shape repeats. Trace handles
must follow compiled specialization lifetime, without accumulating historical
Step-backed inputs in Plan state.

The resource-enabled MLX consumer now borrows Step once per Compute, switches
scope only for persistent construction misses or generation-bound copies, and
never calls reserve/create from Compute or an expert. `build_cached` evaluates
inside the declared role before publishing. Trace callback context/resources are
installed only during apply and cleared by RAII. The ordinary no-envelope path
remains available to stock ORT; an explicitly supplied envelope with a missing
Step scope fails before publishing output. The bridge implements the standard
OrtApi status readers, so resource failures carry their native error text.

Actual funded public Session and nested If tests compare mixed expert execution
against the original standard GroupedMatMul source over changing bank/scale/zero
values and group rows, observe one shared Step identity and three fixed native
grants, and require complete retirement after Plan/envelope destruction. A
separate int4/int8 block32 projection test requires compiled cache HITs while
runtime weights change. Its old-binary control fails on the second invocation:
Host-read repacking captured the first weights. Dynamic repacking now uses the
seeded MLX tensor's packed-word view instead. These tests establish those paths,
not full-model performance or real KV-cache behavior.

The EP no longer keeps `trace_transient` or takes the TranslationContext arena
into Plan. MLX vector/array values own graph edges, and its compile cache owns
each specialization's inputs, outputs and tape; keeping every trace's C wrappers
was redundant. Original initializer backing remains independently owned. An
actual Metal test keeps one direct plugin Plan live across nine calls with
1–4 rows, requires compiled MISS/HIT/RETRACE and two outputs sharing an Identity
value, and supplies a fresh Step scope for each call. Each previous Step charge
returns before the next call while persistent SessionWorkspace remains charged.
The production retained Session envelope still holds its Step by design; this
test exercises retirement, not per-token admission policy. MLX's own active
specialization cache and its Host metadata remain separate memory-policy work.

The MLX lock preserves all original external versions/checksums. It corrects the
stale root package version, adds the declared IR dependency with thiserror2/syn3,
and adds the already-transitive cc build dependency; unrelated upgrades were
removed. Separate MLX all-target lint cleanup remains before publication.

Generic Arena/Loan managed-input wrapping still copies into funded backing.
The resource-enabled MLX candidate separately imports certified immutable sources:
non-donatable Data and its Metal buffer independently retain the original source,
while a dedicated source allocator avoids retaining the Step workspace. Page
rounding must remain inside the certified full backing; unsupported ranges use
the existing scoped-copy path. Eager and compiled paths share a Plan cache keyed
by actual source identity, range, dtype, and shape. Real tests verify one import
across repeated calls, original grant retention after Store drop, independent
Step retirement, unchanged dynamic banks, and float64 CPU execution. This does
not establish large-bank throughput or resource-overhead neutrality. Packaging
the scoped MLX dependency and cleaning its separate lint gate remain pending.


### Source provenance transport

Selected foreign expert views retain the original bank's `TensorBacking` and
accumulate the expert slice only in `byte_offset`; the backing range is not
narrowed a second time. Host Compute borrows the original positional TensorViews
for the callback duration rather than allocating another owner per input. This
preserves provenance and omitted input positions without promoting a tag to an
immutable-source or funding certificate. The Host output bridge also applies
`TensorMut.byte_offset` once when exposing writable storage through OrtApi.

The source catalog matches these tags against original retained maps and the
private receipt issued by `ResourceMappingAdmission`. It checks actual same-model
Domain, Weights/Host funding, full backing capacity, address, and checked view
bounds. Public provenance or an address alone grants no permission. C source
queries borrow the live Compute context; explicit retain creates an independent
original map/grant/policy owner plus a code-image pin. Lookup and retain never
map another file, copy payload bytes, or issue another payload grant.


### Engine Host mappings and CPU session domains

Engine Host planning creates one `NativeHostSources` pair before the first
external mapping: its resource domain and exact mapping-admission allocation
remain together through the final governor and shared workers. The original
mapping receives its source-aware grant directly from the existing Host books.
Sharing that same live mapping retains its original capacity owner without
adopting an old receipt or reserving the same backing again. Planning may release
its mapping before final loading opens a new actual mapping; that new lifetime
is admitted normally and receives its own capacity owner. CPU resource attachment
verifies the actual process manager and registered Host authority once during
construction.

CPU Native decoder and component sessions receive this domain before model
loading, allowing the common Session source catalog to retain the real mapped
owners. This adds no per-token admission or domain checks. Unknown custom
mapping receipts remain eligible only for the copying path.

Rust `EngineConfig.native_device` can explicitly supply
`NativeDecodeDevice::Plugin { plugin_host_resources: Some(NativePluginHostResources::Arenas(capacities)), .. }`
for Weights, SessionWorkspace and StepWorkspace. Each actual decoder/component
session prepares all three scopes once, before model compilation, using the CPU
provider's same model domain and original Host funding. The plugin reports its
actual rounded capacities; these reservations use the existing books, not a new
ledger. Missing governed Host resources, an unavailable native factory, or failed
capacity admission aborts cold loading with an error. Standalone decoder loading
without governed Host resources rejects `Some`; use the governed Engine load path.
No capacities are guessed.
The three fields are `CapacityRange` values. Group preparation may release an
incomplete preferred group and retry all minima once, only after typed capacity
admission refusal; this prevents an earlier preference from permanently crowding
out a later minimum. It never retries native creation or ownership errors.
Cloning the configuration creates independent arenas for each new session.
`Some(NativePluginHostResources::MappedWeights)` admits original file mappings
through the same Host domain and exposes them to the plugin without allocating
native arenas. `plugin_host_resources: None` preserves unscoped execution.
Resource preparation adds no warm-run quota calls.
CUDA resource setup is unchanged. Composite workflow planning with its separate
fixed-reservation profile is not yet a certified Engine source path; explicit
plugin arenas alone do not certify an otherwise unadmitted mapping receipt.

### Plugin semantic inventory and compiled ownership

`nxrt_semantic_state.h` defines an optional cold query on the actual
`OrtNodeComputeInfo` returned by the selected plugin image. A complete
`STATELESS` declaration certifies that output-affecting mutable state is explicit
in graph inputs/outputs and any retained caches are discardable and recomputable.
Missing interfaces, unknown declarations, invalid tables and query errors retain
the portable snapshot/restore refusal with their original cause. Arena support
or a provider name cannot certify semantic state. Queries run once after Compile;
execution and repeated inventory use the cached declaration.

Each plugin-fused IR node retains its actual compiled kernel and a private
provider identity through an opaque runtime artifact. This replaces the shared
mutable provider compilation slot. Different graphs can reuse a provider without
overwriting each other's plans. IR cloning shares the actual artifact; ONNX
serialization cannot carry or reconstruct it, and numeric fusion attributes
cannot select executable code. Full graphs still reach GetCapability. Existing
opaque artifacts are not compiled again; a claim mixing an existing artifact
with fresh nodes must be split at that runtime boundary.

A stateless declaration does not certify original mmap sources or create an
independent mutable plugin state participant. RNG, hidden recurrent state and
unaudited cross-run cache modes require a complete participant before portable
snapshot/restore can admit them.

### Original initializer ownership during plugin compilation

Plugin graph projection borrows the model's explicit `InitializerResolver` only
while preparing a claim. Its `retained_bytes` method returns the original
`TensorBytes`, including the backing map, mapping admission, and grant owners.
The ABI bridge does not reopen weight files, maintain a process-wide mmap cache,
or copy numeric inline initializer payloads. A missing external owner fails with
an error naming the initializer and the required resolver contract.

Each claim retains only its closed initializer dependencies: positional
boundaries, selected nodes, and recursively captured lexical constants. This
preserves whole-graph capability inspection without making a compiled claim pin
unrelated files. Runtime expert-bank inputs remain runtime inputs rather than
being promoted to fixed initializers.

The compiled `PluginRuntime` acquires immutable initializer owners **before**
calling foreign `Compile`, including partial-info/error cleanup. These owners
outlive every kernel `ReleaseState`, `ReleaseNodeComputeInfos`, EP release, and
factory release callback; they are destroyed before the code-image owner. Owners
held only by a temporary `HostGraph` or an individual kernel are insufficient,
since the runtime releases compute infos as a batch after its final reference.

`HostInitializer` admits only owned immutable bytes or strings. The mutable-data
ABI rejects this storage through a shared borrow, before forming a mutable Rust
reference. Numeric storage length uses the IR's checked packed-byte geometry,
including empty tensors with a zero extent after an overflowing dimension prefix.
Session graph-kernel preparation passes a stack-borrowed resolver, so this cold
ownership protocol adds no per-dispatch Arc retain/release or payload admission.
