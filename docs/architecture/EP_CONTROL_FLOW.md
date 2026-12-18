# Whole-graph EP claim and control-flow execution

An EP needs the owning graph, its nested bodies and lexical bindings to recognize
control-flow patterns. A leaf `supports_op(Node, ...)` query cannot express this.

`ExecutionProvider::claim_graph(&Graph)` is a pure structural query over the
complete owning graph. Use the IR pattern matcher for recognition. Return live,
unique graph-local anchor IDs; `GraphKernelClaims` validates the result. Claims
are queried again after structural rewrites, so providers must not retain arena
IDs across graph revisions or allocate executor artifacts during discovery.

For each accepted anchor the runtime calls `get_graph_kernel(GraphKernelRequest,
shapes, opset)`. The request includes the same complete owning graph, the anchor,
and its boundary input slots. ONNX positional slots, including omitted optional
inputs, stay intact; distinct lexical captures follow in value-ID order. Native
compilation supplies the executor's private artifact namespace. Foreign ORT
callbacks explicitly use `GraphKernelScope::Unscoped`; providers that require
executor-owned artifacts must decline that scope.

Ordinary nodes follow the same positional contract through `supports_op`,
`get_kernel` and execution. A plan preserves every source input slot, including
trailing `None`; it cannot shorten metadata while leaving the source node intact.
Absent slots carry `DataType::Undefined` and an empty shape. A present scalar
also has an empty shape, so shape alone does not determine presence. Operator
schema/EP checks still reject arity beyond the supported signature.

A claimed `If`, `Loop`, or `Scan` executes the compiled EP kernel. Compilation
and execution errors propagate; they do not switch to another implementation.
Unclaimed control flow retains the existing session implementation. No generic
control-flow interpreter was added to the EP layer.

The session's Loop/Scan transport copies fixed-width element bit patterns,
including packed two- and four-bit tensors. Scan slices and stacked Loop/Scan
outputs pack elements contiguously, without padding between rows or iterations.
This transport is host-orchestrated; it does not imply packed arithmetic or
whole-graph CUDA placement.

## Native CPU graph compiler

The shipped CPU plugin injects `NativeGraphCompiler` through the EP API's
`GraphKernelCompiler` hook. It isolates each claimed If/Loop/Scan and recursively
retains its bodies, then uses the existing native executor. There is no second
control-flow interpreter. The CPU facade and hook-free execution leaf share one
immutable registry, allocator, memory-resource family and lazy workspace pool.
Root and child executors retain the same leaf and canonical `WeightStore`.
Graph-kernel roots and their children enter the selected host executor directly.
On a child-plan cache miss, the executor passes the specialized body and its
owning context to the compiler supplied by its caller. The session compiler
still consults session placement policy; the graph-kernel compiler uses its
original host provider. Mixed execution is owned by the session plan, not the
selected executor. A mixed child is rejected before caching: the parent's
workspace can only be lent to an executor using the identical provider.
Configure the allocator before sharing the execution context; `with_memory`
returns an error rather than splitting an already-shared resource family.

Provider passes, post-pass EPContext handling, and local function legalization
run during graph preparation. Plan assembly takes the prepared graph and its
selected provider under the same artifact transaction.

`NestedGraphPolicy::PreserveForOwner` prevents ORT's innermost-first partitioning
from replacing body operators before the owner can match them. The plugin
leaves nested callbacks intact and queries the complete outer graph. An
unsupported owner remains unclaimed; this policy does not promise independent
leaf partitions inside it. Providers using ordinary leaf compilation retain
`PartitionIndependently`. Graph claims validate their own boundary contract;
they do not require a duplicate leaf-registry entry for the control-flow owner.

This compiler accepts fixed-width host tensor boundaries, including empty
required tensors, and Scan-9 or newer. Sparse or unavailable immutable storage,
unsupported body operators and string/container boundaries are declined.
A configured compiler retains its supplied source store; the default plugin
compiler can use owned imported inline metadata, but does not acquire ownership
of foreign Compute pointers or open a new mapping for unresolved weights.
Outputs use the owned kernel-sized-output ABI. `HostOutputBytes` can retain
an admitted output Tensor directly, preserving its allocator and funding owner
instead of copying its payload into a second Vec. Both the native executor and
ORT still validate the complete output list before publishing any result.

ORT imports bounded immutable facts before both root and nested EP queries.
Every fixed-width scalar is eligible, including boolean loop conditions; the
existing INT64/FLOAT32 non-scalar policy, rank/byte budgets and host-only data
access remain unchanged. Packed scalar sizes use checked storage bytes, and
native-endian values preserve their exact bits in little-endian IR (complex
real/imaginary components retain their order). Reapplying the same source facts
reuses their owner without cloning the graph.

A readable local initializer with no ORT boundary slot needs backing even if no
optimizer changed it. The partition's existing constant arena supplies that
storage once at compile time. Unchanged boundary defaults still use current ORT
inputs, unresolved declarations never grant storage, and large source banks
retain their existing ownership/admission requirements.

## Lexical dependencies

The IR owns capture analysis through `Graph::required_outer_names` and
`captured_inputs_by_node`. Formal inputs, producers and initializers shadow
ancestor names. Transitive captures propagate through intervening scopes.
Topological sorting, GraphView partition convexity, partition boundaries and
native liveness all include these dependencies. Formal operator input lists
remain separate from captures, preserving operator schemas and optional slots.

Nested session executors prepare their template before copying dynamic captures.
A readable, immutable initializer in the nearest parent scope becomes a local
initializer backed by the same inline owner or external-file descriptor. The
child retains the identical provider instance and WeightStore, so external
weights use the existing mapping and workspace loans retain their provider
identity. Descendant-only captures acquire an intermediate local owner and can
share it again at the next nesting level. Conflicting child type/shape facts
fail with the capture name and the expected storage metadata.

Overridable initializer defaults and ordinary inputs remain dynamic. Local
formals, initializers and producers shadow ancestor storage; unavailable
initializer bytes do not grant a storage capability. Dynamic captures keep their
existing copy path. Inline storage retains the existing alignment policy, which
can require a one-time child initialization copy; external host mappings retain
their existing dtype-aligned borrowed-buffer path. This does not expand If output
memoization, retain run-scoped pointers or create additional memory governors.

Nested session executors close their graph over actual ancestor bindings before
claiming it. ORT also invokes GetCapability independently on nested scopes; the
outbound reader closes only such a callback root using the enclosing node's
implicit-input descriptors. Recursively imported bodies keep their ONNX formal
arity and lexical links.

Child plan lookup reads borrowed dtype/shape metadata directly from formal
inputs and either owned or scoped captures. It checks the most recent plan
first, preserves that plan in place on a hit, and copies shapes into an owned
signature only on a miss. The existing bounded LRU still admits distinct
geometries and evicts the oldest signature. Missing captures remain named
errors, including when another input's geometry already differs.

## Runtime input loans

A run scope holds the executor borrow until every temporary input alias has been
removed. Normal execution reports cleanup failures explicitly; unwinding also
restores parked input buffers before caller tensors or prepared child captures
can be released. Parent and child runs each own this scope, and the original
kernel panic continues to propagate. An unwound run leaves workspace completion
pending. Cleanup drains all remaining loans even if deallocating a replaced
parked allocation reports an error, then returns the first cleanup failure.
The scope adds no allocation, memory-governor request or provider callback to an
already-clean run.

`nxrt_ep_api::HostTensorRef<'a>` and `InferenceSession::run_host_inputs` expose that
same run boundary to contiguous fixed-width host storage without manufacturing an owning
Tensor or a fake import guard. Shape and backing slices remain borrowed for the
call. Construction checks addressable storage size and backing capacity; padding
is excluded from logical data. Existing dtype/shape checks and input alignment,
read-only, shared-storage and graph-output guards still select direct borrowing
or the ordinary upload path. Owned Tensor inputs and borrowed views use the same
run implementation, including managed-string handling on the owned path.
`Tensor::borrow_host` preserves a certified original backing only when the view
fits that allocation.

This entry point returns tensor outputs and currently rejects heterogeneous
plans explicitly. It preserves existing staging allocation policy: direct input
borrowing removes the payload copy, but does not yet remove the owned input
buffer reserved before binding. Immutable ancestor banks should still use their
canonical initializer owner and the child-template sharing path above. A
run-scoped host view never authorizes retaining foreign Compute pointers as
session-lifetime initializer storage.

The native graph bridge uses a private synchronous external-input scope.
Aligned host inputs and their contiguous lexical capture views are lent through
every child using the current backing address. Static construction defers input
buffer sizing until run-time ownership is known, so even a cold child does not
reserve an unused bank-sized staging allocation. Unaligned or noncontiguous
captures retain the checked materialization path. Loop-carried values, scan
slices and published outputs retain their existing transport semantics.

Scoped bindings cannot use capture/replay or a pinned workspace lane. They
explicitly disable decode pointer memoization; success, errors and unwinding
clear scratch pointers and signatures while preserving reusable geometry and
child-plan caches. Workspace ownership is coarse: children loan the root lane;
a separately entered native host graph completes its own lane once per call.
No quota request or new allocator is introduced per captured bank or iteration.

## Runtime output shapes

Known-rank metadata and unknown rank remain distinct: `Some([])` is a scalar;
`None` is unknown rank. Actual input shapes seed unknown-rank bindings on each
run. Decode memoization remains available for known-rank graphs and is disabled
when unknown rank makes shape substitution insufficient.

Graph kernels can use ordinary preallocated outputs when concrete geometry is
known, or opt into `Kernel::execute_kernel_sized`. The latter reports owned
payloads with actual dtype and shape. The common validator checks all outputs
before publication, including optional slots, dimensions, arithmetic overflow,
dtype and exact payload length. Native external-output capacities are checked
before copying any result. Existing binding ownership, memory budgets, sealed
constant overrides and strided-input materialization still apply.

The native sized-output path currently requires host-owned fixed-width tensor
payloads and host-accessible inputs. Device-workspace sized outputs and container
boundaries are rejected explicitly. This is not a claim of CUDA execution or
CUDA graph-capture support for control flow.

## Plugin bridge

The native ORT graph projection exposes nested graph names, stable parent links,
implicit inputs, inherited operator sets, IR version, symbolic dimension names,
and the distinction between unknown rank and scalar. Outbound import preserves
scalar/list attributes, tensor attributes and binary string contents; attribute
read errors include the owning node and attribute instead of dropping metadata.
Tensor-attribute OrtValues and shape descriptors have explicit owned lifetimes.
For typed proto3 INT/FLOAT attributes whose zero field is omitted on the wire,
ORT 32's explicit field-absence response is decoded as the protobuf scalar
default; other attribute errors still propagate. Real ORT conformance includes
zero-valued integer and float attributes so a reader cannot silently decline
the complete graph at this boundary.
Large initializer payloads remain lazy; discovery does not copy all weights.

For a fused plugin node, the ABI bridge retains the selected claim's source
graph and compiled kernel together. The executor replays that graph using
current shapes and available runtime shape operands. The same artifact queries
certified retained Host KV tails from the pinned plugin image; model-authored
attributes grant neither capability.

For native legacy-plugin claims containing nested bodies, Compute may allocate
owned outputs with their actual runtime geometry. Ordinary plugin tensor-DAG
claims retain preallocated output dispatch. Both paths share the existing
per-thread plugin-state lifetime, bounded state map and Compute error handling.

ORT's name-only subgraph API cannot faithfully distinguish GRAPH-list elements;
the bridge rejects those instead of inventing names. Its STRINGS byte format
uses NUL delimiters; export rejects embedded NUL within a list element. Scalar
STRING and string tensor payloads preserve embedded and trailing NUL bytes.
The recursive ABI transport has an explicit nesting limit of 128.

## Evidence

CPU conformance uses structural EP patterns for If, Loop and Scan, compares
results against the existing CPU control-flow implementation and independent
math, and asserts zero session subgraph executions for claimed programs. Cases
include changing captures and output lengths, zero iterations, omitted Loop
conditions and malformed dynamic payloads. Separate tests traverse the complete
native C graph/claim/Compile/Compute bridge and a real ORT session. Execution
counters ensure host fallback cannot satisfy the real-ORT test.

## Host output ownership across bridges

`KernelSizedOutput::bytes` accepts either a moved Vec or a retained host owner.
Retained owners are placed at their final Arc address before one immutable byte
slice is recorded; shape validation and publication use that same snapshot.
Cloning a retained payload shares the real owner. No run-scoped foreign backing
or fake import guard becomes an output owner.

The routed plugin keeps storage authority explicit: writable host vectors,
immutable returned payloads, and borrowed ORT scratch are separate variants.
Subsequent nodes read returned payloads directly. Mutable output construction
rejects an immutable prior result. At the last reader, vectors return to the
existing pool, returned owners release through their original allocator, and
ORT retains responsibility for scratch. Fixed-shape outputs write directly into
ORT-allocated output tensors (`crates/nxrt-ep-plugin/src/compute.rs`);
only kernel-sized outputs whose shape the kernel computes at run time require a
materialization copy into caller-owned output storage. This removes the
intermediate Tensor-to-Vec copy, not all dynamic-shape output transport.

For independently placed expert programs that retain native routing and final
publication inside control flow, see [Routed expert bodies](ROUTED_EXPERT_BODIES.md).
