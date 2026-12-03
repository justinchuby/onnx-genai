# Temporary synchronous Host arenas

`InferenceSession::validate_temporary_host_arena(funding)` checks the loaded
storage, fixed-width tensor inventory, and actual ordinary Host funding proof.
Successful readiness does not execute a model, allocate an arena, or reserve
capacity. It is not a guarantee that later admission fits the remaining quota.

`begin_temporary_host_arena(funding, maximum_runs)` reserves a checked metadata
capacity and returns a non-cloneable, executor-bound `HostArenaTicket`. The
positive run bound covers temporary kernel variants and their descriptors.
Original buffers, shapes, views, kernel bindings, cache and workspace containers
are preserved by ownership moves. Immutable initializer aliases retain their
actual inline data or admitted external mapping, not an unrelated model catalog.

Cold symbolic sessions need no warmup execution. At the sealed initial,
unfinalized artifact epoch, a synchronous Host boundary only synchronizes
initializer work when no execution validation receipt exists. The first actual
run still resolves shapes and must complete the canonical artifact readiness
gate before dispatch. Pending, failed and later epochs do not use this cold
boundary. Missing or invalid ordinary inputs are rejected before a default
execution validation receipt is issued, so the same cold session remains
retryable and its original input error is preserved. Caller-owned binding
submissions retain their existing validation protocol.

Only an explicitly synchronous Host provider and known fixed-width tensor
storage are supported. Packed fixed-width types use their bit width. Variable-
width runtime tensors, nested/container/shared-element owners, captured or
parent-borrowed workspaces, writable/default-overridable initializers and
heterogeneous execution are rejected before arena admission. Ordinary Session
string execution is unchanged. Immutable `string_initializers` remain attached
to the original session; this restriction does not mean they are lost.

Use `run_in_temporary_host_arena` with the original ticket for each private
invocation. Returned fresh tensors carry physical-retirement intent through
their actual original provider owner. This does not mark an old published owner.
The allocator may reissue a previously idle block with no active borrow. Private
retirement may physically release such a block and accurately reduce both
ledgers; cached idle bytes are not a promise to keep an allocation alive. Every
old live owner, pointer and value remains preserved. Arena-owned private backing
retires at finish. A caller-held returned `Tensor` remains readable and retains
its original EP and real payload credit until its last owner drops; finishing a
ticket does not steal that data. Failed-transaction baseline assertions must
first drop all private returned values. This distinction does not change ordinary
allocation policy or trim the global pool.

Ordinary execution is unavailable while a ticket owns the temporary arena.
`finish_temporary_host_arena` consumes the ticket and restores the original
containers, then synchronizes, releases temporary backing and waits for original
provider settlement. All contents and the actual state Box are destroyed before
the Box-external metadata credit is released. Semantic node, KV and RNG state
are a separate complete decoder undo responsibility; restore that boundary only
after finishing the arena, not by reconstructing it from cached shapes.

A model error or kernel panic still requires finishing the ticket. A foreign
consumed ticket cannot restore either owner's storage; the original session
retains its frame until safe Session Drop. Dropping or forgetting a ticket does
not refund its capacity or permit ordinary execution; safe Session Drop attempts
its complete cleanup.

Provider sync, release or wait errors and panics permanently poison this session.
The original containers are restored, but reuse is refused. The actual unsettled
Box, retained initializer/provider owners, backing and metadata credit remain
charged, including after Session Drop. No trim, replacement grant or pretend
release clears this state. Fix the provider and restart the runtime process to
reclaim permanently retained capacity. This conservative failure behavior does
not establish asynchronous device support.

Descriptor admission derives real wrapper layouts and bounded container
capacity. It is not a complete Host/RSS claim for arbitrary provider kernel
internals, graph/protobuf objects, Rust allocator bookkeeping or diagnostic test
instrumentation.
