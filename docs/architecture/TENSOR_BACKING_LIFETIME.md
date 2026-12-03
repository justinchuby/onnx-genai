# Tensor backing lifetime

The existing `TensorBackingOwner` holds one actual `DeviceBuffer`, its original
execution provider and any foreign import guard. Its final drop hands that same
buffer back to the provider. This preserves the original managed allocation and
charge; a provider may return it to funded idle storage or quarantine an uncertain
release. A retained owner never issues a new reservation. A raw buffer transfer refuses
an attached foreign import guard and returns the complete owner to the caller.

The current implementation uses this owner for Sequence and Optional values,
and for explicit Rust `DeviceIoBinding::retain_input_backing()` registration.
That cold operation requires the exact managed allocation and a provider-issued
`StableInputBacking` proof. The governed CPU ordinary-buffer domain certifies
only its own private HostAllocator mechanism; foreign domains, borrowed aliases
and providers without a physical stability guarantee are rejected.

The binding keeps a separate writable invocation descriptor. It never obtains a
mutable reference to the allocation descriptor inside the shared owner. Existing
synchronization, validation consumption and graph retirement still run at binding
Drop; final allocation release and validation-slot retirement wait for the last
backing lease. Cleanup failure quarantines the original allocation and charges.
An unsuccessful validation unregister retains its registration and provider/code
context rather than destroying unproven state. Mapping mutation is disabled after
export; logical layout changes remain subject to the existing extent checks.

Rust dispatch now borrows `RetainedInputBacking` from explicitly registered
bindings and carries it through genuine tensor views and borrowed control-flow
captures. `ExternalBindings` ties source tables to the invocation lifetime;
reusable scratch keeps geometry but clears source references and indices. Input
metadata stores a graph value, resolved against the current binding table, so
reordering bindings cannot select a previous invocation's owner. Materialized
strided inputs and copied host inputs carry no source capability. Persistent
captures and Loop/Scan formal inputs retain their existing materialization rules.

These queries neither clone an owner nor request quota. Only an explicit cold
`retain()` clones the original owner. This is a lifetime capability, not proof
that a publicly mutable view descriptor is valid: a native export boundary must
still check the current device, range and layout against its source owner.

The C ABI `nxrt.input_backing` v2 table exports this allocation-lifetime capability
independently of resource envelopes and immutable source certification. It checks
the current device, pointer, offset and signed/packed strided extent before info
or retain. A native cache compares its retained owner with the current input via
`same_context_input`, using the complete allocation identity; it must separately
match exact layout and partition handles by the actual host API table instance.
The owned handle stores the original owner and geometry snapshot plus an
independent callback code pin, never a Plan/Runtime pin. Ordinary queries do not
clone ownership or request quota. The companion MLX EP must be built against
the same v2 SDK; the host ABI alone does not prove GPU completion or access safety.

## Separate lifetime from access

A backing owner prevents deallocation. It grants neither a safe mutable slice nor
permission to access the allocation outside an invocation. Kernel input/output
access and completion rules still apply.

Sequence elements are immutable values. Their existing restoration path replaces
a backing when another value still owns it. A persistent KV lifetime pin has a
different purpose: its caller intentionally updates the same backing across
invocations. It must not enter Sequence's copy-on-write restoration path. Doing so
would allocate and copy on subsequent tokens.

Keep the owner generic, keep aliases explicitly read-only, and express mutable
access in the binding/invocation that holds the exclusive access authority.

## Unproven completion permanently revokes the original owner

`RetainedInputBacking::invalidate_completion()` invalidates the same original
owner shared by every retained handle. The state is permanent: retaining again,
changing logical shape, replacing a native cache entry, or a later successful
synchronization cannot restore access. Final release preserves the original
allocation and funding in quarantine rather than returning it to an idle cache.

The v2 `invalidate_context_input` callback selects the actual positional owner
without validating the failing view's shape or extent. A valid invocation-only
input has no registered owner to revoke and is a no-op. An invalid context/index
is an error. Call it for every possibly used input after completion cannot be
proven; a malformed descriptor must not prevent revoking its real owner.
Info, retain, equality and retained-handle info queries reject invalidated owners
with a diagnostic. Consumers must propagate that error, not treat it as an
unsupported wrap and read the bytes through a copy fallback.

Device bindings reject safe reads, writes, snapshot/restore, argmax, token writes,
re-registration and execution submission after invalidation. Mapping edits remain
disabled after export. The guard borrows the owner and reads its shared atomic;
it never clones the owner or requests quota. Unsafe raw-pointer users retain
responsibility for their own accesses.

The native consumer must still join outstanding work on every error/panic before
returning Compute. If that join fails, it must revoke all registered original
inputs and permanently refuse further execution of that compiled state. This
revocation does not establish completion for unregistered storage, and it does
not replace native Data/buffer retention through actual device completion.
Native integration requires the failure-path Metal regressions below; Rust-only
owner and ABI tests cannot establish that device contract.

The MLX companion separates physical storage completion ownership from `Data`
alias uniqueness. Completion retains the original storage, deleter and allocator
origin without creating an array alias that disables donation. A later command
buffer still keeps storage live when its original allocation epoch has completed.
All C++ consumers, including mlx-c, must use the same rebuilt SDK after this
storage-layout change. Fresh storage ownership adds metadata allocation work;
zero new quota requests is not a claim of zero latency cost.

## Cold export boundary

Register a persistent input by transferring its real owning tensor/buffer at a
cold binding boundary. Reuse `TensorBackingOwner`, including its import guard.
Ordinary borrowed `&Tensor` inputs remain invocation-bounded. Do not move storage
out of a shared tensor reference, copy an owning `DeviceBuffer` token, or install
an empty `Arc<()>` as a lifetime proof.

An opaque EP-facing lease should expose stable backing identity, device and
extent. Retain clones the existing owner; release consumes one handle. It should
pin just that allocation and its necessary provider/code context. The host must
validate a view's byte range, offset, strides and device against the actual
owner before exporting it. Buffer identity includes allocation generation; raw
addresses and Mach VM object pins do not prove original quota ownership.

Retained inputs need a dispatch path that preserves the borrowed lease reference
without cloning an Arc for every tensor on every token. Clone only when a native
cache first retains a backing or installs a replacement. Prepare bindings once
and reuse them across calls; no per-token or per-expert quota admission belongs
in the export path.

## Admission and protocol negotiation

Resolve persistent-export capability at cold binding/compile time. An incompatible
consumer must fail clearly before a persistent entry is installed; an API-version
error must not be mistaken for the absence of a resource envelope. Export only
backings whose actual owner, device and extent are known. Foreign ownership also
requires its real import guard to travel with the backing.

## Backing stability

Allocation lifetime does not by itself keep a virtual-memory mapping unchanged.
A retained reservation may still permit decommit, remap or a change in its
committed ranges. An old native wrap can then retain different pages from the
current tensor, even though the reservation identity and virtual address match.

Persistent export must carry a provider guarantee of stable backing for the
retained range, or an actual mapping lease/generation that pins its original
physical ownership and charges. A plain allocation identity or a VA extent is
insufficient. Stable Host allocations are the first integration; virtual-backed
providers must supply the additional mapping contract before persistent export.
The consumer should receive one opaque validated lease instead of implementing
provider-specific VMM rules or reissuing page quota itself.

## Native consumer contract

A native cache keys its wrap by backing identity and the exact range/layout it
uses. Both MLX Data and its native buffer must keep the same real owner alive
through escaped arrays and actual device completion. Replacing a caller binding
must not let an old wrap identify a new allocation at a reused address.

For mutable host inputs, retain the existing completion barrier before Compute
returns. Lifetime retention alone does not permit overlapping later host writes
with outstanding GPU reads. Work that escapes Compute additionally needs an
explicit access/completion guard.

Keep immutable source certification separate: a mutable KV owner is not an
immutable mapped-weight source. An invocation-only input cannot silently become
a persistent wrap. Its caller can explicitly register an owning persistent
binding when that lifetime is required.

## Why an OwnedView is insufficient

`OwningAllocation::view()` blocks release while the view exists and hands a
refused owner back to its caller. Dropping that owner without arranging a later
release can quarantine it. `OwnedView::drop()` only lowers a view count; it does
not own the final structured deallocation. Retain the original backing owner
instead of using an outstanding-view count or a quota-scope pin as its substitute.

## Required validation for persistent mutable export

- Drop the caller first and the native wrap last, and test the reverse order.
- Keep multiple aliases and replace a binding while an old wrap stays live.
- Verify repeated token use leaves issuer activity unchanged.
- Verify old and new backing identities and layouts cannot be confused.
- Release the final owner on another thread.
- Keep original charges through pending GPU work and structured release failure.
- When the provider caches released allocations, trim funded idle storage before
  requiring ledger/process usage to reach zero.
- Preserve Sequence copy-on-write and foreign import-guard release ordering.
- Inject an error and a panic after GPU encoding, before the ordinary wait; prove
  Compute waits for a blocked GPU read in scoped and registered-unscoped runs.
- Refuse every safe binding access and later compiled execution after an injected
  failed join; retain the exact original charge in quarantine.
- Retain physical storage before a primitive can throw, including without a
  resource envelope; completion retention must not create a semantic Data alias.
- Prove a real next GPU primitive reuses the same pending output buffer and
  produces the correct result; donation eligibility alone is insufficient.
- Keep real Data aliases non-donatable and delay original-epoch release until
  the last later storage lease retires.

The shared immutable initializer test in `executor/resources_tests.rs` already
proves same-scope reuse and distinct-domain retirement with actual Metal runs and
negative controls. Mutable export needs the additional access/lifetime coverage
above. Throughput and metadata overhead require separate measurements on the
actual execution path.
