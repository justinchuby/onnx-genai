# Allocator release and retained ownership

`DeviceAllocator` has three required operations: ordinary allocation, structured
terminal `release`, and device identity. Virtual backing and shared mapping are
independent optional capabilities. There are no void-release or byte-count-only
compatibility methods.

`AllocationReleaseOutcome` is `must_use`. `Complete` proves that this allocation
was released or transferred into the allocator's pool; zero unmapped bytes is a
valid complete result. `Failed` promises unchanged ownership. `Quarantined`
reports the actual partial unmapping and the residual ownership. A callback panic
cannot prove unchanged ownership and becomes `CompletionUnknown` with no inferred
mapped refund. A pool retaining physical storage must separately retain its
physical funding; a client's completed release is not an RSS measurement.

If allocation fails after acquiring backing and rollback cannot prove release,
`MemoryError::AllocationOwnershipRetained` carries the incomplete outcome. The
binding and process manager preserve the allocating mechanism/context and
provisional capacity. Identity generation happens before physical allocation,
so identity exhaustion cannot create an unidentified allocation to roll back.
The exceptional unidentified path conservatively pins capacity until process
exit; it does not manufacture a successful settlement.

A commit callback panic is not proof that submitted provider work finished.
The manager catches the unwind and quarantines the known allocation and both
charges without invoking physical release. An explicit
`AllocationStepError::retained` during commit has the same meaning. Confirmed
provider-context termination can settle that identified ownership. Ordinary
callback errors still use structured rollback; a complete physical release is
required before refund. Escaped owned views can refuse release preparation and
still keep the original ownership and funding visible.

A failed mapped-growth transaction can have unknown residual mappings. Its
requested upper bound remains `reserved_growth_bytes`, separate from observed
`mapped_bytes`. Only unused physical capacity is returned. The operation gate is
released even when ownership remains unresolved, so subsequent growth does not
wait forever behind the failed operation. Known residual mappings continue to
use their reported retained byte count.

## Reuse and unpublished rollback

Ordinary retirement may transfer a completed allocation into a funded idle
pool. Unpublished constructor rollback instead requests backing release for its
exact original allocation. `DeviceAllocator::release_backing` supplies this
stronger boundary: its default refuses without mutation, rather than treating a
possibly pooled `release` as evidence. `HostAllocator` frees the original
allocation; `LargeAllocCache` bypasses its own retention and forwards the strong
request to its inner allocator. It does not flush unrelated idle blocks.

`DeviceBuffer` carries an opaque, one-way `BufferRetirement` intent. Marking a
buffer does not prove completion, change borrowed ownership, or bypass device
fences. Forwarding execution providers pass the original buffer unchanged. CPU
reads the intent before extracting managed ownership, bypassing both activation
and workspace reuse when requested. A workspace adapter that would reconstruct
a reusable descriptor refuses an already marked owner without taking it.
Raw ownership escape returns the intent alongside the allocation; restoring it
cannot clear a stronger requirement.

Host tensor construction and executor initialization retain provisional guards
until validation and upload/fill succeed. Errors and unwind mark only their own
unpublished buffers. Existing unsafe-completion paths still quarantine the
original owner and its charge. Successfully published tensor/array retirement
remains eligible for reuse: tests first account for funded idle backing and then
explicitly trim it before asserting physical release. Failure rollback retains
its physical-zero and exact-quarantine checks.

CUDA currently rejects the stronger request with retained, funded quarantine;
its physical pool still needs ordered, per-owner nonretaining retirement.
Ordinary CUDA retirement retains its existing deferred fence ordering. This
limitation is not proof of CUDA physical rollback support.

## ONNX Runtime allocator callbacks

Host allocations keep their lease in an aligned Host header. Successful Host
allocation/free retains the existing path without a side-table lock. Device
addresses are opaque: the Host keeps their leases in a side table and returns
the original device base, with no header offset or charge for a nonexistent
device header. Device duplicate Free is rejected before a second allocator call.

Only a complete release returns the lease and reduces live charge. Failed,
partial and panicking releases retain the lease, originating allocator/context,
address and outcome. ORT's Free has no error return, so the adapter records an
inspection snapshot and a diagnostic. Dropping the adapter transfers these
records to a process-lifetime orphan holder; destruction alone is not evidence
of physical release. Neither partial nor unknown releases are automatically
retried using the original tuple. The standalone ORT orphan holder currently has
no production context-termination settlement API; it conservatively retains its
funding. Tests discharge only their own records after their fake backing/context
has actually been terminated.

These rules cover allocations issued through this contract. MLX's internal GPU
allocator is still outside it: global memory limits and memory counters do not
supply allocation ownership or permit a refund. The real MLX correctness test is
not evidence that its internal GPU payloads have been funded by this interface.

The raw `LargeAllocCache` remains an ordinary system-Host optimization. Managed
CPU domains instead use `HostPayloadCache` over uncached Host backing, retaining
the actual original owner and charge, including for small outputs. Standalone
raw allocations and managed payloads keep distinct policies; this does not
prove that every cached physical byte in the process is governed.
