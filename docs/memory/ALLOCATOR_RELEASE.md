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

The legacy `LargeAllocCache` is an ordinary system-Host optimization, not a
governed retained-payload pool. Migrating that retained backing into a funded
owner pool without losing its measured reuse path remains separate work. This
change does not prove that every cached physical byte is governed.
