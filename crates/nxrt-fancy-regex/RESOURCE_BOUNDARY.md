# Maintained matcher resource boundary

## Local execution guardrails

`ExecutionBudget::precompiled(fuel, scratch_bytes, probe)` bounds one regex
operation's dangerous loops and simultaneously retained scratch. It uses the
actual cancellation probe and cannot compile new matching programs. It does not
reserve Host/process credits, estimate RSS, or issue a request-wide work currency.
`accounting*` is a standalone compiler/test policy for conservative cumulative
traffic, not physical ownership. Ordinary APIs outside a binding retain upstream
unbounded behavior; Engine callers must select the actual local policy.

Thread-affine bindings restore the prior synchronous adapter context. Iterators
capture their construction context. Returned captures and shared decoder buffers
retain their data and local scratch token until the backing is dropped; no
external provider lease, per-header credit or universal exact ledger is involved.
Checked sizes and fallible allocations remain. Typed resource/cancellation errors
must not become no-match, fake EOF or invalid-language results. A larger scratch
limit can retry the same immutable program.

VM instruction fuel and conservative delegate/NFA work are implementation bounds,
not CPU time. Native delegate/compiler limits remain in force; indivisible Pike
searches check cancellation before and after the operation. Variable lookbehind
and Unicode backreferences preserve their original matching semantics. Unicode
KMP work polls the actual control after real comparisons, with no runtime regex
compiler created for case folding.

The independent allocator stress test observes actual requested payload, with a
coarse high-water/retained-cache ceiling. It does not require exact agreement with
capacity counters or zero cached bytes after every operation. Source definitions,
format checks and an actual runtime receipt are distinct evidence.

## Compiler boundary

Compiler size limits bound representations, not all auxiliary compiler heap or
process RSS. Model-load admission should conservatively cover major program and
scratch sizes. No claimed all-input physical-allocation proof follows from a
source multiplier, mutable workspace counter, or one allocator observation.

## Distribution and validation

`UPSTREAM.json` pins the original 0.17.0 archive and original file hashes separately
from maintained source/test hashes. `verify_distribution.py` checks original
archive bytes and maintained sources in crate/sdist/wheel distributions. Build
staging copies source, notices and the original archive into `OUT_DIR` without
external commands or network requests. Simulated distribution checks are distinct
from actual built artifacts; neither proves matcher runtime semantics.
