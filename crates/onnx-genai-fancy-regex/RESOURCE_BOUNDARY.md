# Maintained matcher resource boundary

This file separates implemented authority from proof that remains open. Source
and test definitions do not demonstrate that runtime or actual artifacts passed.

## Execution and allocation authority

`ExecutionBudget::owned` requires the actual caller's `AllocationAuthority`.
`ExecutionBudget::accounting*` is explicitly accounting only and supplies no
physical owner. Engine execution uses its caller `ProcessorAllocationScope`.
Outside a bound budget, ordinary upstream API execution remains unbounded.
A thread-affine binding restores the exact predecessor; iterators capture their
construction authority, including explicitly disabled execution, instead of
looking up an unrelated authority when their next item is requested.

The cancellation probe can be the actual `GenerationControl` closure. A new
unrelated false flag does not substitute for that control in Engine integration.
Failures propagate typed causes, including actual Host/process governor refusal;
resource/cancellation errors never become no-match or end-of-matches.

- `vm_steps` counts actual fancy VM instruction dispatches on successful and
  failing paths. Literal comparison, rewinds, scans and restoration loops charge
  additional work before execution. Ordered reverse NFA transitions charge work
  and poll cancellation directly; they are not invented fancy VM dispatches.
- `charged_work` includes admitted conservative compiler/Pike byte-state work.
  Pike searches are indivisible quanta with a before/after cancellation probe.
  Work derives from actual NFA states, epsilon edges, requested capture slots
  and the actual input span. It is not measured CPU instructions or wall time.
- `admitted_allocation_bytes` is cumulative allocation traffic, not live heap or
  a measured peak. Real refusal leaves the refused capacity/traffic unconsumed;
  previously performed work remains charged. A new operation can retry with a
  funded authority and the same immutable program.
- `reserved_live_bytes`, `peak_reserved_live_bytes` and `live_owners` describe
  uniquely held capacity tokens. They are not allocator measurements. Every
  delegated cache, returned capture array, VM save/branch/delta array and reverse
  operation buffer retains its real owner until its backing has been destroyed.
  Reallocation acquires a new owner before allocating/moving, then destroys old
  backing before refunding its token. Public capture arrays expose slices only.
- Enabled regular/forward/capture-extraction/case-insensitive delegates use an
  explicit PikeVM implementation, not a meta strategy or hidden cache pool.
  Cache shape uses pinned concrete SparseSet, SlotTable and epsilon-stack
  representations and actual NFA state/edge/group counts. No immutable-program
  memory-usage multiplier determines mutable capacity. Variable lookbehind uses
  a separate ordered reverse NFA and caller-owned operation buffers; assertions
  observe the original whole string, with reversed Look tags translated back.
- Already compiled unbounded programs are refused under an enabled budget.
  `Regex::new` pre-admits its first source copy; `RegexBuilder::new_bounded`
  does so before the otherwise infallible builder constructor copies a source.
  An ordinary builder cannot retroactively claim source admission. Build admits
  its second options/source copy. Plans share immutable programs via `Arc`.
  Public convenience operations such as deep clone, replacement output and
  capture-name collection still require their own caller output/catalog grant.

The provider versions are pinned exactly to regex-automata0.4.16 and
regex-syntax0.8.11 because the mutable-capacity derivation audits their actual
representations. The tests include an independent GlobalAlloc requested-payload
observer for mutable matcher operations. Its header is measurement overhead;
requested backing, concrete live capacity-owner boxes and refund lifetimes are
checked separately. A freshly created budget snapshot is observed independently
before any matcher executes: on macOS its still-live stdMutex lazily owns a
pthread allocation. Search must leave exactly that control pointer set and zero
data owners; dropping the binding and budget must then leave actual LIVE zero.
This is not search warm-up or a hardcoded byte subtraction. The measured control
baseline is explicit and separate from opaque matcher capacity. This is not an
RSS or allocator-internal metadata estimate.
The observer's execution status must be read from an actual external receipt.

## OPEN: compiler physical peak

The public `nfa_size_limit` bounds an approximate NFA representation. Upstream
explicitly excludes auxiliary compiler heap. Source/AST/HIR translation, Unicode
class/trie processing, immutable program construction and their concurrent
allocation peaks therefore require a separate all-input derivation/instrumented
owner. The current source/descriptor envelope plus24times configured delegate
capacity is an admission policy, **not a proved universal physical bound**.
Neither this multiplier nor a backtrack limit closes that proof. Mutable cache/VM
ownership and instance allocator observations do not silently close it either.

Until that compiler boundary is established, this revision cannot advertise
complete physical-allocation coverage of contextual regex compilation or overall
feature acceptance. Keep that limitation explicit in the integration receipt.

## Distribution and validation

`UPSTREAM.json` pins the original0.17.0 archive and original file hashes separately
from maintained source/test hashes. `verify_distribution.py` checks original
archive bytes, current source and corresponding sources in actual crate, sdist
and wheel archives. Build staging copies the complete maintained source,
licenses/notices and original archive into this crate's own `OUT_DIR`, without
running external commands or network requests. Simulated-distribution Python
checks and source integrity are distinct from inspecting real built artifacts;
neither demonstrates matcher semantics or physical-allocation coverage.


## Unicode case-insensitive backreference runtime boundary

The previous runtime literal AST/HIR/NFA construction is removed. The matcher
retains upstream's fixed-byte-width window, ASCII shortcut and unanchored search
inside nonASCII windows; it is not replaced by lowercase or a character zip.
Unicode simple-fold data is the exact pinned regex-syntax0.8.11 all-pairs table.
Two KMP arrays acquire concrete caller owners before every growth and drop their
backing before refund. Byte comparisons operate in4096-byte control quanta; KMP
records actual scalar comparisons after performing them, independently of the
conservative work counter. Cancellation is tested after real KMP comparisons
with allocated scratch, not inferred from elapsed time or active-request state.
The allocator observer now defines a seventh Unicode-case-i execution scenario;
its actual status must be read from a new receipt, not from the earlier six-case
PASS. Full static compiler/immutable program/overall RSS coverage remains OPEN.
