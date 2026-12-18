# Changes from fancy-regex0.17.0

- Rename the private maintained package to nxrt-fancy-regex while retaining
  the Rust library name fancy_regex. Keep original MIT copyright/permission.
- Add request-owned shared work/allocation budget and actual-control cancellation
  probe; nested thread-affine scopes restore their predecessor.
- Instrument parser/analyzer/compiler visits, fallible VM program/stack/capture
  growth and each actual VM dispatch, including successful no-backtrack paths.
- Give external regular/forward/reverse/case-insensitive searches explicit bounded
  delegation admission and before/after cancellation checks; disclose the
  indivisible quantum and remaining compiler/allocator proof in RESOURCE_BOUNDARY.
- Refuse unbounded-program reuse under a budget, expose typed errors without
  swallowing them as no-match/end-of-matches, and add real matcher test definitions.
- Require the host std runtime for scoped authority (minimum Rust1.85); this private
  fork does not expose upstream no_std targets. Drop the unused Criterion bench
  dependency because benchmarks are not bundled as a release/runtime dependency.
- Stage the complete maintained source/notices/original archive for Python wheel
  distribution and provide archive/source integrity verification.
- Make the Cargo package verification fixture mutate the current matcher
  dependency pin rather than requiring a specific workspace release version.
- Upstream private VM mutation helpers now return Result; original unit tests
  unwrap their unbudgeted operations. No original successful-match expectation is
  weakened. New tests and copied upstream tests remain unexecuted until the parent
  runs serialized Cargo acceptance.

- Format all copied Rust sources/tests with the declared Rust2018 edition before
  freezing the source ledger; formatting does not weaken assertions.

- Separate explicit accounting-only budgets from enabled real caller allocation
  authorities. Keep each mutable backing/capture result with its original owner;
  capture iterators retain their construction authority across nested contexts.
- Replace budgeted meta/cache-pool execution with typed PikeVM operation caches
  derived from concrete NFA state/edge/capture counts. Replace reverse hybrid DFA
  pools with ordered reverse Thompson execution over the original assertion
  context. Preserve upstream unbounded meta execution outside enabled scopes.
- Own VM save/branch/delta growth and capture-extraction buffers before allocation;
  preserve old backing/owner on refusal. Bound atomic-cut dedup by actual save
  slots rather than allocating an uninstrumented BTreeSet.
- Pin regex-automata0.4.16/regex-syntax0.8.11 for source-based representation
  derivation; define real owner-lifetime/parallel/iterator/refusal tests and an
  independent GlobalAlloc requested-payload peak test. Those new runtime tests
  are not yet executed; compiler physical peak remains explicitly open.


- Replace Unicode case-i backreference runtime AST/HIR/NFA compilation with
  caller-owned KMP scalar/prefix arrays and the exact pinned simple-fold table.
  Preserve the original fixed-byte-width, unanchored nonASCII-window search and
  ASCII shortcut, including differing-width fold quirks. Actual KMP comparisons
  and byte chunks poll/charge the owning operation; failures refund then retry.
  Static generic compilation remains an independent OPEN physical-peak boundary.

- Prepare and cache an immutable allocation profile on the actual model-loaded
  Regex Arc, including its own descriptor backing and shared program identities.
  Preserve original flags, reverse programs and capture names; a deep Regex clone
  must prepare a new root profile rather than reuse another Arc identity.
- Add prepared-only execution authority: request matching may reuse the exact
  loaded program, but cannot initiate a parser/compiler as an incidental fallback.
  Compiler admission and static model-load transient peaks remain separate limits.
- Expose typed RuntimeError causes through boxed tokenizer errors so real stack
  or backtrack exhaustion remains a retryable implementation-resource refusal,
  never a successful no-match language decision.
- Ship the original Unicode data license as an explicit corresponding-source
  file, in addition to its unchanged copy in the pinned source archive.

The cached-profile and production-adoption changes above are work in progress;
standalone prototype receipts do not constitute whole Engine/HTTP acceptance.

- A VM implementation is not classified as nonregular. During model loading,
  cache an ordered Thompson projection of the same accepted AST for structurally
  regular assertions/groups. No raw-pattern reparse occurs in request execution.
  Exclude capture-dependent, atomic, possessive and contextual VM constructs from
  capture erasure. Count the additional NFA's exact shared backing in the retained
  profile. The independent original matcher remains the differential authority.

- Cache a conservative first-consumption UTF8-byte superset from the actual
  accepted AST at model load. Only nonnullable, origin-independent trees may
  publish proved unmatched prefixes; retain original source for lookbehind and
  true-EOF matching. Caller work/cancellation remain explicit. This does not
  implement the general pending-VM frontier or close compiler/RSS proof.
