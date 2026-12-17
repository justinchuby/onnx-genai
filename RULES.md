# Project Rules

These durable rules bind every human contributor and every AI coding agent working on nxrt / onnx-genai.

## 1. Error Messages & Debug Experience

**Every failure must tell humans and AI agents what failed, why, and how to fix it; users should feel warmly cared for—暖暖的被捧在手心—not abandoned in “a stack trace from hell.”**

- User-facing errors name the rejected argument, request field, node/input, shape/dtype, opset, device/EP, path, or configuration value when it helps diagnosis.
- Rust errors display useful context, and boundaries add `anyhow::Context` / `with_context` so the causal chain names the operation and resource.
- C ABI calls return a machine-parseable code plus a retrievable rich message; never discard the Rust cause or unwind across FFI.
- Planned PyO3, CLI, and server surfaces preserve the same actionable context instead of generic `RuntimeError`, “failed,” or “internal error.”
- Prefer descriptive `Result`s over panics on user-facing paths; panic-fence FFI, fail closed on invalid input, and separate user/configuration errors from internal invariant failures.
- Reviewers must report weak, opaque, context-losing, or unactionable errors as real findings.

## 2. Stay model-, vendor-, and EP-agnostic

**Runtime behavior is driven by model metadata, ONNX semantics, registries, capabilities, and explicit configuration—not hardcoded identities or hidden guesses.**

- Kernels are shape-driven, dtype-parameterized, and architecture-gated; model dimensions and attention parameters are runtime data.
- **No hardcoded model architecture, anywhere.** Neither inference metadata nor runtime code may bake in layer counts, hidden/intermediate sizes, head counts, head sizes (head dims), exact tensor shapes, or model-specific dimension constants.
- **Head size is a fully runtime, per-attention-op parameter.** Loader, attention kernel, GEMV, and KV-cache allocation resolve each op's head size from graph/metadata — never from a fixed value (e.g. 128/256), a fixed count of distinct sizes, or a `dual`-specific branch. Support arbitrary and mixed per-layer/per-component head sizes generally, so a model with three or more distinct head sizes requires no new special case.
- Generic loader, IR, session, optimizer, and dispatch code must not special-case model families, op attributes, vendors, or EPs.
- Architectural assumptions such as KV layout, RoPE variant, block-quant size, attention scheme, or sliding window are explicit, inspectable metadata; missing metadata fails clearly.
- EP selection and fusion use declared capabilities and structural op/topology patterns, never model identity; unsupported matches fail rather than guess or silently fall back.
- A fusion must generalize across every model that exhibits the pattern. Optimize per pattern category, not for one model; hardcoded shape constants that only match one model are review-blocking.
- Fusion lives inside the EP claim/compile path. Reusable pattern matching and rewriting belongs in the IR crate, not ad-hoc per-EP string or shape checks.

### `com.microsoft` Domain Contract: Ingress-Only & Pre-EP Lowering

- **No new or extended `com.microsoft` operators.** `com.microsoft` is an ingress-only legacy compatibility domain (with `com.microsoft::EPContext` retained solely as the ONNX Runtime precompiled-context interchange container). Never add new operators to `com.microsoft`, extend `com.microsoft` schemas, or emit `com.microsoft` nodes from importers (`onnx-torch-importer`, `onnx-genai-mobius`) or device-independent optimizers.
- **Pre-EP lowering to standard ONNX.** Before handing a graph to Execution Providers, the device-independent optimization stage lowers eligible `com.microsoft` operators into equivalent standard `ai.onnx` (opset 17–29) operators—or `pkg.torch.aten` with a portable model-local `FunctionProto` fallback when no standard ONNX op exists (for example, linear algebra decompositions).
- **EP-side fusion of standard ONNX for zero performance regressions.** Execution Providers must not depend on `com.microsoft` ops being present in the input graph for performance. Instead, each EP matches and fuses standard ONNX subgraphs inside its own claim/compile passes (using `onnx-runtime-ir::pattern` / `RecognitionRule` into standard fused ops or private `pkg.nxrt._private` kernels) to preserve or exceed prior throughput and latency.
- **Phased retirement of legacy EP kernels.** Existing EP-side `com.microsoft` kernels (`MatMulNBits`, `GroupQueryAttention`, `PagedAttention`, `QMoE`, `SkipLayerNormalization`, etc.) are phased out only once equivalent standard-ONNX lowering plus EP-side fusion achieves verified numerical parity with no performance regression; operators that already have exact standard equivalents are lowered immediately before EP handoff.

See [`docs/architecture/MICROSOFT_DOMAIN_LOWERING.md`](docs/architecture/MICROSOFT_DOMAIN_LOWERING.md).

## 3. Make pre-release changes cleanly

**Do not add backward-compatibility aliases, deprecation layers, or migration shims for our own pre-release APIs.**

- Rename, remove, or reshape an API completely; update all callers, docs, fixtures, and tests in the same change.
- Do not retain duplicate old symbols “just in case.”
- This does not waive product compatibility requirements such as supported ONNX opsets or the documented ORT/plugin ABI surface.

See [`docs/architecture/CRATE_RESERVATION.md`](docs/architecture/CRATE_RESERVATION.md).

## 4. Prefer explicit, inspectable behavior

**Debuggability and predictability beat cleverness, silent convenience, and hidden heuristics.**

- Optimization and placement decisions flow through explicit, inspectable cost models and capability checks.
- Eager execution never performs implicit cross-device transfers; users request `.to(device)` explicitly.
- Unsupported kernels, dtypes, attributes, opsets, or configurations fail clearly rather than silently changing semantics.
- Standalone runtime dtype admission is capability-based, not gated solely by the opset that first added the dtype to an ONNX schema. The runtime may and generally should accept a later-schema dtype when the runtime/EP implements it correctly and the resolved operator revision's semantics are unchanged.
- Still enforce real revision differences in inputs, attributes/defaults, type relationships, and semantics; reject genuinely unsupported dtype combinations and honor explicit conformance or validation contracts. A standalone runtime extension does not alter authoritative ONNX conformance or automatically expand shipped ORT/plugin support.

See [`docs/execution/EAGER.md` §1](docs/execution/EAGER.md#1-design-principles) and §13.

## 5. Use Rust types to enforce invariants

**Make invalid states unrepresentable so the compiler enforces invariants that would otherwise need a test, comment, or runtime check.**

- Use newtypes when primitives can be transposed: session ids, token counts, page indices, offsets, and lengths are not interchangeable `usize`s.
- Encode resolved capability in the value a caller holds; hot paths consume proof instead of rediscovering late failure.
- Let ownership and borrowing rule out aliasing. If two objects can mutate state they must not share, fix the design instead of trusting tests.
- Enforce hot-path buffer lifetimes in types and pools: release all `StepTransient` pooled outputs before the next forward acquires buffers, mutate pooled UMA state in place, preserve fixed-KV `Arc` exclusivity, and declare explicit `StateAliasing` on fixed KV groups (see [`.github/skills/hotpath-buffer-lifecycle`](.github/skills/hotpath-buffer-lifecycle/SKILL.md) and `.github/scripts/verify_hotpath_invariants.py`).

## 6. Use the canonical names

**Public names are consistent across each ecosystem.**

- Product, CLI, and planned Python package: `nxrt`; C ABI symbols: `nxrt_*`.
- Runtime Rust crates: `onnx-runtime-*`; GenAI-stack Rust crates: `onnx-genai-*`.
- Do not reintroduce legacy `ort2_*` public symbols.

See [`docs/architecture/CRATE_RESERVATION.md`](docs/architecture/CRATE_RESERVATION.md).

## 7. Ship stable-ABI Python wheels

**The planned PyO3 bindings support Python 3.10+ while minimizing per-version wheel builds.**

- Standard CPython wheels use `abi3` with a Python 3.10 compatibility floor (`abi3-py310`); the wheel target is py312.
- Free-threaded wheels use `abi3t`; the target is py315.
- Keep standard and free-threaded wheel configurations separate and test both surfaces.

## 8. Tests track behavior and APIs

**Behavioral and public-API changes include their tests in the same commit.**

- Cover changed success and failure paths, including error text when actionability is part of the contract.
- Update fixtures, expected counts, snapshots, conformance checks, and documentation examples with the API or behavior they describe.
- Run the smallest relevant test/lint set before landing; do not leave known CI cleanup to the next contributor.
- Run ordinary engine and server tests with the Native backend by default. Select ORT explicitly only for reference comparisons, ORT-specific contracts, or reference-only builds; never treat an ORT pass as evidence of Native execution. Native acceptance tests must also run with the ORT runtime unavailable.
- Prove a test filter selected something before reading its result: a filter matching nothing runs zero tests and still exits 0, so a renamed test reports as a pass to CI and as *uncovered* to a mutation battery ([`measurement-discipline`](.github/skills/measurement-discipline/SKILL.md) §9).

See [`.github/skills/test-discipline`](.github/skills/test-discipline/SKILL.md) for pre-commit ledgers, multi-path kernel testing, Miri FFI provenance, feature-matrix Clippy, and Windows portability checks.

## 9. Run portably across hardware tiers

**The runtime must run correctly on whatever CPU, GPU, and memory tier it lands on—detecting capabilities at runtime and degrading gracefully, never demanding a specific fast ISA, arch, or footprint.**

- Detect CPU instruction sets at runtime and take the fast path when present (AVX-512/AVX2/NEON/SVE), with a correct portable scalar/generic fallback; a missing fast ISA slows execution, it never fails to run.
- Compile/JIT GPU kernels to the device actually present; do not assume one SM/arch or bake in datacenter constants—tune from queried device properties. Cross-reference the consumer-GPU audit.
- Memory-bandwidth and VRAM tier shape the bottleneck: a feature needing more VRAM/bandwidth than the tier has must degrade or clearly opt out, not crash. A 30B int4 model (~15 GB weights) fits an H200 but not an 8–12 GB consumer GPU—fail clearly per Rule 4 or offer a smaller-footprint path, never silently OOM.
- Perf claims are tier-scoped: state the device/EP/tier a benchmark or "ceiling" was measured on; never generalize one device (e.g. H200) into a universal conclusion. A lever flat on one tier may win on a bandwidth-starved or VRAM-limited tier.
- No hard runtime dependency on a specific vendor toolkit, driver, or arch beyond the declared minimum—keep the graceful-degradation contract consistent with Rule 2 and Rule 4.

## 10. Reduce entropy: derive the rule from first principles

**When a new case does not fit, state the principle that decides it—do not append another special case.**

- Before extending a predicate, dispatch table, or allowlist, write down *what property* makes the accepted cases correct; extend only then.
- Two code paths answering the same question are duplicated state. Collapse them into one classification.
- Gate on the operand, topology, or capability that determines correctness—never on op, model, or vendor names, which encode only what has been seen (Rule 2).
- A rejecting rule returns *why*, not just `false` (Rule 1).
- Simplification never costs a guard or a hot path: keep the tests that pinned the old behavior (Rule 8), and prefer a rule computed once to one re-derived per element.

See [`.github/skills/design-discipline`](.github/skills/design-discipline/SKILL.md) for the worked example.

## 11. Keep resource limits proportional to their purpose

**Resource limits are coarse guardrails against runaway requests, not a requirement to account for every object, byte, or operation. They must not dominate execution APIs or business logic.**

- Limit input size, expansion, item counts and concurrency at admission; check major allocations and bound potentially runaway library operations with their native limits.
- Accept conservative estimates, bounded caches and accounting error. Do not claim a hard process RSS or total CPU ceiling from partial accounting.
- Do not issue credits for ordinary views, small wrappers, individual strings or container headers. Avoid duplicate reservations for memory already governed by its allocator.
- Keep byte, token and library fuel limits separate; do not build a universal work currency or a context carrying every resource proof. Pass only the controls a consumer needs.
- Remove pure accounting wrappers, repeated budget identity checks and redundant charging. Preserve actual backing ownership, exact buffer extents, execution identity, asynchronous completion, cancellation and output commit semantics.
- Validate observable behavior: reject oversized inputs early, stop pathological operations, preserve valid output and permit healthy requests after failure. Do not require exact ledger equality after every error or restore removed accounting just to satisfy such tests.

See [`docs/architecture/RESOURCE_LIMITS.md`](docs/architecture/RESOURCE_LIMITS.md).

## 12. Enforce separation of responsibility

**Every layer and crate owns one clear responsibility; keep formats, surfaces, policies, and backends on their own side of the boundary.**

- **Format-free execution:** Source-container parsing, header inspection, shard validation, and format-specific decoding stop at ingress (loaders, importers, and model-I/O). Once lowered into IR, keyed weights, and metadata, downstream planning, pipelines, engines, sessions, optimizers, and EPs operate only on uniform runtime representations—never branching on source file format.
- **Surfaces stay thin:** HTTP servers, CLIs, C ABIs, and language bindings handle transport, auth, and request/response mapping. Media codecs, model-hub caching, tool/reasoning protocol parsing, and inference policy live in shared core crates so every surface behaves identically.
- **Runtime stays product-agnostic:** General runtime crates express graph semantics, tensor layouts, state aliasing, and hardware capabilities—never GenAI product policies or upward production dependencies on application crates.
- **Move shared logic down, never sideways or up:** Production dependencies flow strictly downward (`surfaces → engine → genai policy → session → ep-* → ep-api → graph/IR → foundations`). Never add sideways dependencies between peer EPs or upward dependencies from EPs or importers back into `session`; extract shared contracts and codecs into a common lower crate instead. (Test harnesses under `[dev-dependencies]` are outside this restriction.)
- **Localize crate boundaries:** Each crate under `crates/<name>/` keeps a local `AGENTS.md` recording its ownership, non-goals, and production dependency boundary so `RULES.md` stays concise and crate changes stay self-contained. Update `crates/<name>/AGENTS.md` whenever a crate's scope changes, and do not expand a crate past its stated scope.
