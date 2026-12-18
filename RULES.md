# Project Rules

These durable rules bind every human contributor and every AI coding agent working on nxrt / onnx-genai.

## 1. Error Messages & Debug Experience

**Every failure must tell humans and AI agents what failed, why, and how to fix it; users should feel warmly cared for—暖暖的被捧在手心—not abandoned in “a stack trace from hell.”**

- Name the rejected argument, field, node/input, shape/dtype, opset, device/EP, path, or config value; add `anyhow::Context` / `with_context` at boundaries so causal chains stay intact.
- Preserve actionable context across CLI, server, Python, and C ABI surfaces (C ABI returns a machine-parseable code plus retrievable rich message; never discard the Rust cause or unwind across FFI).
- Prefer descriptive `Result`s over panics on user-facing paths; panic-fence FFI, fail closed on invalid input, and separate user/config errors from internal invariant failures.
- Reviewers must report weak, opaque, or context-losing errors as real findings.

## 2. Stay model-, vendor-, and EP-agnostic

**Runtime behavior is driven by model metadata, ONNX semantics, registries, capabilities, and explicit configuration—not hardcoded identities or hidden guesses.**

- **No hardcoded model architecture, anywhere.** Kernels, loaders, attention, GEMV, metadata, and KV-cache allocation are shape-driven and dtype-parameterized—never bake in layer counts, hidden/intermediate sizes, head counts, exact tensor shapes, or fixed head sizes (head size is a per-attention-op runtime parameter supporting arbitrary distinct sizes).
- Architectural assumptions (KV layout, RoPE variant, block-quant size, attention scheme, sliding window) live in explicit, inspectable metadata; missing metadata fails clearly.
- Generic loader, IR, session, optimizer, and dispatch code must not special-case model families, vendors, or EPs; EP selection and fusion match declared capabilities and structural op/topology patterns across every model exhibiting the pattern.
- Fusion lives inside each EP's claim/compile pass; reusable pattern matching and rewriting belongs in the IR crate, not ad-hoc per-EP checks.
- **One portable symbolic model across all EPs; static-shape specialization is EP-owned.** Do not enforce static shapes globally across EPs. Dynamic EPs (CPU, CUDA, Metal) execute symbolic graphs directly for continuous batching and paged KV; static-only EPs (NPUs, ANE, DSPs) own compile-time shape bucketing, static dimension specialization, and static-KV lowering inside their own compile path (see [`docs/architecture/EP_PLUGIN_ABI.md`](docs/architecture/EP_PLUGIN_ABI.md#2-shape-specialization--one-model-for-all-eps-rule)).
- **`com.microsoft` is ingress-only:** Never add or extend `com.microsoft` ops or emit them from importers or device-independent optimizers (only `com.microsoft::EPContext` remains as ORT interchange). Lower eligible `com.microsoft` ops to standard ONNX (or `pkg.torch.aten` / `ai.ggml` with a portable model-local `FunctionProto` fallback when no standard op exists) before EP handoff, fuse standard ONNX inside EPs for zero regression, and retire legacy EP kernels once parity is verified (see [`docs/architecture/MICROSOFT_DOMAIN_LOWERING.md`](docs/architecture/MICROSOFT_DOMAIN_LOWERING.md)).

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
- Standalone dtype admission is capability-based when resolved operator semantics are unchanged; still enforce real opset revision differences, reject unsupported dtype combinations, and keep external ONNX/ORT plugin conformance gates authoritative.

See [`docs/execution/EAGER.md` §1](docs/execution/EAGER.md#1-design-principles) and §13.

## 5. Use Rust types to enforce invariants

**Make invalid states unrepresentable so the compiler enforces invariants that would otherwise need a test, comment, or runtime check.**

- Use newtypes when primitives can be transposed: session ids, token counts, page indices, offsets, and lengths are not interchangeable `usize`s.
- Encode resolved capability in the value a caller holds; hot paths consume proof instead of rediscovering late failure.
- Let ownership and borrowing rule out aliasing; if two objects can mutate state they must not share, fix the design instead of trusting tests.
- Enforce hot-path buffer lifetimes and aliasing invariants in types and pools (see [`.github/skills/hotpath-buffer-lifecycle`](.github/skills/hotpath-buffer-lifecycle/SKILL.md) and `.github/scripts/verify_hotpath_invariants.py`).

## 6. Use the canonical names

**Public names are consistent across each ecosystem.**

- Product, CLI, and Python packages: `nxrt` / `nxrt-server`; C ABI symbols: `nxrt_*`.
- Workspace Rust crates: `nxrt` / `nxrt-*` (with standalone ONNX tooling crates under `onnx-*`).
- Do not reintroduce legacy `ort2_*` public symbols.

See [`docs/architecture/CRATE_RESERVATION.md`](docs/architecture/CRATE_RESERVATION.md).

## 7. Enforce separation of responsibility

**Every layer and crate owns one clear responsibility; keep formats, surfaces, policies, and backends on their own side of the boundary.**

- **Format-free execution:** Source-container parsing, header inspection, shard validation, and format-specific decoding stop at ingress (loaders, importers, and model-I/O). Once lowered into IR, keyed weights, and metadata, downstream planning, pipelines, engines, sessions, optimizers, and EPs operate only on uniform runtime representations—never branching on source file format.
- **Surfaces stay thin:** HTTP servers, CLIs, C ABIs, and language bindings handle transport, auth, and request/response mapping. Media codecs, model-hub caching, tool/reasoning protocol parsing, and inference policy live in shared core crates so every surface behaves identically.
- **Runtime stays product-agnostic:** General runtime crates express graph semantics, tensor layouts, state aliasing, and hardware capabilities—never GenAI product policies or upward production dependencies on application crates.
- **Move shared logic down, never sideways or up:** Production dependencies flow strictly downward (`surfaces → engine → genai policy → session → ep-* → ep-api → graph/IR → foundations`). Never add sideways dependencies between peer EPs or upward dependencies from EPs or importers back into `session`; extract shared contracts and codecs into a common lower crate instead. (Test harnesses under `[dev-dependencies]` are outside this restriction.)
- **Localize crate boundaries:** Each non-vendored crate under `crates/<name>/` keeps a local `AGENTS.md` recording its ownership, non-goals, and production dependency boundary so `RULES.md` stays concise and crate changes stay self-contained. Update `crates/<name>/AGENTS.md` whenever a crate's scope changes, and do not expand a crate past its stated scope.

## 8. Tests track behavior and APIs

**Behavioral and public-API changes include their tests in the same commit.**

- Cover changed success and failure paths, including error text when actionability is part of the contract.
- Update fixtures, expected counts, snapshots, conformance checks, and documentation examples with the API or behavior they describe.
- Run the smallest relevant test/lint set before landing; do not leave known CI cleanup to the next contributor.
- Run ordinary engine and server tests with the Native backend by default; select ORT explicitly only for reference comparisons, ORT-specific contracts, or reference-only builds, never treat an ORT pass as evidence of Native execution, and ensure Native acceptance tests run with ORT unavailable.
- Prove a test filter selected something before reading its result: `cargo test <filter>` exits 0 when zero tests match ([`measurement-discipline`](.github/skills/measurement-discipline/SKILL.md) §9).

See [`.github/skills/test-discipline`](.github/skills/test-discipline/SKILL.md) for pre-commit ledgers, multi-path kernel testing, Miri FFI provenance, feature-matrix Clippy, and Windows portability checks.

## 9. Run portably across hardware tiers

**The runtime must run correctly on whatever CPU, GPU, and memory tier it lands on—detecting capabilities at runtime and degrading gracefully, never demanding a specific fast ISA, arch, or footprint.**

- Detect CPU ISAs at runtime (AVX-512/AVX2/NEON/SVE) with a correct portable fallback; a missing fast ISA slows execution, never fails to run.
- Compile/JIT GPU kernels for the device actually present and tune from queried device properties—no hard runtime dependency on a specific vendor toolkit, driver, or datacenter arch beyond the declared minimum.
- Degrade gracefully or fail clearly (per Rule 4) when VRAM or memory bandwidth cannot satisfy a feature—never silently OOM.
- Scope every performance claim to the exact device, EP, and tier measured.

## 10. Reduce entropy: derive the rule from first principles

**When a new case does not fit, state the principle that decides it—do not append another special case.**

- Before extending a predicate, dispatch table, or allowlist, write down *what property* makes the accepted cases correct; extend only then.
- Collapse duplicated state: two code paths answering the same question belong in one classification.
- Simplification never costs a guard or a hot path: preserve tests pinning existing behavior (Rule 8), and prefer a rule computed once over one re-derived per element.

See [`.github/skills/design-discipline`](.github/skills/design-discipline/SKILL.md) for the worked example.

## 11. Keep resource limits proportional to their purpose

**Resource limits are coarse guardrails against runaway requests, not a requirement to account for every object, byte, or operation. They must not dominate execution APIs or business logic.**

- Bound input size, expansion, item counts, concurrency, and major allocations at admission; use native library fuel limits where available.
- Accept conservative estimates and bounded caches without claiming a hard process RSS ceiling; never add micro-accounting wrappers or duplicate reservations for memory already governed by its allocator.
- Keep byte, token, and library fuel limits separate—do not build a universal work currency or pass unused resource proofs through execution APIs.
- Validate observable behavior (early rejection, bounded work, healthy recovery after error) rather than exact post-error accounting ledgers.

See [`docs/architecture/RESOURCE_LIMITS.md`](docs/architecture/RESOURCE_LIMITS.md).
