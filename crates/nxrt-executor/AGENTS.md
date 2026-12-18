# nxrt-executor

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Provider-facing graph preparation shared by selected and mixed native execution: operator coverage facts, bounded ONNX IR function legalization, and restoration of compiled EP contexts for caller-selected providers.
- The selected runtime's immutable graph and initializer backing. Graph-kernel preparation and rebind evidence use that exact source and its graph-owned node.
- Compiled-runtime state ownership and its typed failures: logical node-state inventories, semantic addresses shared by shape plans, and the private provider artifact transaction, readiness, and captured use leases.
- Concrete kernel compilation and exact graph-rebind evidence for the selected artifact owner. Precommit provider calls exclude rollback without transferring a held lock to the caller. Session decides placement, cache eviction, capture retirement, and workspace loans.
- Transactional staging and failure cleanup of provider-owned or read-only Host initializer buffers.
- Synchronous Host graph kernel calls and tensor-backed output ownership, without a second graph interpreter.

## Does not own
- Session construction, provider ordering or fallback policy, mixed execution scheduling, model file parsing, or EP implementations.

## Dependency boundary
- Depends downward on the IR, loader, shape inference, canonical tensor storage, and EP contracts. Never depends on `nxrt-session` or a plugin factory.
