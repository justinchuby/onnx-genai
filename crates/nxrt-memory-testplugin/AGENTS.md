# nxrt-memory-testplugin

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Out-of-tree-style test plugin cdylib exercising the `nxmem` C ABI (`nxrt-memory-abi`).

## Does not own
- Shipped production allocator implementations.

## Dependency boundary
- Test-only plugin cdylib; depends only on `nxrt-memory-abi`.
