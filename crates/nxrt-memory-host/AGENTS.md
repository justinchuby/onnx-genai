# nxrt-memory-host

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Dynamic loader and safe Rust adapter for out-of-tree `nxmem` memory plugins.

## Does not own
- Memory policy decisions, governors, or EP kernels.

## Dependency boundary
- Memory mechanism adapter; depends only on `nxrt-memory-abi` and `nxrt-memory-api`.
