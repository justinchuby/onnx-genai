# nxrt-ep-cpu-plugin

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Thin cdylib wrapper exporting `nxrt-ep-cpu` via `nxrt-ep-plugin`.

## Does not own
- Kernel implementations or new direct dependencies on `nxrt-session` (avoid expanding session coupling).

## Dependency boundary
- EP plugin cdylib; wraps `nxrt-ep-cpu` via `nxrt-ep-plugin` and `nxrt-ep-api`. Existing production `nxrt-session` edge (`NativeGraphCompiler`) is legacy coupling to retire rather than expand.
