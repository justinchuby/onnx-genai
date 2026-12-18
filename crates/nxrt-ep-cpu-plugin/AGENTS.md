# nxrt-ep-cpu-plugin

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Thin cdylib wrapper exporting `nxrt-ep-cpu` via `nxrt-ep-plugin`.

## Does not own
- Kernel implementations or Session construction and placement policy.

## Dependency boundary
- EP plugin cdylib; wraps `nxrt-ep-cpu` via `nxrt-ep-plugin` and `nxrt-ep-api`. Foreign hosts use the native graph compiler from `nxrt-executor`; `nxrt-session` is test-only.
