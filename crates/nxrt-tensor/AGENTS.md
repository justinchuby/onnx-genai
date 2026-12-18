# nxrt-tensor

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Canonical owned tensors, device I/O bindings, and their allocation, alias, and completion lifetimes. Checked Host byte access cannot extend past the constructor-certified initialized prefix, regardless of allocation capacity or later shape changes.
- ONNX sequence storage and borrowed-run input adapters over those tensors.

## Does not own
- Session construction, graph placement, scheduling, or plugin ABI projection.

## Dependency boundary
- Uses EP and memory contracts for allocation ownership. Standalone Host constructors use allocation-only backing, without the concrete CPU EP. Configured execution passes its actual provider explicitly. Must never depend on `nxrt-session`.
