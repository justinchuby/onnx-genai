# nxrt-tensor

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Canonical owned tensors, device I/O bindings, and their allocation, alias, and completion lifetimes.
- ONNX sequence storage and borrowed-run input adapters over those tensors.

## Does not own
- Session construction, graph placement, scheduling, or plugin ABI projection.

## Dependency boundary
- Uses EP and memory contracts for allocation ownership. The standalone Host constructors use the default CPU allocator; configured execution passes its actual provider explicitly. Must never depend on `nxrt-session`.
