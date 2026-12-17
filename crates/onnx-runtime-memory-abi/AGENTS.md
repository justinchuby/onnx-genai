# onnx-runtime-memory-abi

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Stable, versioned C ABI structs and vtables for dynamic `nxmem` memory plugins (allocator, virtual backing, shared mapping).

## Does not own
- Rust runtime policies, governors, CUDA/OS implementations, or IR dependencies.

## Dependency boundary
- Leaf ABI foundation; zero workspace dependencies.
