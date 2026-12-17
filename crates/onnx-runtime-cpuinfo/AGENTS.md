# onnx-runtime-cpuinfo

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- CPU ISA and topology hardware detection FFI bindings (`pytorch/cpuinfo`).

## Does not own
- Kernel dispatch policy, thread pools, or runtime execution.

## Dependency boundary
- Leaf hardware-probe foundation; zero workspace dependencies.
