# nxrt-ir

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Core typed ONNX graph IR (`Graph`, `Node`, `Value`, symbolic shapes, strided layouts, device annotations), invariant-preserving graph mutations, and declarative pattern rewriter.
- Pure shape-only transforms shared by concrete providers and symbolic inference.

## Does not own
- Execution, EP kernels, file/protobuf I/O, or production workspace dependencies.
- Unbounded growth of unrelated operator business logic or source-format specifics (keep op contracts minimal, canonical, and never duplicated in `ep-api`).

## Dependency boundary
- Graph foundation; zero production workspace dependencies (`[dev-dependencies]` may use conformance crates). Must remain pure, fast to compile, and completely free of EP, session, loader, or GenAI concepts.
