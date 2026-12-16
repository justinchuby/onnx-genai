# `onnx-torch-importer` Architecture

**Authoritative for:** Pure-Rust ingestion of PyTorch 2.15 PT2 archives (`.pt2`) into `onnx-runtime-ir`, `onnx-runtime-session`, and `onnx-genai-metadata`.

## 1. Goals and Boundaries

`crates/onnx-torch-importer` imports [PyTorch 2.15 PT2 Archive](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export/pt2_archive.html#export-pt2-archive) packages directly into native ONNX IR without Python or `libtorch` at runtime (`#![forbid(unsafe_code)]`).

- **Library + CLI surface:**
  - Pure-IR library consumers can disable default features (`default-features = false`) to depend only on `onnx-runtime-ir`, `onnx-runtime-loader`, `onnx-runtime-shape-inference`, `onnx-runtime-optimizer`, and `onnx-genai-metadata`.
  - The default `session` feature adds `onnx-runtime-session` (`ImportedProgram::into_session_builder()`) and builds the standalone `onnx-torch-importer` CLI binary (`inspect`, `convert`, `run`).
- **Single-target ONNX IR 14 / Opset 29 policy:**
  - Every imported graph stamps **`graph.ir_version = Some(14)`** (`DEFAULT_IMPORT_IR_VERSION`) and **`ai.onnx` opset 29** (`DEFAULT_IMPORT_OPSET_VERSION`), matching `onnx-genai-mobius`.
  - Lowering targets opset 29 directly with no multi-opset or legacy-opset branches. Any future down-versioning for older execution providers is outside the importer's scope (handled by a separate version converter / `onnx-std::version`).

## 2. Six-Stage Import Pipeline

```text
.pt2 ZIP archive
  │
  ├─ Stage 1: PT2 Archive Reader (src/archive.rs)
  │    • Pure-Rust ZIP32/ZIP64 reader (STORED + DEFLATE via flate2)
  │    • Checked byte-range arithmetic, bounded deflate decompression, and CRC32 verification
  │    • Detects root prefix (`package/`, `archive/`, or bare root)
  │    • Validates `archive_format == "pt2"`, `archive_version == "0"`, `byteorder`
  │    • Decodes strided, non-zero `storage_offset`, and big-endian payloads with pre-allocation bounds checks
  │    • Refuses pickled (`use_pickle: true`), `custom_obj_*`, and `opaque_obj_*` payloads
  │
  ├─ Stage 2: ExportedProgram Schema (src/schema.rs)
  │    • Typed serde mirror of `torch/_export/serde/schema.py` (schema v8.x)
  │    • Handles PyTorch `"Infinity"` / `"-Infinity"` / `"NaN"` float encodings
  │
  ├─ Stage 3: Signature & Stateful I/O Analysis (src/signature.rs)
  │    • Rejects non-functionalized in-place mutating ATen ops (`aten.*_`) with actionable guidance (`ep.run_decompositions({})`)
  │    • Unmutated params / buffers / tensor constants -> constant initializers
  │    • User inputs -> graph inputs (using root `forward_arg_names` when present)
  │    • Non-tensor user outputs -> materialized scalar outputs or explicit `UserOutputSlot::None` positions
  │    • Mutated buffers & parameters -> IR >= 4 overridable initializer input + state output
  │    • Mutated user inputs -> paired `(user_input, state_out_*)` ports
  │    • Interns `SymInt` symbols & applies `range_constraints` to `SymbolConstraints`
  │    • Unpacks complex tensors to `[..., 2]` real representation; inlines `ConstantInput`
  │
  ├─ Stage 4: ATen / Prims / SymOps Lowering (src/builder.rs, src/promotion.rs, src/ops/)
  │    • Direct ONNX opset 29 lowering (`Log1p`, `Expm1`, `Swish`, `CumProd`, `ScatterElements(mean)`,
  │      4-D MHA/GQA `Attention`, `Celu`, `Mish`, `Range`, `Mod`, `BitShift`, `Bitwise*`, `Einsum`)
  │    • Exact PyTorch dtype promotion (dimensioned > 0-D scalar > Python scalar, fp16+bf16->f32)
  │    • Exact `int64` scalar encoding and signed/unsigned floor division without float round-trips
  │    • Strips runtime assertion nodes (`aten._assert_*`, `aten.sym_constrain_range*`)
  │    • Collects ALL unsupported ops across the graph in one actionable error
  │
  ├─ Stage 5: Shape Inference & Optimization (src/lib.rs)
  │    • `InferenceRegistry::native_runtime_registry()` with `MergePolicy::Permissive`
  │    • Optional `ConstantFolding` + `DeadNodeElimination` via `onnx-runtime-optimizer`
  │    • Final `Graph::validate()` check
  │
  └─ Stage 6: Stateful I/O -> InferenceMetadata (src/metadata.rs)
       • Preserves nonzero state initializer defaults losslessly (`Scalar` for uniform, `Elements` for nonuniform)
       • Emits canonical `InferenceMetadata` validated via `parse_metadata_json`
```

### PyTorch ZIP Compatibility Note

PyTorch's `PyTorchFileWriter` (miniz) writes ZIP entries with `version_needed = 0`, data-descriptor flags (`0x0808`) on `STORED` entries, and `'FB'` 64-byte alignment padding extra fields in Local File Headers. Standard Rust ZIP crates reject `version_needed == 0` in the Central Directory. `src/archive.rs` implements a direct, pure-Rust ZIP32/ZIP64 Central Directory and Local File Header reader supporting both `STORED` (0) and `DEFLATE` (8) records, so archives produced by `torch.export.save()`, `package_pt2()`, and standard `zip` tools all open cleanly (including >4 GB ZIP64 archives).

## 3. Stateful I/O via ONNX IR >= 4 Overridable Initializers

In PyTorch `ExportedProgram`, stateful modules expose buffer and parameter mutations through `OutputSpec::BufferMutation` and `OutputSpec::ParameterMutation` paired with `InputSpec::Buffer` / `InputSpec::Parameter`.

For each mutated buffer or mutated parameter `fqn`:

1. The importer creates a graph input value `state_in_<fqn>` and calls **both** `graph.add_input(val)` **and** `graph.set_initializer(val, WeightRef::Inline(Arc::new(initial_tensor)))`.
2. Because `graph.ir_version = Some(14)` (`>= 4`):
   - `graph.overridable_initializer_inputs()` includes `state_in_<fqn>`.
   - `graph.is_constant_initializer(val)` returns `false`, so `ConstantFolding` never inlines or erases the state input.
   - `onnx_runtime_session` (`executor/initializer_defaults.rs`) automatically restores the immutable initial tensor when a caller omits `state_in_<fqn>` on **step 0**, and uses the caller's override (step `t`'s `state_out_<fqn>`) on **steps 1..N**.
3. Callers can also read initial state tensors programmatically via `ImportedProgram::initial_state_tensors()`.

## 4. Stateful I/O to `InferenceMetadata` Synthesis

When `stateful_io` is non-empty (or `ImportOptions::metadata_policy == MetadataPolicy::Always`), `src/metadata.rs` synthesizes a canonical `onnx_genai_metadata::InferenceMetadata` document and validates it through `onnx_genai_metadata::parse_metadata_json`:

- **Single component:** `pipeline.workflow.components.<model_name>` with `ComponentImplementation::Onnx { artifact }` and exact `ComponentPorts` (`TensorContract` dtype, fixed/symbolic dimensions, and `BatchLayout`).
- **State cells (`workflow.state`):** Each `StatePortPair` becomes a `WorkflowStateCell` with:
  - `class: Semantic`, `scope: Session`, `management: Runtime`, `release_boundary: Some(Session)`
  - `session: Some(SessionLeaseContract { policy: Exclusive, .. })`
  - `recurrence`: `ShapeRecurrence::Invariant` by default (or `Bounded`/`Growing` via `ImportOptions::state_hints`; bounded whole-replacement state automatically stamps schema `v1.26` with authored `publication_mode` and `family` fields).
- **Serving state service (`workflow.serving.state_service.groups`):** Rank `>= 1` state cells bind a `StateGroupContract` (default group `"model_state"`, `StateKind::Recurrent`, `StateAliasing::Forbidden`, `StateUpdate::Replace`) with `StatePortAlias { input: state_in_*, output: Some(state_out_*), access: ReadWrite }`. Callers can override group, kind, aliasing, layout, sequence axis, recurrence, role, and layer index via `ImportOptions::state_hints`.

## 5. ATen Lowering Coverage & Phased Roadmap

Phase 1 ports the core lowering rules from `torch-onnx` (`_ir_builder.py`, `_promotion.py`, and `_torchlib/ops/`) directly into safe Rust:

- **Phase 1 (implemented):**
  - `symops` (`torch.sym_*`, `aten.sym_size`, Python `operator.*`, `math.*`)
  - `prims` (`prims.*` elementwise, reductions, casts, `broadcast_in_dim`, `reshape`, `transpose`, `var`, `iota`)
  - `factories` (`arange`, `linspace`, `zeros`/`ones`/`empty`/`full` + `*_like` + `new_*`, `eye`, `scalar_tensor`)
  - `embedding` (`embedding`, `embedding_renorm`)
  - `normalization` (`conv1d/2d/3d`, `conv_transpose1d/2d/3d`, `convolution`, `layer_norm`, `native_layer_norm`, `rms_norm`, `group_norm`, `native_group_norm`, `instance_norm`, `batch_norm`, `native_batch_norm`, `_native_batch_norm_legit*`)
  - `nn` / `neural` (`linear`, `relu`/`relu6`/`gelu`/`silu`/`sigmoid`/`elu`/`celu`/`selu`/`leaky_relu`/`hardtanh`/`hardsigmoid`/`hardswish`/`mish`/`softplus`/`log_sigmoid`/`glu`/`prelu`, `softmax`/`log_softmax`, `dropout`, `avg_pool*`/`max_pool*`/`adaptive_avg_pool*`, `pad`/`constant_pad_nd`/`reflection_pad*`/`replication_pad*`, `upsample_*`, `scaled_dot_product_attention` -> opset 23+ `Attention` for 4D non-dropout and math fallback for GQA/non-4D/dropout, `pixel_shuffle`/`pixel_unshuffle`, common losses)
  - `core` (arithmetic, math, comparisons, logical/bitwise, casting, views/reshapes/slices/indexing/scatter/copy including `slice_scatter`/`select_scatter`/`index_put`/`scatter*`, matmul/mm/bmm/addmm/baddbmm/einsum, reductions/topk/sort/cumsum/var/std, plus pre-decomposition ATen ops like `aten.t`, `aten.mv`, `aten.addmm`, `aten.rsub`, `aten.contiguous`, `aten.alias`, `aten.detach`, `aten.clone`, `aten.to.dtype`, and common `*_` in-place variants)
- **Deferred (Phases 2–3):** higher-order control flow (`hop` / `cond` / `scan` / `map`), `linalg`, `fft`, `special`, `torchao`, `quantized_decomposed`, `vision`, and `recurrent` cells. Any unimplemented op encountered in a graph is aggregated into a single `ImportError::UnsupportedOps` diagnostic listing every unique `(target, input dtypes/ranks)`.

## 6. Usage

### Rust Library

```rust,ignore
use onnx_runtime_session::{DevicePreference, Tensor};
use onnx_torch_importer::{ImportOptions, import_pt2};

let imported = import_pt2("model.pt2", &ImportOptions::default())?;
if let Some(meta_json) = &imported.metadata_json {
    println!("Synthesized stateful InferenceMetadata:\n{meta_json}");
}
let mut session = imported
    .into_session_builder()
    .device(DevicePreference::Cpu)
    .build()?;

// Step 0: omit state_in_* inputs to automatically use ONNX IR >= 4 initializer defaults.
let step0 = session.run(&[("x", &input_tensor)])?;
// Step 1: pass step 0's mutated state output back into state_in_*.
let step1 = session.run(&[("x", &input_tensor), ("state_in_acc", &step0[1])])?;
```

### Standalone CLI

```bash
# Inspect archive models, user I/O, stateful I/O, and synthesized metadata
onnx-torch-importer inspect model.pt2 --metadata

# Convert to ONNX (IR 14, opset 29) and write inference_metadata.json
onnx-torch-importer convert model.pt2 -o model.onnx --metadata-out inference_metadata.json

# Execute directly on the native CPU InferenceSession across multiple steps
onnx-torch-importer run model.pt2 --steps 3 --fill 1.0
```
