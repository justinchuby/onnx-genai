# `onnx-torch-importer` Architecture

**Authoritative for:** Pure-Rust ingestion of PyTorch 2.15 PT2 archives (`.pt2`) into ONNX IR, weights, and `InferenceMetadata`.

## 1. Goals and Boundaries

`crates/onnx-torch-importer` imports [PyTorch 2.15 PT2 Archive](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export/pt2_archive.html#export-pt2-archive) packages directly into native ONNX IR without Python or `libtorch` at runtime (`#![forbid(unsafe_code)]`).

- **Library and CLI boundary:**
  - The importer returns a `Graph`, its `WeightStore`, and optional `InferenceMetadata`. Its production dependencies include neither `nxrt-session` nor `clap`.
  - The standalone `onnx-torch-importer` CLI (`inspect`, `convert`, `run`) is built from `nxrt-cli` with the `pt2` feature. Callers that execute an imported graph build their own session.
- **Single-target ONNX IR 14 / Opset 29 policy:**
  - Every imported graph stamps **`graph.ir_version = Some(14)`** (`DEFAULT_IMPORT_IR_VERSION`) and **`ai.onnx` opset 29** (`DEFAULT_IMPORT_OPSET_VERSION`), matching `nxrt-mobius`.
  - Lowering targets opset 29 directly with no multi-opset or legacy-opset branches. Any future down-versioning for older execution providers is outside the importer's scope (handled by a separate version converter / `onnx-std::version`).

## 2. Six-Stage Import Pipeline

```text
.pt2 ZIP archive
  │
  ├─ Stage 1: PT2 Archive Reader (src/archive.rs)
  │    • Pure-Rust ZIP32/ZIP64 reader (STORED + DEFLATE via flate2)
  │    • Opt-in zero-copy memory-mapped weight loading (`ImportOptions::zero_copy_mmap = true`,
  │      default `false` for safe owned `WeightRef::Inline` decoding): maps the `.pt2` file once into
  │      `WeightStore`, parses the ZIP container directly from that immutable mapping, verifies CRC32
  │      (including `0`) in place, and binds `STORED` little-endian contiguous zero-offset weights as
  │      `WeightRef::External` with clean inline fallback for compressed/big-endian/strided/in-memory
  │    • Checked byte-range arithmetic, bounded deflate decompression, and full CRC32 verification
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
  ├─ Stage 4: ATen / Prims / SymOps / HOP / Sequence / Quantized / Vision / Recurrent / Residual /
  │    Complex / FFT / Special / Symbolic / Linalg Lowering
  │    (src/builder.rs, src/promotion.rs, src/ops/)
  │    • Direct ONNX opset 29 lowering (`Log1p`, `Expm1`, `Swish`, `CumProd`, `LogCumSumExp`,
  │      `BitCast`, `SpaceToDepth(CRD)`, `DepthToSpace(CRD)`, `ScatterElements(mean)`,
  │      blockwise `QuantizeLinear`/`DequantizeLinear` (`axis` + `block_size` + `output_dtype`),
  │      `GridSample`, `AffineGrid`, `Col2Im`, `Resize` (`axes`, `antialias`, `exclude_outside`,
  │      `cubic_coeff_a`), `DeformConv`, `RoiAlign`, `NonMaxSuppression`, `LSTM`/`GRU`/`RNN`,
  │      `If`/`Loop`/`Scan`, `DFT`, `STFT`, `HannWindow`/`HammingWindow`/`BlackmanWindow`, `Erf`,
  │      `Det`, `Sequence*`, `Unique`, `CenterCropPad`, exact integer `TopK`, 4-D MHA/GQA
  │      `Attention`, `Celu`, `Mish`, `Range`, `Mod`, `BitShift`, `Bitwise*`, `Einsum`)
  │    • Zero `com.microsoft` emissions; matrix decompositions use `pkg.torch.aten` opset 1 with
  │      portable standard-ONNX opset-29 model-local `FunctionProto` fallbacks
  │    • Exact PyTorch dtype promotion (dimensioned > 0-D scalar > Python scalar, fp16+bf16->f32)
  │    • Exact `int64` scalar encoding and signed/unsigned floor division without float round-trips
  │    • Strips runtime assertion nodes (`aten._assert_*`, `aten.sym_constrain_range*`)
  │    • Collects ALL unsupported ops across the graph in one actionable error
  │
  ├─ Stage 5: Shape Inference, Optimization & Standard Operator Fusion (src/lib.rs)
  │    • `InferenceRegistry::native_runtime_registry()` with `MergePolicy::Permissive`
  │    • Default optimization pipeline (`ImportOptions::optimize = true`, `fuse_standard_ops = true`):
  │      `GroupedMatMulTransposeFusion -> ConstantFolding -> DeadNodeElimination -> StandardOpFusion -> ConstantFolding -> DeadNodeElimination`
  │      fusing decomposed RoPE (`RotaryEmbedding`), `LinearAttention`, `RMSNormalization`,
  │      `LayerNormalization`, `Attention`, `Gelu`, and `Swish` into standard `ai.onnx` opset 17–29 ops
  │    • Post-fusion shape inference & final `Graph::validate()` check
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
   - `nxrt_session` (`executor/initializer_defaults.rs`) automatically restores the immutable initial tensor when a caller omits `state_in_<fqn>` on **step 0**, and uses the caller's override (step `t`'s `state_out_<fqn>`) on **steps 1..N**.
3. Callers can also read initial state tensors programmatically via `ImportedProgram::initial_state_tensors()`.

## 4. Stateful I/O to `InferenceMetadata` Synthesis

When `stateful_io` is non-empty (or `ImportOptions::metadata_policy == MetadataPolicy::Always`), `src/metadata.rs` synthesizes a canonical `nxrt_metadata::InferenceMetadata` document and validates it through `nxrt_metadata::parse_metadata_json`:

- **Single component:** `pipeline.workflow.components.<model_name>` with `ComponentImplementation::Onnx { artifact }` and exact `ComponentPorts` (`TensorContract` dtype, fixed/symbolic dimensions, and `BatchLayout`).
- **State cells (`workflow.state`):** Each `StatePortPair` becomes a `WorkflowStateCell` with:
  - `class: Semantic`, `scope: Session`, `management: Runtime`, `release_boundary: Some(Session)`
  - `session: Some(SessionLeaseContract { policy: Exclusive, .. })`
  - `recurrence`: `ShapeRecurrence::Invariant` by default (or `Bounded`/`Growing` via `ImportOptions::state_hints`; all synthesized documents stamp unified schema `"v1"` via `nxrt_metadata::SCHEMA_VERSION`, normalized by readers to `v1.0`).
- **Serving state service (`workflow.serving.state_service.groups`):** Rank `>= 1` state cells bind a `StateGroupContract` (default group `"model_state"`, `StateKind::Recurrent`, `StateAliasing::Forbidden`, `StateUpdate::Replace`) with `StatePortAlias { input: state_in_*, output: Some(state_out_*), access: ReadWrite }`. Callers can override group, kind, aliasing, layout, sequence axis, recurrence, role, and layer index via `ImportOptions::state_hints`.

## 5. ATen Lowering Coverage

Lowering rules are ported directly from `torch-onnx` (`_ir_builder.py`, `_promotion.py`, and `_torchlib/ops/`) into safe Rust targeting ONNX IR 14 / opset 29 native operators, with zero `com.microsoft` emissions:

- **Core, Prims, SymOps, Factories, Embedding, Normalization, and Neural Network Ops:**
  - `symops` (`src/ops/symops.rs`): `torch.sym_*`, `aten.sym_size`, Python `operator.*`, `math.*`.
  - `prims` (`src/ops/prims.rs`): `prims.*` elementwise, reductions, casts, `broadcast_in_dim`, `reshape`, `transpose`, `var`, `iota`.
  - `factories` (`src/ops/factories.rs`): `arange`, `linspace`, `zeros`/`ones`/`empty`/`full` + `*_like` + `new_*`, `eye`, `scalar_tensor`.
  - `embedding` (`src/ops/embedding.rs`): `embedding`, `embedding_renorm`.
  - `normalization` (`src/ops/normalization.rs`): `conv1d/2d/3d`, `conv_transpose1d/2d/3d`, `convolution`, `layer_norm`, `native_layer_norm`, `rms_norm`, `group_norm`, `native_group_norm`, `instance_norm`, `batch_norm`, `native_batch_norm`, `_native_batch_norm_legit*`.
  - `nn` (`src/ops/nn.rs`): `linear`, `relu`/`relu6`/`gelu`/`silu`/`sigmoid`/`elu`/`celu`/`selu`/`leaky_relu`/`hardtanh`/`hardsigmoid`/`hardswish`/`mish`/`softplus`/`log_sigmoid`/`glu`/`prelu`, `softmax`/`log_softmax`, `dropout`, `avg_pool*`/`max_pool*`/`adaptive_avg_pool*`, `pad`/`constant_pad_nd`/`reflection_pad*`/`replication_pad*`, `scaled_dot_product_attention` -> opset 23+ `Attention` for 4-D non-dropout and math fallback for GQA/non-4-D/dropout, common losses.
  - `core` (`src/ops/core.rs`): arithmetic, math, comparisons, logical/bitwise, casting, views/reshapes/slices/indexing/scatter/copy (`slice_scatter`, `select_scatter`, `index_put`, `scatter*`), `matmul`/`mm`/`bmm`/`addmm`/`baddbmm`/`einsum`, reductions/`topk`/`sort`/`cumsum`/`cumprod`/`var`/`std`, `tril`/`triu` -> `Trilu`, and pre-decomposition ATen ops (`t`, `mv`, `addmm`, `rsub`, `contiguous`, `alias`, `detach`, `clone`, `to.dtype`).
- **Control Flow, Sequences, Quantization, Vision, Recurrent, and Residual Ops:**
  - `hop` (`src/ops/hop.rs`): `higher_order.cond` -> ONNX `If` (with `Graph::set_subgraph`, lexical outer captures, and hoisted `model_functions`), `higher_order.while_loop` -> ONNX `Loop`, `higher_order.scan` (forward + reverse) -> native ONNX `Scan`, `higher_order.invoke_subgraph` (inlined), `higher_order.auto_functionalized` & `higher_order.auto_functionalized_v2` (explicit mutation registry + strict slice-view reconstruction).
  - `sequences` (`src/ops/sequences.rs`): first-class `SequenceType` `TypeProto` tracking in `IrBuilder` with ONNX `SequenceConstruct`, `SequenceEmpty`, `SequenceAt`, `SequenceInsert`, `SequenceErase`, `SequenceLength`, `SplitToSequence`, `ConcatFromSequence`; lowers `split`/`split_with_sizes`/`chunk`/`unbind`/`tensor_split`/`hsplit`/`vsplit`/`dsplit`/`cat`/`stack`/`hstack`/`vstack`/`dstack`/`atleast_*d.Sequence`/`repeat_interleave.Tensor`, preserving the variadic `Split` fast path when FX output tuple arity is statically known (and falling back to `Slice` for decreasing `tensor_split` indices).
  - `quantized` (`src/ops/quantized.rs`): `quantized_decomposed.{quantize,dequantize}_per_{tensor,channel}*`, `choose_qparams*`, `aten.fake_quantize_*`, `torchao.{quantize,dequantize,choose_qparams}_affine`, `torchao.*_float8_non_decomposed`, `aten._weight_int8pack_mm`, and `torchao.int4_weight_only` -> portable standard opset-29 `QuantizeLinear`/`DequantizeLinear` (with `axis`, `block_size`, and `output_dtype`) + `MatMul` (hardware-tiled `aten._weight_int4pack_mm*` is explicitly rejected with actionable guidance).
  - `vision` (`src/ops/vision.rs`): `aten.grid_sampler*` -> `GridSample`, `aten.affine_grid_generator` -> `AffineGrid`, `aten.col2im` -> `Col2Im` & `aten.im2col` (batched & unbatched), `aten.upsample_*` / `aten._upsample_*` (including `_aa` & `nearest_exact`, symbolic `AsSymInts` sizes, and explicit scales) -> opset 29 `Resize` (`axes`, `antialias`, `exclude_outside`, `cubic_coeff_a`, `nearest_mode`, `coordinate_transformation_mode`), `torchvision.deform_conv2d` -> `DeformConv`, `torchvision.roi_align`/`ps_roi_align` -> `RoiAlign`, `torchvision.roi_pool` -> `MaxRoiPool`, `torchvision.nms` -> `NonMaxSuppression`, `aten.pixel_shuffle` -> `DepthToSpace(mode="CRD")`, `aten.pixel_unshuffle` -> opset 28/29 native `SpaceToDepth(mode="CRD")`.
  - `recurrent` (`src/ops/recurrent.rs`): `aten.lstm.input`, `aten.gru.input`, `aten.rnn_tanh.input`, `aten.rnn_relu.input` -> native ONNX `LSTM`, `GRU` (`linear_before_reset=1`), and `RNN` with multi-layer, bidirectional, `batch_first`, bias, and PyTorch->ONNX gate reordering.
  - `residual` (`src/ops/residual.rs`): opset 26 `BitCast` (`aten.view.dtype`, exact IEEE-754 `aten.signbit`, `aten.nextafter`, `aten.copysign`), opset 29 `LogCumSumExp` (`aten.logcumsumexp`), standard ONNX Lp `cdist`, `Unique` (`_unique`, `_unique2`, `unique_dim`) & `Compress` (`unique_consecutive`), `CenterCropPad`, `diag`/`diagonal`/`diag_embed`/`trace`, `bucketize`/`searchsorted`, `bincount` (weighted & unweighted), `histc`, exact integer & float `TopK` (`kthvalue`/`median`/`nanmedian`/`mode`/`argsort`/`sort`), `hypot`/`heaviside`/`fmax`/`fmin`, `allclose`/`isclose` (with `equal_nan`), `equal`, `bilinear`, `complex`/`polar`, `linalg_cross`/`cross`, `rrelu_with_noise_functional`, `_grouped_mm`, `is_nonzero`, `det`/`logdet`, and `stft`.
- **Complex, Spectral (FFT/STFT/Windows), Special, Symbolic, and Linear Algebra Ops:**
  - `complex` (`src/ops/complex.rs`): unified packed `[..., 2]` complex-tensor layer handling constructors/views (`complex`, `polar`, `view_as_real*`, `view_as_complex*`, `real`, `imag`, `conj_physical`, `_conj*`, `resolve_conj`, `resolve_neg`, `angle`, `abs`, `sgn`), arithmetic & math (`add`/`sub`/`mul`/`div`/`neg`/`exp`/`log`/`sqrt`/`sin`/`cos`/`matmul`/`mm`/`bmm`/`eq`/`ne` with mixed real+complex promotion and complex `alpha`), and complex-aware movement/selection/reductions (`reshape`/`view`/`transpose`/`permute`/`movedim`/`swapaxes`/`slice`/`select`/`narrow`/`expand`/`unsqueeze`/`squeeze`/`cat`/`stack`/`split`/`chunk`/`unbind`/`where`/`index_select`/`gather`/`sum`/`mean`) preserving the trailing `[real, imag]` lane through one centralized axis-translation path.
  - `fft` (`src/ops/fft.rs`): native opset 29 `DFT`, `STFT`, `HannWindow`, `HammingWindow` (`alpha=0.54`, `beta=0.46`, preserving length-1 `[1.0]`), and `BlackmanWindow` covering `_fft_{c2c,c2r,r2c}`, `fft_{fft,ifft,rfft,irfft,hfft,ihfft}`, 2-D and N-D variants (`fft2`/`ifft2`/`rfft2`/`irfft2`/`fftn`/`ifftn`/`rfftn`/`irfftn`), `stft.{default,center}`, and `{hann,hamming,blackman}_window.*`.
  - `special` (`src/ops/special.rs`): `special_{erf,erfc,erfcx,erfinv,ndtr,ndtri,log_ndtr}`, `i0`/`i0e`/`i1`/`i1e`, `bessel_{j0,j1,y0,y1}`, `modified_bessel_{i0,i1,k0,k1}`, `scaled_modified_bessel_{i0,i1,k0,k1}`, `spherical_bessel_j0`, `lgamma`/`special_gammaln`, `digamma`, `polygamma`, `multigammaln`/`mvlgamma`, `zeta`, `igamma`/`igammac`/`gammainc`/`gammaincc`, `sinc`, `xlogy`, `xlog1py`, `entr`, `logit`, `expit`, `exp2`, `expm1`, `log1p`.
  - `symbolic` (`src/ops/symbolic.rs`): direct `onnx_symbolic._symbolic` and `_symbolic_multi_out` passthrough with `"ai.onnx"` -> `""` normalization, opset-29 preservation/compatibility checks, and custom-domain version conflict rejection.
  - `linalg_std` (`src/ops/linalg_std.rs`): standard ONNX linalg (`_linalg_det`, `linalg_vector_norm` preserving rank for `dim=None, keepdim=True`, `linalg_matrix_norm.{default,str_ord}` for `"fro"`/`±1`/`±inf`, `linalg_norm`/`norm.*`, `linalg_diagonal`, `linalg_vecdot`, `linalg_multi_dot` with DP matrix-chain ordering, `linalg_householder_product`, `linalg_vander`, `addbmm`, `addmv`, `addr`, `outer`, `kron`, `tensordot` via native `Einsum`, `tril_indices`/`triu_indices`) and additional core ops (`round.decimals`, `gcd`/`lcm`, `ldexp`/`frexp` via staged scaling & `BitCast`, `renorm`, `take`/`put`, `masked_scatter`, `index_add`, `diagonal_scatter`, `unfold`, `movedim`/`moveaxis`/`swapaxes`/`swapdims`, `meshgrid`, `cartesian_prod`, `combinations`, `block_diag`, `diff`, `gradient` with `edge_order=1/2`, `trapezoid`/`cumulative_trapezoid`).
  - `linalg` (`src/ops/linalg.rs`) & portable `FunctionProto` fallbacks (`src/ops/linalg_functions.rs`): lowers PyTorch matrix inverse, decompositions, linear solves, and derived linear-algebra ops for both real (`Float16`/`BFloat16`/`Float32`/`Float64`) and packed complex (`complex64`/`complex128` via `complex=1`) matrices onto the fast blocked BLAS-3 **`pkg.torch.aten` opset-1** operator set (`linalg_inv`/`linalg_inv_ex`/`inverse`, `linalg_cholesky`/`linalg_cholesky_ex`/`cholesky`/`cholesky_inverse`/`cholesky_solve`, `linalg_solve_triangular`, `linalg_lu_factor`/`linalg_lu_factor_ex`/`linalg_lu`/`linalg_lu_solve`, `linalg_solve`/`linalg_solve_ex`, `linalg_qr`, `linalg_svd`/`_linalg_svd`/`linalg_svdvals`, `linalg_eigh`/`_linalg_eigh`/`linalg_eigvalsh`, overflow-safe `linalg_slogdet`, spectral & nuclear `linalg_matrix_norm`, `linalg_pinv.*`, `linalg_matrix_rank.*`, `linalg_cond.*`, `linalg_lstsq`). For real-only calls (`complex=0`), automatically attaches polymorphic, standard-ONNX opset-29 `ModelFunction` bodies in `graph.model_functions` for `linalg_inv`, `linalg_solve_triangular`, `linalg_cholesky_ex`, `linalg_lu_factor_ex`, and `linalg_lu_solve` (pruning any conflicting real-only `FunctionProto` if the same op is also called with `complex=1`). Native EPs (`nxrt-ep-cpu`, `nxrt-ep-cuda`) claim both real and complex `pkg.torch.aten` nodes directly without inlining, while generic ONNX runtimes can inline the attached `FunctionProto`s for portable real execution.
- **Zero-Copy Weights & Standard Operator Fusion:**
  - Opt-in zero-copy uncompressed ZIP weight loading (`ImportOptions::zero_copy_mmap`, `src/archive.rs` & `src/signature.rs`): parses and memory-maps on-disk `STORED` little-endian contiguous zero-offset weight/constant entries from one immutable mapping as `WeightRef::External` with in-place CRC32 verification.
  - `StandardOpFusion` integration (`src/lib.rs`, `ImportOptions::fuse_standard_ops = true`): fuses decomposed RoPE (`RotaryEmbedding`), `LinearAttention`, `RMSNormalization`, `LayerNormalization`, `Attention`, `Gelu`, and `Swish` at `.pt2` import time (benefiting both direct `InferenceSession` execution and `.onnx` files exported by `onnx-torch-importer convert`).
  - Any unimplemented op encountered in a graph is aggregated into a single `ImportError::UnsupportedOps` diagnostic listing every unique `(target, input dtypes/ranks)`.

## 6. Usage

### Rust Library

```rust,ignore
use nxrt_session::{DevicePreference, InferenceSession};
use onnx_torch_importer::{ImportOptions, import_pt2};

let imported = import_pt2("model.pt2", &ImportOptions::default())?;
if let Some(meta_json) = &imported.metadata_json {
    println!("Synthesized stateful InferenceMetadata:\n{meta_json}");
}
let mut session = InferenceSession::builder()
    .model_graph(imported.graph, imported.weights)
    .device(DevicePreference::Cpu)
    .build()?;

// Step 0: omit state_in_* inputs to automatically use ONNX IR >= 4 initializer defaults.
let step0 = session.run(&[("x", &input_tensor)])?;
// Step 1: pass step 0's mutated state output back into state_in_*.
let step1 = session.run(&[("x", &input_tensor), ("state_in_acc", &step0[1])])?;
```

### Standalone CLI

```bash
cargo build --locked -p nxrt-cli --no-default-features --features pt2 --bin onnx-torch-importer

# Inspect archive models, user I/O, stateful I/O, and synthesized metadata
./target/debug/onnx-torch-importer inspect model.pt2 --metadata

# Convert to ONNX (IR 14, opset 29) and write inference_metadata.json
./target/debug/onnx-torch-importer convert model.pt2 -o model.onnx --metadata-out inference_metadata.json

# Execute directly on the native CPU InferenceSession across multiple steps
./target/debug/onnx-torch-importer run model.pt2 --steps 3 --fill 1.0
```
