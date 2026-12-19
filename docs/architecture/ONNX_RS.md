# onnx-std — ONNX in Rust

> A pure-Rust replacement for the `onnx` Python package and C++ reference implementation.
> High-performance model I/O, validation, transformation, and tooling — no protobuf
> compiler, no C++ build, no numpy dependency.

**Scope:** The ONNX standard library (load/save/validate/transform models). NOT a runtime.
nxrt consumes onnx-std as a library; they are separate concerns.

---

## Table of Contents

1. [Motivation](#1-motivation)
2. [Architecture Overview](#2-architecture-overview)
3. [Protobuf Serde](#3-protobuf-serde)
4. [IR Layer](#4-ir-layer)
5. [Textual Representation](#5-textual-representation)
6. [JSON & TextProto Support](#6-json--textproto-support)
7. [Op Schema System](#7-op-schema-system)
8. [Checker / Validator](#8-checker--validator)
9. [Shape Inference](#9-shape-inference)
10. [Version Converter](#10-version-converter)
11. [Custom Op Registration](#11-custom-op-registration)
12. [Python Bindings](#12-python-bindings)
13. [Crate Structure](#13-crate-structure)
14. [Relationship to nxrt](#14-relationship-to-nxrt)
15. [Phased Roadmap](#15-phased-roadmap)
16. [Open Questions](#16-open-questions)

---

## 1. Motivation

### Why rewrite?

| Problem | Current (Python/C++) | Rust |
|---------|---------------------|------|
| Import time | `import onnx` → ~2s (protobuf + numpy) | Near-zero cold start |
| Build complexity | C++ protobuf compiler + cmake + platform deps | `cargo build`, zero system deps |
| Large model I/O | Full deserialization into Python objects | mmap + zero-copy, stream processing |
| Validation speed | Python checker + C++ shape inference (FFI hop) | Single-process, no FFI |
| Extensibility | Monkey-patching Python, C++ plugin API limited | Trait-based, compile-time checked |
| Distribution | Platform-specific wheels with C extensions | Pure Rust, cross-compile to anything |
| Memory safety | C++ onnx.proto manipulation is manual | Ownership-checked by compiler |

### What this is NOT

- NOT a runtime (that's nxrt)
- NOT a model optimizer (that's `nxrt-optimizer`)
- NOT onnxscript/torchscript (graph construction DSLs are out of scope)

This is the **standard library** for working with ONNX models as data.

---

## 2. Architecture Overview

```
┌────────────────────────────────────────────────────────────────┐
│                     Python Bindings (PyO3)                      │
│                     `pip install onnx-std`                       │
├────────────────────────────────────────────────────────────────┤
│                                                                │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────────┐  │
│  │ Checker  │  │ Version  │  │ Shape    │  │ Custom Op    │  │
│  │          │  │ Converter│  │ Inference│  │ Registry     │  │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘  └──────┬───────┘  │
│       │              │              │               │          │
│  ┌────▼──────────────▼──────────────▼───────────────▼──────┐  │
│  │                    Op Schema Registry                    │  │
│  │                    (YAML-generated)                      │  │
│  └─────────────────────────┬───────────────────────────────┘  │
│                            │                                   │
│  ┌─────────────────────────▼───────────────────────────────┐  │
│  │                         IR Layer                         │  │
│  │               (Graph, Node, Value, Tensor)               │  │
│  └─────────────────────────┬───────────────────────────────┘  │
│                            │                                   │
│  ┌────────────┐  ┌─────────▼──────┐  ┌─────────────────────┐ │
│  │ Text       │  │ Protobuf Serde │  │ JSON / TextProto    │ │
│  │ Format     │  │ (.onnx/.pb)    │  │                     │ │
│  │ (.onnxtxt) │  │                │  │                     │ │
│  └────────────┘  └────────────────┘  └─────────────────────┘ │
│                          │                                     │
│              ┌───────────┼───────────┐                        │
│              ▼           ▼           ▼                        │
│         .onnx        external     safetensors                 │
│         (binary)     data files   (.safetensors)              │
└────────────────────────────────────────────────────────────────┘
```

---

## 3. Protobuf Serde

### 3.1 Design Goals

- **Zero-copy weight access** via mmap — never load 70GB of weights into heap
- **Streaming parse** for models that don't fit in memory
- **External data** as first-class concept (ORT's `external_data_helper` is an afterthought)
- **Safetensors** as an alternative weight format (popular, safer, faster)
- **Round-trip fidelity** — load → save → load produces identical bytes

### 3.2 Extensible Format System

Model serialization is trait-based. Built-in formats (protobuf, safetensors) are just
default implementations. Users can register custom formats for proprietary or emerging
standards.

```rust
/// A format that can load/save ONNX models.
/// Implement this trait to add support for custom serialization formats.
pub trait ModelFormat: Send + Sync {
    /// Format identifier (e.g., "onnx-pb", "safetensors", "gguf").
    fn id(&self) -> &str;

    /// File extensions this format handles (e.g., ["onnx", "pb"]).
    fn extensions(&self) -> &[&str];

    /// Probe: can this format load the given file? (magic bytes / extension check)
    fn can_load(&self, path: &Path) -> bool;

    /// Load a model from this format.
    fn load(&self, path: &Path, opts: &LoadOptions) -> Result<Model, LoadError>;

    /// Save a model in this format. Return Err(Unsupported) if save not implemented.
    fn save(&self, model: &Model, path: &Path, opts: &SaveOptions) -> Result<(), SaveError>;

    /// Load only the graph structure (no weights). Useful for inspection.
    fn load_graph_only(&self, path: &Path) -> Result<Model, LoadError> {
        // Default: load full model. Formats can override for efficiency.
        self.load(path, &LoadOptions::default())
    }
}

/// A weight backend that can load/save tensor data.
/// Separate from ModelFormat because a single model can mix weight backends
/// (e.g., graph in .onnx, weights in .safetensors).
pub trait WeightBackend: Send + Sync {
    /// Backend identifier (e.g., "inline", "external-data", "safetensors", "gguf").
    fn id(&self) -> &str;

    /// Look up a tensor by name.
    fn get(&self, tensor_name: &str) -> Result<Option<WeightRef>, WeightError>;

    /// Store a tensor. Used during save.
    fn put(&mut self, tensor_name: &str, data: &[u8], dtype: DataType, shape: &[i64]) -> Result<(), WeightError>;

    /// List all available tensor names.
    fn tensor_names(&self) -> Vec<&str>;

    /// Flush/finalize (e.g., write safetensors header after all puts).
    fn finalize(&mut self) -> Result<(), WeightError> { Ok(()) }
}
```

### 3.3 Format Registry

```rust
/// Global registry of model formats and weight backends.
pub struct FormatRegistry {
    formats: Vec<Box<dyn ModelFormat>>,
    weight_backends: HashMap<String, Box<dyn WeightBackend>>,
}

impl FormatRegistry {
    /// Create with built-in formats.
    pub fn with_builtins() -> Self {
        let mut registry = Self::empty();
        registry.register_format(OnnxProtobufFormat::new());   // .onnx / .pb
        registry.register_format(SafetensorsFormat::new());     // .safetensors
        registry
    }

    /// Register a custom format.
    pub fn register_format<F: ModelFormat + 'static>(&mut self, format: F);

    /// Register a custom weight backend.
    pub fn register_weight_backend<W: WeightBackend + 'static>(&mut self, backend: W);

    /// Auto-detect format and load.
    pub fn load(&self, path: &Path) -> Result<Model, LoadError> {
        // 1. Try extension match
        // 2. Fall back to probing (magic bytes)
        // 3. Err if no format matches
        for fmt in &self.formats {
            if fmt.can_load(path) {
                return fmt.load(path, &LoadOptions::default());
            }
        }
        Err(LoadError::UnknownFormat(path.to_path_buf()))
    }

    /// Auto-detect format and save.
    pub fn save(&self, model: &Model, path: &Path, opts: &SaveOptions) -> Result<(), SaveError>;
}
```

### 3.4 Built-in: Protobuf Format

```rust
/// Standard ONNX protobuf format (.onnx, .pb).
pub struct OnnxProtobufFormat;

impl ModelFormat for OnnxProtobufFormat {
    fn id(&self) -> &str { "onnx-pb" }
    fn extensions(&self) -> &[&str] { &["onnx", "pb"] }
    fn can_load(&self, path: &Path) -> bool {
        // Check extension or protobuf magic bytes
        todo!()
    }
    fn load(&self, path: &Path, opts: &LoadOptions) -> Result<Model, LoadError> {
        // 1. mmap the file
        // 2. Decode protobuf header + graph structure via prost
        // 3. For each initializer:
        //    - Inline: reference the mmap slice (zero-copy)
        //    - External data: register in mmap registry (lazy load)
        // 4. Return Model with lazy WeightRef handles
        todo!()
    }
    fn save(&self, model: &Model, path: &Path, opts: &SaveOptions) -> Result<(), SaveError> {
        todo!()
    }
}
```

### 3.5 Built-in: Safetensors Weight Backend

```rust
/// Safetensors as a weight backend.
pub struct SafetensorsBackend {
    files: HashMap<PathBuf, Arc<SafetensorsFile>>,
}

impl WeightBackend for SafetensorsBackend {
    fn id(&self) -> &str { "safetensors" }
    fn get(&self, tensor_name: &str) -> Result<Option<WeightRef>, WeightError> {
        // Look up across all registered .safetensors files
        todo!()
    }
    fn put(&mut self, tensor_name: &str, data: &[u8], dtype: DataType, shape: &[i64]) -> Result<(), WeightError> {
        todo!()
    }
    fn tensor_names(&self) -> Vec<&str> { todo!() }
}
```

### 3.6 Example: Custom GGUF Format (User-Provided)

```rust
/// User registers GGUF support — onnx-std doesn't need to know about it.
struct GgufFormat;

impl ModelFormat for GgufFormat {
    fn id(&self) -> &str { "gguf" }
    fn extensions(&self) -> &[&str] { &["gguf"] }
    fn can_load(&self, path: &Path) -> bool {
        // Check GGUF magic bytes: 0x46475547
        todo!()
    }
    fn load(&self, path: &Path, opts: &LoadOptions) -> Result<Model, LoadError> {
        // Parse GGUF header → construct ONNX IR graph
        // Map GGUF tensor metadata → WeightRef
        todo!()
    }
    fn save(&self, _model: &Model, _path: &Path, _opts: &SaveOptions) -> Result<(), SaveError> {
        Err(SaveError::Unsupported("GGUF save not implemented".into()))
    }
}

// Registration:
registry.register_format(GgufFormat);
```

### 3.7 Composite Loading (Multiple Weight Sources)

```rust
impl ModelLoader {
    /// Load model graph from one source, weights from another.
    /// e.g., graph from .onnx, weights from .safetensors
    pub fn load_composite(
        graph_path: &Path,
        weight_backends: Vec<Box<dyn WeightBackend>>,
    ) -> Result<Model, LoadError>;
}

/// How to persist weights on save.
pub struct SaveOptions {
    /// Weight storage strategy.
    pub weights: WeightStrategy,
    /// Protobuf format version (default: proto3).
    pub proto_version: ProtoVersion,
    /// Maximum size for inline weights (bytes). Larger → external file.
    pub inline_threshold: usize,  // default: 1024 (1KB)
}

#[derive(Clone, Debug)]
pub enum WeightStrategy {
    /// All weights inline in .onnx (original behavior).
    Inline,
    /// Weights in separate external data files (ONNX standard external data).
    ExternalData {
        /// Directory for external data files.
        data_dir: PathBuf,
        /// Split into multiple files if > threshold.
        max_file_size: Option<usize>,
    },
    /// Weights in safetensors format.
    Safetensors {
        /// Output .safetensors path.
        path: PathBuf,
    },
    /// Mixed: small weights inline, large weights external.
    Mixed {
        threshold: usize,
        external: Box<WeightStrategy>,
    },
}
```

### 3.8 Weight Reference (Zero-Copy)

```rust
/// A reference to weight data. Never copies until explicitly materialized.
pub enum WeightRef {
    /// Points into the mmap'd .onnx file.
    Inline { mmap: Arc<Mmap>, offset: usize, len: usize },
    /// Points to a mmap'd external data file.
    External { mmap: Arc<Mmap>, offset: usize, len: usize, path: PathBuf },
    /// Points into a safetensors file (via safetensors crate).
    Safetensors { file: Arc<SafetensorsFile>, tensor_name: String },
    /// Owned bytes (created programmatically, not from file).
    Owned(Vec<u8>),
}

impl WeightRef {
    /// Get a byte slice without copying. Works for all variants.
    pub fn as_bytes(&self) -> &[u8];

    /// Get typed slice (e.g., &[f32]). Checks alignment.
    pub fn as_slice<T: Pod>(&self) -> Result<&[T], AlignmentError>;

    /// Materialize into owned Vec<u8> (only copies if needed).
    pub fn to_owned(&self) -> Vec<u8>;

    /// Size in bytes.
    pub fn len(&self) -> usize;

    /// Data type (from associated TensorProto metadata).
    pub fn dtype(&self) -> DataType;

    /// Shape.
    pub fn shape(&self) -> &[i64];
}
```

### 3.9 Weight Conversion Utilities

```rust
/// Convert between weight formats.
pub struct WeightConverter;

impl WeightConverter {
    /// Convert model weights: any backend → safetensors.
    pub fn to_safetensors(model: &Model, output: &Path) -> Result<(), ExportError>;

    /// Convert safetensors → ONNX external data.
    pub fn to_external_data(st_path: &Path, output_dir: &Path) -> Result<Vec<ExternalDataRef>, ImportError>;

    /// Repack weights: consolidate multiple external files into one.
    pub fn repack(model: &mut Model, strategy: WeightStrategy) -> Result<(), SaveError>;
}
```

---

## 4. IR Layer

Reuse the design from `nxrt-ir` (which was based on Justin's onnx-ir-py) but
with a key difference: **this IR is for the ONNX standard library** (validate, transform,
convert), not for runtime execution.

### 4.1 What's Shared vs. What's Different

| Concept | onnx-std IR | nxrt-ir (nxrt) |
|---------|-----------|------------------------|
| Graph, Node, Value | ✅ Same core types | ✅ Same |
| TensorLayout / strides | ❌ Not needed | ✅ Runtime concern |
| DeviceId placement | ❌ Not needed | ✅ Runtime concern |
| Subgraph (If/Loop/Scan) | ✅ Full support | ✅ Full support |
| Op domain + version | ✅ Rich (version converter needs it) | ✅ Basic |
| Function definitions | ✅ First-class (for expanding/inlining) | ❌ Inlined at load time |
| Metadata / doc_string | ✅ Preserved | ❌ Stripped |
| Training info | ✅ Preserved (for training tools) | ❌ Inference only |

### 4.2 Design Choice: Shared Crate or Separate?

**Option A: onnx-std has its own IR, nxrt converts on load.**
- Pro: Each IR is optimal for its purpose
- Con: Conversion cost, two representations to maintain

**Option B: Shared `onnx-ir` crate, both depend on it.**
- Pro: One IR, no conversion
- Con: IR carries fields one side doesn't need (layout, device, doc_string)

**Recommendation: Option B with feature flags.** Shared `onnx-ir` crate. Fields like
`TensorLayout` and `DeviceId` are behind a `runtime` feature. Fields like `doc_string`
and `training_info` are behind a `standard` feature. Both sides see the same `Graph`/`Node`/`Value`.

---

## 5. Textual Representation

A human-readable text format for ONNX models. For debugging, diffing, code review, and
version control.

### 5.1 Why

- Binary protobuf is unreadable → can't `git diff` model changes
- Existing `onnx.printer` and `onnx.parser` are reference.

### 5.2 Format Design

Follow the exact design in the onnx repo.

### 5.3 Design Principles

- **Round-trip:** parse(print(model)) == model (modulo whitespace)
- **Weights are references, not inline.** Text format never embeds binary data
- **SSA-like syntax** — matches how people think about dataflow graphs
- **Attribute syntax:** `{ key: value }` after op, compact
- **Type syntax:** `dtype[shape]` (e.g., `f32[batch, 512]`)
- **Comments:** `//` line comments
- **Subgraphs:** Nested `graph` blocks for If/Loop/Scan body

### 5.4 Implemented API

```rust
pub fn to_text(model: &Model) -> String;
pub fn to_text_with(model: &Model, opts: &PrintOptions) -> String;
pub fn from_text(source: &str) -> Result<Model>;

pub struct PrintOptions {
    /// Indentation string (default: "  ").
    pub indent: String,
    /// Show weight shapes but not data (default: true).
    pub weight_shapes_only: bool,
    /// Show doc_strings (default: false).
    pub doc_strings: bool,
}
```

The implementation is split internally into `text::ser` and `text::de`,
mirroring serde terminology. The modules remain private; callers use the
stateless free functions above. `Model::to_text`, `Model::to_text_with`, and
`Model::from_text` are convenience methods that delegate to them.

---

## 6. JSON & TextProto Support

### 6.1 JSON

Round-trip JSON serialization for web tooling, APIs, and interchange with non-protobuf
ecosystems.

```rust
let json = onnx_std::json::to_json(&model)?;
let model = onnx_std::json::from_json(&json)?;
```

JSON uses the canonical protobuf JSON mapping. The current serializer is
deterministically pretty-printed, so it does not need format-specific options.

### 6.2 TextProto

For compatibility with protobuf text format tooling.

```rust
let text = onnx_std::textproto::to_textproto(&model)?;
let model = onnx_std::textproto::from_textproto(&text)?;
```

**Implemented.** The functions live in `onnx_std::textproto`, alongside the
existing `onnx_std::json` module, rather than behind a zero-sized
`OnnxTextProto` type. Free functions are more idiomatic for stateless format
conversion and make the two protobuf interchange APIs predictable.

The implementation emits standard protobuf TextFormat field names and syntax:
quoted/escaped strings and bytes, named ONNX enums, nested `{ ... }` messages,
and one line per repeated value. `raw_data` is emitted as an escaped byte
string. Parsing and printing share the generated `ModelProto` conversion path
with binary protobuf and JSON. This gives Rust users a dependency-light,
inspectable interchange format for golden fixtures, diffs, debugging, and
interop with `google.protobuf.text_format` / `onnx.text_format`, without
confusing it with the human-oriented ONNX DSL in §5. Populated proto fields
that the shared IR cannot retain produce explicit errors rather than being
silently discarded.

**§11 implementation note (Wave 8, `1abcf8c`).** TextProto serde is implemented
through this shared protobuf conversion path, so TextFormat parsing and printing
retain the same explicit unsupported-field behavior as binary and JSON I/O.

### 6.3 Unified string-codec API

The three string formats retain their idiomatic free-function pairs:

```rust
text::{to_text, to_text_with, from_text}
json::{to_json, from_json}
textproto::{to_textproto, from_textproto}
```

For generic tooling, zero-sized `Text`, `Json`, and `TextProto` markers implement
one shared trait:

```rust
pub trait TextCodec {
    type Options: Default;
    fn serialize(model: &Model, options: &Self::Options) -> Result<String>;
    fn deserialize(source: &str) -> Result<Model>;
}
```

`Text::Options` is `PrintOptions`; JSON and TextProto use `()`. The marker types
do not replace the free functions—they provide a uniform generic surface while
the free functions remain the direct API.

Binary protobuf `load_model` / `save_model` and the §3 `ModelFormat` /
`FormatRegistry` file-format system remain separate. They operate on paths,
external weight backends, extension detection, and file-level concerns rather
than in-memory strings.

---

## 7. Op Schema System

### 7.1 YAML-Defined Schemas

Instead of maintaining 700+ op schemas in C++ (onnx/defs.cc) or Python, define them
declaratively in YAML files and code-gen Rust structs.

```yaml
# schemas/standard/matmul.yaml
domain: ""
name: MatMul
since_version: 13
doc: "Matrix multiplication of two tensors."

inputs:
  - name: A
    type_str: "T"
    doc: "First input tensor"
  - name: B
    type_str: "T"
    doc: "Second input tensor"

outputs:
  - name: Y
    type_str: "T"
    doc: "Output tensor"

type_constraints:
  - type_param: "T"
    allowed:
      - float16
      - float32
      - float64
      - int32
      - int64
      - uint32
      - uint64
      - bfloat16

shape_inference: matmul  # references a named shape rule
```

```yaml
# schemas/standard/gemm.yaml
domain: ""
name: Gemm
since_version: 13
doc: "General Matrix multiplication."

attributes:
  - name: alpha
    type: float
    default: 1.0
  - name: beta
    type: float
    default: 1.0
  - name: transA
    type: int
    default: 0
  - name: transB
    type: int
    default: 0

inputs:
  - name: A
    type_str: "T"
  - name: B
    type_str: "T"
  - name: C
    type_str: "T"
    optional: true

outputs:
  - name: Y
    type_str: "T"

type_constraints:
  - type_param: "T"
    allowed: [float16, float32, float64, bfloat16, uint32, uint64, int32, int64]

shape_inference: gemm
```

### 7.2 Code Generation

```
schemas/
  standard/           # ONNX standard ops (ai.onnx domain)
    matmul.yaml
    gemm.yaml
    conv.yaml
    ...
  contrib/             # Contrib ops (com.microsoft, etc.)
    fused_attention.yaml
    rotary_embedding.yaml
    ...
  training/            # Training ops (ai.onnx.training)
    ...

build.rs → codegen → src/generated/
  op_schemas.rs        # All OpSchema structs
  op_registry.rs       # HashMap<(domain, name, version), OpSchema>
```

```rust
/// Generated op schema (one per op version).
pub struct OpSchema {
    pub domain: &'static str,
    pub name: &'static str,
    pub since_version: u32,
    pub doc: &'static str,
    pub inputs: &'static [InputSpec],
    pub outputs: &'static [OutputSpec],
    pub attributes: &'static [AttributeSpec],
    pub type_constraints: &'static [TypeConstraint],
    pub shape_inference_fn: Option<ShapeInferenceFn>,
    pub deprecated: bool,
}

pub struct InputSpec {
    pub name: &'static str,
    pub type_str: &'static str,
    pub doc: &'static str,
    pub optional: bool,
    pub variadic: bool,
    pub differentiable: Differentiability,
}

pub struct AttributeSpec {
    pub name: &'static str,
    pub attr_type: AttributeType,
    pub required: bool,
    pub default_value: Option<AttributeDefault>,
    pub doc: &'static str,
}

pub struct TypeConstraint {
    pub type_param: &'static str,
    pub allowed_types: &'static [DataType],
}
```

### 7.3 Why YAML Instead of .cc or .py

| Approach | Pros | Cons |
|----------|------|------|
| C++ (current onnx) | Fast at runtime | Build nightmare, hard to parse/modify |
| Python decorators | Easy to write | Slow, not usable from Rust |
| YAML + codegen | Human-readable, diffable, language-agnostic, CI-lintable | One-time codegen setup |
| Protobuf schema | Already exists (onnx.in.proto) | Not expressive enough for constraints |

### 7.4 Bootstrap: Generate YAML from Existing onnx

One-time Python script to extract all op schemas from `onnx.defs` → YAML:

```python
# scripts/export_schemas.py
import onnx
from onnx import defs
for schema in defs.get_all_schemas_with_history():
    write_yaml(schema)  # domain, name, since_version, inputs, outputs, attrs, type_constraints
```

After bootstrap, YAML files are the source of truth. New ops added as YAML.

---

## 8. Checker / Validator

### 8.1 Extensible Validation Architecture

```rust
/// A validation rule that checks one aspect of a model.
pub trait ValidationRule: Send + Sync {
    /// Unique identifier for this rule (for enable/disable).
    fn id(&self) -> &str;

    /// Severity level.
    fn severity(&self) -> Severity;

    /// Run the check. Return violations found.
    fn check(&self, model: &Model, ctx: &ValidationContext) -> Vec<Violation>;
}

pub enum Severity {
    Error,    // Model is invalid per ONNX spec
    Warning,  // Likely mistake but technically valid
    Info,     // Suggestion / best practice
}

pub struct Violation {
    pub rule_id: String,
    pub severity: Severity,
    pub message: String,
    pub location: ViolationLocation,
}

pub enum ViolationLocation {
    Model,
    Graph { graph_name: String },
    Node { graph_name: String, node_name: String, node_index: usize },
    Value { graph_name: String, value_name: String },
    Initializer { name: String },
}
```

### 8.2 Built-in Rules

```rust
/// The standard checker — all ONNX spec-mandated checks.
pub struct OnnxChecker {
    rules: Vec<Box<dyn ValidationRule>>,
    disabled: HashSet<String>,
}

impl OnnxChecker {
    pub fn new() -> Self {
        let mut checker = Self::empty();
        // Structural rules
        checker.add_rule(GraphAcyclicRule);
        checker.add_rule(UniqueValueNamesRule);
        checker.add_rule(InputOutputDeclaredRule);
        checker.add_rule(NoUnconnectedNodesRule);

        // Op-level rules (driven by OpSchema registry)
        checker.add_rule(OpExistsInDomainRule);
        checker.add_rule(InputCountMatchesSchemaRule);
        checker.add_rule(OutputCountMatchesSchemaRule);
        checker.add_rule(AttributeTypeMatchesSchemaRule);
        checker.add_rule(RequiredAttributePresentRule);
        checker.add_rule(TypeConstraintSatisfiedRule);

        // Type rules
        checker.add_rule(InitializerTypeMatchesDeclaredRule);
        checker.add_rule(DataTypeValidRule);

        // IR rules
        checker.add_rule(IrVersionSupportedRule);
        checker.add_rule(OpsetImportPresentRule);

        checker
    }

    /// Run all enabled rules.
    pub fn check(&self, model: &Model) -> ValidationResult;

    /// Disable a specific rule by id.
    pub fn disable_rule(&mut self, rule_id: &str);

    /// Add a custom rule.
    pub fn add_rule<R: ValidationRule + 'static>(&mut self, rule: R);
}

pub struct ValidationResult {
    pub violations: Vec<Violation>,
    pub errors: usize,
    pub warnings: usize,
}

impl ValidationResult {
    pub fn is_valid(&self) -> bool { self.errors == 0 }
}
```

Implementation status: the checker now has **9 rules**, including the expanded
structural `InputOutputDeclaredRule` and `NoUnconnectedNodesRule`, schema-driven
`TypeConstraintSatisfiedRule`, `InitializerTypeMatchesDeclaredRule`, and the
lower-bound-only `IrVersionSupportedRule`. The IR rule deliberately has **no
artificial upper-version ceiling**. Operator existence, arity, and attribute
checks remain grouped in `SchemaNodeConformsRule`.

### 8.3 Extensibility

Users register custom rules for custom ops or organizational standards:

```rust
// Example: custom rule for a company's model conventions
struct MaxGraphDepthRule { max_depth: usize }

impl ValidationRule for MaxGraphDepthRule {
    fn id(&self) -> &str { "custom.max_graph_depth" }
    fn severity(&self) -> Severity { Severity::Warning }
    fn check(&self, model: &Model, _ctx: &ValidationContext) -> Vec<Violation> {
        // Check nesting depth of subgraphs
        todo!()
    }
}

// Register it
checker.add_rule(MaxGraphDepthRule { max_depth: 5 });
```

---

## 9. Shape Inference ✅ Implemented

### 9.1 Delegates to Existing Crate

Shape inference reuses `nxrt-shape-inference` (already being built for nxrt).
onnx-std wraps it with a higher-level API:

```rust
/// Run shape inference on a model, populating all value type/shape info.
pub fn infer_shapes(model: &mut Model) -> Result<ShapeInferenceResult, ShapeError> {
    let registry = InferenceRegistry::default_registry();
    infer_shapes_with_registry(model, &registry)
}

pub struct ShapeInferenceResult {
    /// Values whose shapes were inferred.
    pub inferred: usize,
    /// Values whose shapes could not be determined (dynamic, unknown op, etc.).
    pub unknown: usize,
    /// Non-fatal diagnostics (currently empty; unresolved values count as unknown).
    pub warnings: Vec<String>,
}
```

### 9.2 Custom Op Shape Inference

Custom ops register the underlying crate's opset-aware `InferenceFn` on an
`InferenceRegistry`, then call `infer_shapes_with_registry`:

```rust
/// Register a shape inference handler for a custom op.
pub fn register_shape_inference(
    registry: &mut InferenceRegistry,
    domain: &str,
    op_type: &str,
    min_opset: u64,
    handler: InferenceFn,
);
```

---

## 10. Version Converter

**Status: ✅ Implemented.** `onnx-std::VersionConverter` upgrades the standard
`ai.onnx` domain through opset 29. It resolves node-local revisions, graph imports,
nested graph attributes and model-local function imports independently. Known
revision boundaries are classified as compatible or adapter-backed; unknown
operators need explicit schema evidence or a registered adapter. Rejections are
transactional and identify the lexical scope, node and revision. Downgrades and
targets above 29 are rejected. Custom domains retain their own imports.

### 10.1 Extensible Conversion Framework

Converts models between opset versions. Each semantic conversion is a standalone
adapter; compatible schema revisions do not need an adapter.

```rust
/// Converts a model from one opset version to another.
pub struct VersionConverter {
    adapters: HashMap<(String, u32, u32), Box<dyn OpAdapter>>,
}

/// Converts one op from version A to version B.
pub trait OpAdapter: Send + Sync {
    /// Source (domain, op, version).
    fn source(&self) -> (&str, &str, u32);
    /// Target version.
    fn target_version(&self) -> u32;
    /// Convert: may rewrite the node, add helper nodes, or change attributes.
    fn adapt(&self, node: &Node, graph: &mut Graph) -> Result<AdaptResult, ConvertError>;
    /// Optional final-opset context for decompositions with versioned helpers.
    fn adapt_for_target(
        &self, node: &Node, graph: &mut Graph, target: u32,
    ) -> Result<AdaptResult, ConvertError> {
        self.adapt(node, graph)
    }
}

pub enum AdaptResult {
    /// Node is compatible as-is (just bump version).
    Compatible,
    /// Node was rewritten in-place.
    Rewritten,
    /// Node was replaced by a subgraph (decomposed).
    Decomposed { replacement_nodes: Vec<Node> },
    /// Cannot convert — op semantics changed in incompatible way.
    Incompatible { reason: String },
}

impl VersionConverter {
    /// Convert model to target opset version transactionally.
    pub fn convert(&self, model: &mut Model, target_opset: u32) -> Result<ConvertReport, ConvertError> {
        // The mutable graph and retained protobuf are synchronized only on success.
    }

    /// Convert a runtime graph without a model or protobuf wrapper.
    pub fn convert_graph(&self, graph: &mut Graph, target_opset: u32) -> Result<ConvertReport, ConvertError> {
        // Nonstandard domains are preserved; the default domain is upgraded.
    }

    /// Borrow the source and return an independent candidate only when conversion is needed.
    pub fn convert_graph_candidate(&self, graph: &Graph, target_opset: u32)
        -> Result<(Option<Graph>, ConvertReport), ConvertError>;

    /// Return an independent model; rejected operators return actionable diagnostics.
    pub fn convert_copy(&self, model: &Model, target_opset: u32) -> Result<Model, ConvertError>;

    /// Register or replace an adapter for `(domain, op_type, source)`.
    pub fn register<A: OpAdapter + 'static>(&mut self, adapter: A);

    /// List available conversions for an op.
    pub fn available_conversions(&self, domain: &str, op: &str) -> Vec<(u32, u32)>;
}

pub struct ConvertReport {
    pub ops_converted: usize,
    pub ops_unchanged: usize,
    pub ops_decomposed: usize,
    pub ops_rejected: usize,
    pub scopes_upgraded: usize,
    pub ops_incompatible: Vec<IncompatibleOp>,
    pub source_opset: u32,
    pub target_opset: u32,
}
```

### 10.2 Adapter Registration

Built-in adapters cover legacy attribute-to-input transitions (`Reshape`,
`Clip`, `Pad`, `Slice`, `TopK`, `Split`, `Squeeze`/`Unsqueeze`, `DFT` and
reductions), `Softmax`/`LogSoftmax`/`Hardmax` axis semantics, `Resize` and
deprecated `Upsample`/`Scatter`, recurrent defaults, `GridSample` mode names,
`GroupNormalization`, `HammingWindow`, `LinearAttention` and
`MeanVarianceNormalization`. Decompositions remain convertible through later
revisions; their helper nodes use the target import and preserve original output
identities. The converter runs permissive shape inference before adapters so
rank/type-dependent rewrites can use inferred facts. Scan opset 8 is rejected
because its batch/time ABI differs from opset 9; retain the source or rewrite
the body explicitly. Legacy Cast string `to` names are translated to the
integer tensor enum. BatchNormalization and Dropout at opset 6 require
explicit inference `is_test=1` (or another nonzero value); omitted means
training and is rejected rather than silently changing to inference.
Legacy `Softmax`, `LogSoftmax`, and `Hardmax` rewrites that flatten the input
restore literal zero extents with `Reshape` at opset 14 and newer. At opset 13
these rewrites require a statically nonempty input shape.
Later legacy BatchNormalization forms with running statistics use the integer
`training_mode` attribute and keep their statistic output positions at opset 14
and newer; live saved statistics cannot be represented and reject conversion.

An existing `Model` retains its source protobuf for lossless metadata. Successful
conversion synchronizes the graph, functions and opset imports without discarding
model training/device annotations, graph metadata or node metadata. Unchanged
external initializers keep their original descriptors instead of being
materialized. Training algorithm and initialization graphs are converted under
the model import; sharding annotations that reference ports removed by a
rewrite reject conversion instead of becoming dangling. `convert_graph` is the
transactional in-place graph entry point; `convert_graph_candidate` borrows the
source and returns an independent candidate only when conversion is needed, so
session EP checks can keep the original graph without cloning it a second time.
`convert_copy` returns an independent model without cloning its graph twice.
Conversion also declines if it would change a function's standard import while
the function has a graph-valued default attribute. Such defaults are bound
when the function is called, not visited as part of its body during conversion.

Users can register adapters for schema revisions not covered by the standard
history:

```rust
converter.register(MyOperatorAdapter);
let report = converter.convert(&mut model, onnx_std::TARGET_OPSET)?;
assert!(report.is_success(), "{}", report.diagnostics());
```

Native sessions use `opset_conversion=auto` under full optimization: a proven
upgrade is committed, otherwise the source graph is retained with a diagnostic.
`opset_conversion=strict` rejects unproven upgrades; `none` disables conversion.
EPContext export retains its existing single-opset policy in automatic mode.
Rewritten nodes are checked against the selected providers' kernel capability
and, when needed, their source-graph partition claims before compilation. The
checks use the graph's per-input shapes, types and layouts. Automatic mode
retains the source graph if a rewrite is unsupported, while strict mode reports
the provider decline. The check also covers compatible nodes whose effective
opset changed and includes explicitly configured CPU fallback when allowed.
If conversion would move a node to a lower-priority provider, `auto` keeps
the source graph. `strict` allows that change with a warning.

The EP tests exercise conversion within each backend's supported subset:

| Backend | Regression |
|---|---|
| CPU | `cargo test -p nxrt-mobius --test opset29_gguf_e2e` checks Qwen prefill and decode against a scalar reference, including KV, hidden states, logits, and rewritten `Softmax@12` and `ReduceSum@12`. |
| Drift Metal | The same test with `NXRT_ML_DRIFT_TEST_PLUGIN` and `NXRT_ML_DRIFT_BACKEND_LIBRARY` checks that Metal owns the rewritten nodes in dense Qwen prefill and runs fixed-QSA Qwen4 prefill/decode. Growing dynamic KV in dense Qwen is outside this coverage. |
| CUDA | The GGUF test with `--features opset-e2e-cuda` and `NXRT_OPSET_E2E_CUDA=1` checks prefill with the rewrites and requires a CUDA session without CPU fallback. |
| QNN HTP and GPU | `cargo test -p nxrt-ep-qnn --lib legacy_add_converts_and_executes_on_exclusive_qnn_backends` runs both mock backends without Host fallback. Set `QNN_TEST_LIB_DIR` and run `cargo test -p nxrt-ep-qnn --test qnn_hardware legacy_add_converts_and_runs_without_host_fallback -- --ignored` on hardware. |
| AMD ROCm | On Linux with the first-party plugin installed, `cargo test -p nxrt-session --test trusted_amdgpu_plugin standard_opset_conversion_routes_legacy_matmul_to_the_rocm_plugin -- --ignored` checks that the plugin owns and executes the upgraded `MatMul`. |

---

## 11. Custom Op Registration

### 11.1 Registry

```rust
/// Global registry for custom op definitions.
pub struct OpRegistry {
    /// Standard ops (populated from codegen'd YAML schemas).
    standard: HashMap<(String, String, u32), OpSchema>,
    /// User-registered custom ops.
    custom: HashMap<(String, String, u32), CustomOpDef>,
}

pub struct CustomOpDef {
    pub schema: OpSchema,
    pub shape_inference: Option<Box<dyn ShapeInferenceHandler>>,
    pub version_adapters: Vec<Box<dyn OpAdapter>>,
    pub checker_rules: Vec<Box<dyn ValidationRule>>,
}

impl OpRegistry {
    /// Register a custom op with full metadata.
    pub fn register_custom_op(&mut self, def: CustomOpDef);

    /// Register from YAML file (same format as standard ops).
    pub fn register_from_yaml(&mut self, yaml_path: &Path) -> Result<(), ParseError>;

    /// Register an entire custom domain from a directory of YAML files.
    pub fn register_domain(&mut self, domain: &str, yaml_dir: &Path) -> Result<(), ParseError>;

    /// Look up schema for an op.
    pub fn get_schema(&self, domain: &str, op_type: &str, opset: u32) -> Option<&OpSchema>;
}
```

### 11.2 Custom Op YAML

Same format as standard ops — just drop a YAML file:

```yaml
# schemas/custom/my_domain/my_op.yaml
domain: "com.mycompany"
name: MyCustomOp
since_version: 1
doc: "My custom operation."

inputs:
  - name: X
    type_str: "T"

outputs:
  - name: Y
    type_str: "T"

attributes:
  - name: mode
    type: string
    required: true

type_constraints:
  - type_param: "T"
    allowed: [float32, float16]

shape_inference: identity  # output shape = input shape
```

---

## 12. Python Bindings

### 12.1 ABI3 Stable ABI

All Python bindings use **PyO3 abi3 mode** targeting the stable limited API. This means:
- One `.so`/`.pyd` per platform, works across Python 3.9+
- No per-Python-version wheel builds
- Future Python versions work without recompilation

```toml
# onnx-std-python/Cargo.toml
[dependencies]
pyo3 = { version = "0.23", features = ["abi3-py39", "extension-module"] }
```

### 12.2 Extensible Traits — Python Interop

All extensible traits (`ModelFormat`, `WeightBackend`, `ValidationRule`, `OpAdapter`,
`ShapeInferenceHandler`) are implementable from Python. Users can subclass in Python
and register with the Rust core — the Rust side calls back into Python via PyO3.

#### Architecture

```
┌─────────────────────────────────────────────────────────┐
│                   Python user code                       │
│   class GgufFormat(onnx_std.ModelFormat): ...             │
│   onnx_std.register_format(GgufFormat())                  │
├─────────────────────────────────────────────────────────┤
│                   PyO3 bridge layer                       │
│   PyModelFormat wraps Python object, implements          │
│   Rust ModelFormat trait, calls back via GIL             │
├─────────────────────────────────────────────────────────┤
│                   Rust core (FormatRegistry)              │
│   Stores Box<dyn ModelFormat> — doesn't know if it's     │
│   Rust-native or Python-backed                           │
└─────────────────────────────────────────────────────────┘
```

#### Bridge Pattern (ModelFormat example)

```rust
// Rust side: bridge that wraps a Python object implementing ModelFormat
#[pyclass]
struct PyModelFormat {
    inner: PyObject,  // Python object with load/save/can_load methods
}

impl ModelFormat for PyModelFormat {
    fn id(&self) -> &str {
        // Cache id string to avoid GIL on every call
        &self.cached_id
    }

    fn extensions(&self) -> &[&str] {
        &self.cached_extensions
    }

    fn can_load(&self, path: &Path) -> bool {
        Python::with_gil(|py| {
            self.inner
                .call_method1(py, "can_load", (path.to_str().unwrap(),))
                .and_then(|r| r.extract::<bool>(py))
                .unwrap_or(false)
        })
    }

    fn load(&self, path: &Path, opts: &LoadOptions) -> Result<Model, LoadError> {
        Python::with_gil(|py| {
            let py_model = self.inner
                .call_method1(py, "load", (path.to_str().unwrap(),))?;
            // Convert Python Model repr → Rust Model
            extract_model(py, py_model)
        })
    }

    fn save(&self, model: &Model, path: &Path, opts: &SaveOptions) -> Result<(), SaveError> {
        Python::with_gil(|py| {
            let py_model = model_to_py(py, model)?;
            self.inner.call_method1(py, "save", (py_model, path.to_str().unwrap()))?;
            Ok(())
        })
    }
}
```

#### Python User API

```python
import onnx_std

# --- Custom model format ---
class GgufFormat(onnx_std.ModelFormat):
    def id(self) -> str:
        return "gguf"

    def extensions(self) -> list[str]:
        return ["gguf"]

    def can_load(self, path: str) -> bool:
        with open(path, "rb") as f:
            return f.read(4) == b"GGUF"

    def load(self, path: str) -> onnx_std.Model:
        # Parse GGUF → construct onnx_std.Model
        ...

    def save(self, model: onnx_std.Model, path: str):
        raise NotImplementedError("GGUF save not supported")

onnx_std.register_format(GgufFormat())

# --- Custom validation rule ---
class MaxNodeCount(onnx_std.ValidationRule):
    def __init__(self, max_nodes: int = 10000):
        self.max_nodes = max_nodes

    def id(self) -> str:
        return "custom.max_node_count"

    def severity(self) -> str:
        return "warning"  # "error" | "warning" | "info"

    def check(self, model: onnx_std.Model) -> list[onnx_std.Violation]:
        count = model.graph.node_count()
        if count > self.max_nodes:
            return [onnx_std.Violation(
                rule_id=self.id(),
                severity=self.severity(),
                message=f"Graph has {count} nodes, exceeds max {self.max_nodes}",
                location="graph",
            )]
        return []

onnx_std.checker.add_rule(MaxNodeCount(5000))

# --- Custom weight backend ---
class RedisWeightBackend(onnx_std.WeightBackend):
    def __init__(self, redis_url: str):
        self.client = redis.Redis.from_url(redis_url)

    def id(self) -> str:
        return "redis"

    def get(self, tensor_name: str) -> bytes | None:
        return self.client.get(f"weight:{tensor_name}")

    def put(self, tensor_name: str, data: bytes, dtype: str, shape: list[int]):
        self.client.set(f"weight:{tensor_name}", data)

    def tensor_names(self) -> list[str]:
        return [k.decode().removeprefix("weight:")
                for k in self.client.keys("weight:*")]

onnx_std.register_weight_backend(RedisWeightBackend("redis://localhost:6379"))

# --- Custom version converter adapter ---
class MyOpV1ToV2(onnx_std.OpAdapter):
    def source(self) -> tuple[str, str, int]:
        return ("com.mycompany", "MyOp", 1)

    def target_version(self) -> int:
        return 2

    def adapt(self, node: onnx_std.Node, graph: onnx_std.Graph) -> str:
        # Rewrite node attributes for v2 semantics
        node.set_attr("new_attr", node.get_attr("old_attr", 0))
        node.remove_attr("old_attr")
        return "rewritten"  # "compatible" | "rewritten" | "incompatible"

onnx_std.version_converter.register(MyOpV1ToV2())

# --- Custom shape inference ---
class MyOpShapeInference(onnx_std.ShapeInferenceHandler):
    def infer(self, node: onnx_std.Node, input_types: list) -> list:
        # Output shape = input shape
        return [input_types[0]] if input_types else []

onnx_std.register_shape_inference("com.mycompany", "MyOp", MyOpShapeInference())
```

#### Bridge Traits Summary

Every extensible Rust trait has a corresponding Python base class and PyO3 bridge:

| Rust Trait | Python Base Class | PyO3 Bridge Struct | GIL Strategy |
|-----------|-------------------|-------------------|---------------|
| `ModelFormat` | `onnx_std.ModelFormat` | `PyModelFormat` | Cache id/extensions; GIL on load/save |
| `WeightBackend` | `onnx_std.WeightBackend` | `PyWeightBackend` | GIL on get/put |
| `ValidationRule` | `onnx_std.ValidationRule` | `PyValidationRule` | Cache id/severity; GIL on check |
| `OpAdapter` | `onnx_std.OpAdapter` | `PyOpAdapter` | Cache source/target; GIL on adapt |
| `ShapeInferenceHandler` | `onnx_std.ShapeInferenceHandler` | `PyShapeInferenceHandler` | GIL on infer |

#### Performance Considerations

- **Hot path (load/inference):** Rust-native implementations avoid GIL entirely
- **Cold path (registration):** Python callbacks cached where possible (id, extensions, severity)
- **GIL strategy:** Acquire only when calling into Python. Release GIL during Rust-internal work
- **Buffer protocol:** Weight data passed as `bytes` / `memoryview` — zero-copy when possible
- **abi3 constraint:** No `PyList::get_item_unchecked` or version-specific optimizations.
  All PyO3 calls use stable limited API only

#### Thread Safety

Python-backed trait objects are `Send + Sync` by wrapping in `PyObject` (which is
`Send`). Thread safety is guaranteed by GIL acquisition on every callback. This means:
- Python-backed formats work correctly in multi-threaded Rust code
- Performance degrades under contention (GIL bottleneck)
- For high-throughput paths, users should prefer Rust-native implementations

### 12.3 Drop-in Compatibility Goal

```python
import onnx_std as onnx  # Drop-in for common use cases

# Load / save (including custom-registered formats)
model = onnx.load("model.onnx")
model = onnx.load("model.gguf")  # works if GgufFormat registered
onnx.save(model, "output.onnx")

# Check (including custom rules)
onnx.checker.check_model(model)

# Shape inference
model = onnx.shape_inference.infer_shapes(model)

# Text format
text = onnx.printer.to_text(model)
model = onnx.parser.from_text(text)

# Version convert
model = onnx.version_converter.convert_version(model, target_version=21)

# Custom ops (YAML registration)
onnx.registry.register_from_yaml("my_ops/")
```

### 12.4 Not a Full Drop-in

Things intentionally NOT replicated:
- `onnx.helper.make_*()` — use onnxscript or direct IR construction instead
- `onnx.numpy_helper` — use `onnx_std.tensor_to_numpy()` / DLPack
- `onnx.compose` — if needed, add as separate feature
- TensorProto direct manipulation — use IR API

---

## 13. Crate Structure

```
onnx-std/                          # Workspace root
├── onnx-ir/                      # Core IR (shared with nxrt via feature flags)
│   ├── src/
│   │   ├── graph.rs
│   │   ├── node.rs
│   │   ├── value.rs
│   │   ├── tensor.rs
│   │   └── ...
│   └── Cargo.toml
├── onnx-proto/                   # Protobuf serde (prost-generated + weight layer)
│   ├── build.rs                  # prost codegen from onnx.proto3
│   ├── src/
│   │   ├── loader.rs
│   │   ├── saver.rs
│   │   ├── weight_ref.rs
│   │   ├── safetensors.rs
│   │   └── external_data.rs
│   └── Cargo.toml
├── onnx-schema/                  # Op schema registry (YAML + codegen)
│   ├── schemas/
│   │   ├── standard/             # One YAML per op
│   │   ├── contrib/
│   │   └── training/
│   ├── build.rs                  # YAML → Rust codegen
│   ├── src/
│   │   ├── generated/            # codegen output
│   │   ├── registry.rs
│   │   └── custom.rs
│   └── Cargo.toml
├── onnx-checker/                 # Validation / checker
│   ├── src/
│   │   ├── rules/                # Built-in validation rules
│   │   ├── checker.rs
│   │   └── result.rs
│   └── Cargo.toml
├── onnx-text/                    # Textual representation (.onnxtxt)
│   ├── src/
│   │   ├── parser.rs
│   │   ├── printer.rs
│   │   └── format.rs
│   └── Cargo.toml
├── onnx-json/                    # JSON / TextProto support
│   └── ...
├── onnx-version-converter/       # Version conversion
│   ├── src/
│   │   ├── adapters/             # Per-op version adapters
│   │   ├── converter.rs
│   │   └── chain.rs
│   └── Cargo.toml
├── onnx-std/                      # Umbrella crate (re-exports everything)
│   ├── src/lib.rs
│   └── Cargo.toml
├── onnx-std-python/               # Python bindings (PyO3)
│   ├── src/lib.rs
│   └── pyproject.toml
└── onnx-cli/                     # CLI tool
    ├── src/main.rs               # onnx check/convert/print/info/diff
    └── Cargo.toml
```

---

## 14. Relationship to nxrt

```
                   ┌───────────────────────┐
                   │       onnx-std         │
                   │  (standard library)   │
                   │                       │
                   │  load/save/check/     │
                   │  convert/print        │
                   └───────────┬───────────┘
                               │
                       depends on (IR)
                               │
                   ┌───────────▼───────────┐
                   │       onnx-ir         │
                   │  (shared IR crate)    │
                   │                       │
                   │  Graph/Node/Value     │
                   └───────────┬───────────┘
                               │
                       depends on (IR)
                               │
                   ┌───────────▼───────────┐
                   │        nxrt           │
                   │  (inference runtime)  │
                   │                       │
                   │  execute/optimize/    │
                   │  schedule/serve       │
                   └───────────────────────┘
```

- `onnx-ir` is the shared dependency — both onnx-std and nxrt use the same IR types
- nxrt's loader can delegate to `onnx-proto` for parsing
- nxrt's shape inference IS `nxrt-shape-inference`, which onnx-std wraps
- nxrt adds runtime-specific layers (layout, device, memory) on top of the shared IR
- onnx-std never depends on nxrt; nxrt may optionally depend on onnx-std components

---

## 15. Phased Roadmap

### Phase 1: Core I/O + IR (Foundation)

- [ ] `onnx-proto`: prost codegen from onnx.proto3
- [ ] `onnx-proto`: ModelLoader with mmap + external data support
- [ ] `onnx-proto`: Safetensors weight backend
- [ ] `onnx-proto`: ModelSaver with WeightStrategy
- [ ] `onnx-ir`: Factor out shared IR from `nxrt-ir` (or decide to keep one crate)
- [ ] `onnx-std`: Umbrella crate, `onnx_std::load()` / `onnx_std::save()`
- [ ] Basic round-trip test: load .onnx → save .onnx → binary identical

### Phase 2: Schema + Checker

- [ ] `onnx-schema`: Bootstrap YAML from `onnx.defs` (Python export script)
- [ ] `onnx-schema`: codegen pipeline (build.rs)
- [ ] `onnx-schema`: OpRegistry with lookup
- [ ] `onnx-checker`: Core structural rules
- [ ] `onnx-checker`: Op-level validation (driven by schema)
- [ ] `onnx-checker`: Custom rule registration
- [ ] Pass: `onnx.checker.check_model()` equivalent on test suite

### Phase 3: Text Format + JSON

- [ ] `onnx-text`: Printer (Model → .onnxtxt)
- [ ] `onnx-text`: Parser (.onnxtxt → Model)
- [ ] `onnx-text`: Round-trip tests
- [ ] `onnx-json`: JSON serialization
- [x] `onnx-std::textproto`: protobuf TextFormat support
- [ ] `onnx-cli`: `onnx check`, `onnx print`, `onnx info` commands

### Phase 4: Version Converter + Polish

- [x] `onnx-version-converter`: Framework + adapter registration
- [x] `onnx-version-converter`: Initial core adapter (Reshape v5/v13 → v14) + schema-compatible bumps
- [x] Custom op registration API
- [ ] Shape inference integration (wrap `nxrt-shape-inference`)
- [ ] `onnx-std-python`: PyO3 bindings
- [ ] `onnx-cli`: `onnx convert`, `onnx diff` commands
- [ ] Benchmark: load time vs Python `onnx.load()` on large models
- [ ] crates.io publish

---

## 16. Open Questions

1. **Repo location:** Separate repo (`onnx-std/onnx-std`) or inside `nxrt`? Separate
   is cleaner (it's a standard library, not a runtime), but mono-repo is easier during
   early development.

2. **`onnx-ir` ownership:** Does `onnx-std` own the IR crate, or does `nxrt`? Or is it a
   standalone crate both depend on? Affects publish order and semver coordination.

3. **YAML schema maintenance:** Who keeps YAML files in sync with upstream ONNX spec
   releases? Automated CI job that diffs `onnx.defs` against YAML and flags drift?

4. **Compatibility with `onnx` Python package:** Can `onnx-std-python` load models saved
   by `onnx` and vice versa? What's the protobuf wire compatibility story?

5. **ONNX spec conformance tests:** Does ONNX have an official checker test suite? If so,
   run it against `onnx-checker` for compliance.

6. **Training info support:** How much training-specific ONNX spec to support? Training
   graphs, gradient ops, etc. Out of scope for v1?

7. **Text format standardization:** Should .onnxtxt be proposed as an ONNX standard
   format? Or keep it as an onnx-std extension?

8. **Performance target:** What's the target for `onnx_std.load()` on a 70B model? Current
   Python `onnx.load()` takes 30-60s and peaks at 2x model size in memory. Target: <5s,
   constant memory (mmap).
