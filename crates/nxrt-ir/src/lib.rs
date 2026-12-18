//! # `nxrt-ir`
//!
//! The Graph intermediate representation (IR) for the ORT 2.0 runtime.
//!
//! This crate is the **stable contract** that every downstream runtime crate
//! (`nxrt-loader`, `nxrt-ep-api`, `nxrt-session`, …)
//! builds against. It is intentionally pure, safe Rust with no FFI and no
//! device dependencies so it compiles standalone on any target.
//!
//! It is a Rust port of the design captured in `docs/architecture/ORT2.md` §3 (Graph IR),
//! §5 (Striding & Layout) and §11 (Dynamic Shape), itself inspired by the
//! Python [`onnx-ir`](https://github.com/onnx/ir-py) package.
//!
//! ## What lives here
//!
//! | Concept | Type |
//! |---------|------|
//! | Element type | [`DataType`] |
//! | Symbolic / static shapes | [`Shape`], [`Dim`], [`SymbolConstraints`] |
//! | Physical strided layout | [`TensorLayout`], [`MemoryFormat`] |
//! | Canonical Einsum planning | [`EinsumPlan`], [`EinsumShapePlan`], [`EinsumPlanningClassification`] |
//! | Device placement | [`DeviceType`], [`DeviceId`] |
//! | Graph values (SSA edges) | [`Value`], [`ValueId`] |
//! | Graph operations | [`Node`], [`NodeId`], [`Attribute`] |
//! | Constant / weight storage | [`TensorData`], [`SparseTensorData`], [`WeightRef`] |
//! | The graph itself | [`Graph`] |
//! | Shared ONNX protobuf schema | [`onnx`], [`ONNX_FILE_DESCRIPTOR_SET`] |
//! | Errors | [`IrError`], [`GraphError`] |
//!
//! ## Design guarantees
//!
//! * **SSA-like:** every [`Value`] has at most one producer [`Node`]; node
//!   outputs are unique.
//! * **First-class layout & device:** every value carries a [`TensorLayout`]
//!   and an optional [`DeviceId`], unlike upstream ONNX / `onnx-ir`.
//! * **Mutable during optimization:** the [`Graph`] mutation API keeps
//!   producer/consumer edges consistent so optimization passes can rewrite it,
//!   then it is shared immutably via `Arc` once frozen.
//!
//! Per-op graph shape inference remains in `nxrt-shape-inference`.
//! Shared semantic contracts needed by both inference and execution providers,
//! such as [`EinsumPlan`] and [`EinsumShapePlan`], live here so every consumer
//! validates and classifies an operator exactly once. The `Graph` operations that are cheap and
//! foundational (topological ordering, validation, edge rewiring, broadcasting,
//! stride arithmetic) are likewise fully implemented and unit-tested.

#![forbid(unsafe_code)]

pub mod affine_gather;
pub mod ai_ggml;
mod arena;
pub mod attention_vjp;
pub mod causal_conv_with_state;
pub mod conv;
pub mod deform_conv;
pub mod dequantize_packed;
pub mod dequantize_packed_gather;
mod device;
pub mod dft;
mod domain;
pub mod dropout;
mod dtype;
mod einsum;
mod error;
pub mod eye_like;
pub mod gemm;
pub mod gguf_functions;
mod graph;
mod graph_extraction;
pub mod graph_io;
pub mod graph_rewrite;
mod graph_view;
pub mod image_decoder;
pub mod index_provenance;
pub mod int16_quantization;
mod layout;
pub mod linalg_ops;
pub mod linear_attention;
pub mod linear_classifier;
pub mod linear_regressor;
pub mod lp_pool;
pub mod matmul;
pub mod matrix_ops;
pub mod max_roi_pool;
pub mod max_unpool;
pub mod modulo;
pub mod moe;
mod node;
pub mod onnax;
mod onnax_attention_pullback;
pub mod onnx;
pub mod opset26;
pub mod packed_arithmetic;
pub mod packed_integer;
pub mod packed_matmul;
pub mod packed_routed;
pub mod packed_ssm;
pub mod pad;
pub mod parameter_overlay;
pub mod pattern;
pub mod pooling;
pub mod qlinear_matmul;
pub mod quantized_grouped;
pub mod quantized_matmul;
pub mod range;
pub mod roi_align;
pub mod routed_moe;
pub mod sample_logits;
pub mod scatter;
pub mod space_depth;
pub mod split;
pub mod standard_math;
pub mod storage_attention;
pub mod svm_classifier;
pub mod svm_regressor;
pub mod topk;
pub mod trig;
pub mod weight_layout;

/// Descriptor for the same vendored schema that defines [`onnx`].
pub const ONNX_FILE_DESCRIPTOR_SET: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/onnx_descriptor.bin"));
mod scan_inline;
mod shape;
pub mod shape_transform;
pub mod squeeze;
mod tensor;
pub mod transpose;
mod value;

pub use arena::{Arena, ArenaKey};
pub use device::{DeviceId, DeviceType};
pub use domain::{AI_ONNX_DOMAIN, is_default_domain, normalize_domain};
pub use dtype::DataType;
pub use einsum::{
    EinsumAxis, EinsumAxisRef, EinsumBinaryContractionPlan, EinsumBinaryLowering,
    EinsumClassification, EinsumConcreteContractionTreeCandidate,
    EinsumConcreteContractionTreePlan, EinsumConcreteGemmGeometry, EinsumConcretePlanError,
    EinsumContractionCost, EinsumContractionPlan, EinsumContractionTreeCandidate,
    EinsumContractionTreeCandidateId, EinsumContractionTreeCandidatePlan,
    EinsumContractionTreeCandidateUnsupportedReason, EinsumContractionTreePlan,
    EinsumContractionTreeStep, EinsumCostBound, EinsumCostMetric, EinsumDimension,
    EinsumDimensionRule, EinsumDimensionValue, EinsumEquationSide, EinsumExecutionSelection,
    EinsumGemmGeometry, EinsumGenericNativePlan, EinsumIndexProgram, EinsumInput,
    EinsumIntegerOverflowSemantics, EinsumLabel, EinsumLogicalAxis, EinsumOperandAxis,
    EinsumOperandIndexProgram, EinsumOperandPlan, EinsumOpsetPlanError, EinsumOverflowTarget,
    EinsumPermutationPlan, EinsumPlan, EinsumPlanError, EinsumPlanErrorKind, EinsumPlannerBudget,
    EinsumPlannerFallbackReason, EinsumPlannerQuality, EinsumPlannerUsage,
    EinsumPlanningClassification, EinsumPrecisionPolicy, EinsumReductionPlan, EinsumResolveError,
    EinsumResolvedContractionCost, EinsumSchema, EinsumSchemaError, EinsumSemanticPlan,
    EinsumShapePlan, EinsumSupportedContractionTreeCandidate, EinsumTemporaryStoragePolicy,
    EinsumTemporaryValuePlan, EinsumUnaryReductionPlan, EinsumUnsupportedReason, EinsumValueId,
};
pub use error::{GraphError, IrError, Result};
pub use graph::{Graph, GraphAttribute, ModelFunction, ModelFunctionKey, function_has_local_calls};
pub use graph_view::{ConsumerUse, FrozenGraph, GraphView, GraphViewCache, NodeIndex, ValueIndex};
pub use layout::{
    ContiguousStridePlan, MemoryFormat, TensorLayout, ViewElementRange, ViewElementRangeError,
    broadcast_shapes, compute_contiguous_strides, is_contiguous, is_dense,
};
pub use node::{Attribute, Node, NodeId, NodeMut, RUNTIME_DOMAIN};
pub use scan_inline::inline_single_trip_scan_bodies;
pub use shape::{
    Dim, Shape, SymbolConstraints, SymbolId, as_static_shape, is_fully_static, static_shape,
    try_resolve_axis,
};
pub use tensor::{
    ExternalMmapRegion, FromLeBytes, RawBytesError, SparseTensorData, TensorByteStorage,
    TensorBytes, TensorData, TypeProto, WeightRef, checked_expected_bytes, checked_numel,
    read_scalar_le, read_vec_le,
};
pub use value::{Consumers, Usage, Value, ValueId, ValueMut};
