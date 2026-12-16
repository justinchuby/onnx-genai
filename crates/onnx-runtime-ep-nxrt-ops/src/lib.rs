//! Shared EP-level registration for common private `pkg.nxrt._private` operators
//! and EP-side lowering of verified portable `pkg.gguf` model-local functions.
//!
//! # Architectural Boundary
//!
//! `pkg.nxrt._private` operators are strictly private to native execution
//! providers (`onnx-runtime-ep-cpu`, `onnx-runtime-ep-cuda`,
//! `onnx-runtime-ep-drift-plugin`, etc.). Core runtime crates
//! (`onnx-runtime-ir`, `onnx-runtime-loader`, `onnx-runtime-shape-inference`,
//! `onnx-runtime-session`) and model translators (`onnx-genai-mobius`) keep
//! graphs in portable ONNX / `pkg.gguf` / `ai.ggml` form and never depend on
//! this crate.
//!
//! Native EPs depend on `onnx-runtime-ep-nxrt-ops` to share:
//! 1. Canonical private `pkg.nxrt._private` operator descriptors and
//!    [`onnx_runtime_ep_api::OpRegistry`] registration helpers ([`ops`]).
//! 2. Specialization of verified `pkg.gguf` model-local function calls into
//!    private EP dispatch nodes at claim/compile time ([`gguf`]).

#![forbid(unsafe_code)]

pub mod ops {
    //! Canonical registry descriptors and registration helpers for common
    //! private `pkg.nxrt._private` operators shared across native EPs.

    use onnx_runtime_ep_api::{KernelFactory, OpKey, OpRegistry, WorkspacePlanning};
    use onnx_runtime_ir::{DataType, RUNTIME_DOMAIN};

    /// Private runtime/EP operator domain (`"pkg.nxrt._private"`).
    pub const DOMAIN: &str = RUNTIME_DOMAIN;
    /// Default opset version for private `pkg.nxrt._private` operators.
    pub const VERSION: u64 = 1;

    /// Floating-point compute dtypes admitted by packed/half GGUF private ops.
    pub const FLOAT_COMPUTE_DTYPES: &[DataType] =
        &[DataType::Float32, DataType::Float16, DataType::BFloat16];

    /// Input-slot dtype constraints for `PackedMatMul(X, W_packed)`.
    pub const PACKED_MATMUL_INPUT_DTYPES: &[(usize, &[DataType])] =
        &[(0, FLOAT_COMPUTE_DTYPES), (1, &[DataType::Uint8])];

    /// Input-slot dtype constraints for `HalfWeightMatMul(X, W_half)`.
    pub const HALF_MATMUL_INPUT_DTYPES: &[(usize, &[DataType])] = &[
        (0, FLOAT_COMPUTE_DTYPES),
        (1, &[DataType::Float16, DataType::BFloat16]),
    ];

    /// Output-slot dtype constraints for `PackedMatMul` / `HalfWeightMatMul`.
    pub const PACKED_MATMUL_OUTPUT_DTYPES: &[(usize, &[DataType])] = &[(0, FLOAT_COMPUTE_DTYPES)];

    /// Admitted tensor dtypes for `PackedMatMul`.
    pub const PACKED_MATMUL_ADMITTED_DTYPES: &[DataType] = &[
        DataType::Float32,
        DataType::Float16,
        DataType::BFloat16,
        DataType::Uint8,
    ];

    /// Admitted tensor dtypes for packed grouped/MoE private operators.
    pub const PACKED_GROUPED_ADMITTED_DTYPES: &[DataType] = &[
        DataType::Float32,
        DataType::Float16,
        DataType::BFloat16,
        DataType::Uint8,
        DataType::Int32,
        DataType::Int64,
    ];

    /// Input-slot dtype constraints for `DequantizePackedGather(W_packed, indices)`.
    pub const DEQUANTIZE_PACKED_GATHER_INPUT_DTYPES: &[(usize, &[DataType])] = &[
        (0, &[DataType::Uint8]),
        (1, &[DataType::Int32, DataType::Int64]),
    ];

    /// Output-slot dtype constraints for `DequantizePackedGather`.
    pub const DEQUANTIZE_PACKED_GATHER_OUTPUT_DTYPES: &[(usize, &[DataType])] = &[(
        0,
        &[
            DataType::Float32,
            DataType::Float16,
            DataType::BFloat16,
            DataType::Float64,
        ],
    )];

    /// Admitted tensor dtypes for `DequantizePackedGather`.
    pub const DEQUANTIZE_PACKED_GATHER_ADMITTED_DTYPES: &[DataType] = &[
        DataType::Uint8,
        DataType::Int32,
        DataType::Int64,
        DataType::Float32,
        DataType::Float16,
        DataType::BFloat16,
        DataType::Float64,
    ];

    /// Common private `pkg.nxrt._private` operators shared across native EPs.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum PrivateOp {
        PackedMatMul,
        HalfWeightMatMul,
        ParallelPackedMatMul,
        PackedGroupedMatMul,
        PackedGroupedSwiGLU,
        PackedExpertMlp,
        DequantizePackedGather,
    }

    impl PrivateOp {
        /// Every common private `pkg.nxrt._private` operator in deterministic order.
        pub const ALL: &'static [Self] = &[
            Self::PackedMatMul,
            Self::HalfWeightMatMul,
            Self::ParallelPackedMatMul,
            Self::PackedGroupedMatMul,
            Self::PackedGroupedSwiGLU,
            Self::PackedExpertMlp,
            Self::DequantizePackedGather,
        ];

        /// Canonical operator name inside `pkg.nxrt._private`.
        pub const fn op_type(self) -> &'static str {
            match self {
                Self::PackedMatMul => onnx_runtime_ir::packed_matmul::OP,
                Self::HalfWeightMatMul => onnx_runtime_ir::packed_matmul::HALF_OP,
                Self::ParallelPackedMatMul => onnx_runtime_ir::packed_matmul::PARALLEL_OP,
                Self::PackedGroupedMatMul => onnx_runtime_ir::quantized_grouped::PACKED_OP,
                Self::PackedGroupedSwiGLU => onnx_runtime_ir::quantized_grouped::PACKED_SWIGLU_OP,
                Self::PackedExpertMlp => onnx_runtime_ir::quantized_grouped::PACKED_EXPERT_MLP_OP,
                Self::DequantizePackedGather => onnx_runtime_ir::dequantize_packed_gather::OP,
            }
        }

        /// Canonical operator domain (`"pkg.nxrt._private"`).
        pub const fn domain(self) -> &'static str {
            DOMAIN
        }

        /// Canonical opset version (`1`).
        pub const fn version(self) -> u64 {
            VERSION
        }

        /// Build the [`OpKey`] used to register this private op in an [`OpRegistry`].
        pub fn op_key(self) -> OpKey {
            OpKey::new(self.op_type(), DOMAIN, VERSION)
        }

        /// Identify a common private operator from `(op_type, domain)`.
        pub fn from_op(op_type: &str, domain: &str) -> Option<Self> {
            if domain != DOMAIN {
                return None;
            }
            Self::ALL.iter().copied().find(|op| op.op_type() == op_type)
        }

        /// Per-input-slot dtype constraints for registry capability advertising.
        pub const fn input_dtypes(self) -> &'static [(usize, &'static [DataType])] {
            match self {
                Self::PackedMatMul | Self::ParallelPackedMatMul => PACKED_MATMUL_INPUT_DTYPES,
                Self::HalfWeightMatMul => HALF_MATMUL_INPUT_DTYPES,
                Self::PackedGroupedMatMul => {
                    onnx_runtime_ir::quantized_grouped::PACKED_INPUT_DTYPES
                }
                Self::PackedGroupedSwiGLU => {
                    onnx_runtime_ir::quantized_grouped::PACKED_SWIGLU_INPUT_DTYPES
                }
                Self::PackedExpertMlp => {
                    onnx_runtime_ir::quantized_grouped::PACKED_EXPERT_MLP_INPUT_DTYPES
                }
                Self::DequantizePackedGather => DEQUANTIZE_PACKED_GATHER_INPUT_DTYPES,
            }
        }

        /// Per-output-slot dtype constraints for registry capability advertising.
        pub const fn output_dtypes(self) -> &'static [(usize, &'static [DataType])] {
            match self {
                Self::PackedMatMul | Self::HalfWeightMatMul | Self::ParallelPackedMatMul => {
                    PACKED_MATMUL_OUTPUT_DTYPES
                }
                Self::PackedGroupedMatMul | Self::PackedGroupedSwiGLU | Self::PackedExpertMlp => {
                    onnx_runtime_ir::quantized_grouped::OUTPUT_DTYPES
                }
                Self::DequantizePackedGather => DEQUANTIZE_PACKED_GATHER_OUTPUT_DTYPES,
            }
        }

        /// Broad admitted dtype set for registry capability advertising.
        pub const fn admitted_dtypes(self) -> &'static [DataType] {
            match self {
                Self::PackedMatMul | Self::ParallelPackedMatMul => PACKED_MATMUL_ADMITTED_DTYPES,
                Self::HalfWeightMatMul => FLOAT_COMPUTE_DTYPES,
                Self::PackedGroupedMatMul | Self::PackedGroupedSwiGLU | Self::PackedExpertMlp => {
                    PACKED_GROUPED_ADMITTED_DTYPES
                }
                Self::DequantizePackedGather => DEQUANTIZE_PACKED_GATHER_ADMITTED_DTYPES,
            }
        }
    }

    /// Register a common private `pkg.nxrt._private` operator on `registry`.
    pub fn register_private_op(
        registry: &mut OpRegistry,
        op: PrivateOp,
        planning: WorkspacePlanning,
        factory: Box<dyn KernelFactory>,
    ) {
        registry.register(op.op_key(), planning, factory);
    }

    /// Register a common private `pkg.nxrt._private` operator as native-only so
    /// it is never advertised through an external ORT kernel-registry ABI.
    pub fn register_private_op_native_only(
        registry: &mut OpRegistry,
        op: PrivateOp,
        planning: WorkspacePlanning,
        factory: Box<dyn KernelFactory>,
    ) {
        registry.register_native_only(op.op_key(), planning, factory);
    }
}

pub mod gguf {
    //! EP-level lowering from verified portable `pkg.gguf` model-local function
    //! calls into private `pkg.nxrt._private` (or standard `DequantizePacked`)
    //! dispatch nodes.

    use onnx_runtime_ir::{
        Attribute, DataType, Node, RUNTIME_DOMAIN,
        gguf_functions::{self, VerifiedGgufOp},
        onnx::FunctionProto,
    };

    /// Lower an already-parsed [`VerifiedGgufOp`] into an EP-private dispatch node
    /// (or standard `DequantizePacked` for full-tensor dequantization).
    pub fn specialize_op(node: &Node, spec: VerifiedGgufOp) -> Node {
        let mut lowered = node.clone();
        lowered.overload.clear();
        match spec {
            VerifiedGgufOp::PackedMulMat(cfg) => {
                lowered.set_domain(RUNTIME_DOMAIN);
                lowered.op_type = onnx_runtime_ir::packed_matmul::OP.into();
                lowered.version = Some(1);
                lowered
                    .attributes
                    .insert("format".into(), Attribute::String(cfg.format.name().into()));
                lowered
                    .attributes
                    .insert("shape".into(), Attribute::Ints(vec![cfg.width, cfg.depth]));
                if cfg.output_dtype != DataType::Float32 {
                    lowered.attributes.insert(
                        "output_dtype".into(),
                        Attribute::Int(i64::from(cfg.output_dtype.to_onnx())),
                    );
                }
            }
            VerifiedGgufOp::HalfMulMat(cfg) => {
                lowered.set_domain(RUNTIME_DOMAIN);
                lowered.op_type = onnx_runtime_ir::packed_matmul::HALF_OP.into();
                lowered.version = Some(1);
                lowered
                    .attributes
                    .insert("shape".into(), Attribute::Ints(vec![cfg.width, cfg.depth]));
                lowered.attributes.insert(
                    "weight_dtype".into(),
                    Attribute::Int(i64::from(cfg.weight_dtype.to_onnx())),
                );
                if cfg.output_dtype != DataType::Float32 {
                    lowered.attributes.insert(
                        "output_dtype".into(),
                        Attribute::Int(i64::from(cfg.output_dtype.to_onnx())),
                    );
                }
            }
            VerifiedGgufOp::PackedExpertMlp {
                config,
                output_dtype,
                ..
            } => {
                lowered.set_domain(RUNTIME_DOMAIN);
                lowered.op_type = onnx_runtime_ir::quantized_grouped::PACKED_EXPERT_MLP_OP.into();
                lowered.version = Some(1);
                for (name, format) in ["format", "up_format", "down_format"]
                    .into_iter()
                    .zip(config.formats)
                {
                    lowered
                        .attributes
                        .insert(name.into(), Attribute::String(format.name().into()));
                }
                lowered.attributes.extend([
                    (
                        "shape".into(),
                        Attribute::Ints(vec![config.experts, config.hidden, config.depth]),
                    ),
                    (
                        "down_shape".into(),
                        Attribute::Ints(vec![config.experts, config.width, config.hidden]),
                    ),
                    (
                        "mixture_selections".into(),
                        Attribute::Int(config.selections),
                    ),
                    (
                        onnx_runtime_ir::quantized_grouped::SKIP_MINUS_ONE.into(),
                        Attribute::Int(1),
                    ),
                ]);
                if output_dtype != DataType::Float32 {
                    lowered.attributes.insert(
                        "output_dtype".into(),
                        Attribute::Int(i64::from(output_dtype.to_onnx())),
                    );
                }
            }
            VerifiedGgufOp::PackedRouted {
                config,
                output_dtype,
                ..
            } => {
                lowered.set_domain(RUNTIME_DOMAIN);
                lowered.op_type = if let Some(up) = config.up {
                    lowered
                        .attributes
                        .insert("up_format".into(), Attribute::String(up.name().into()));
                    onnx_runtime_ir::quantized_grouped::PACKED_SWIGLU_OP
                } else {
                    onnx_runtime_ir::quantized_grouped::PACKED_OP
                }
                .into();
                lowered.version = Some(1);
                lowered.attributes.extend([
                    (
                        "format".into(),
                        Attribute::String(config.gate.name().into()),
                    ),
                    ("shape".into(), Attribute::Ints(config.shape.to_vec())),
                ]);
                if config.skip_minus_one {
                    lowered.attributes.insert(
                        onnx_runtime_ir::quantized_grouped::SKIP_MINUS_ONE.into(),
                        Attribute::Int(1),
                    );
                }
                if output_dtype != DataType::Float32 {
                    lowered.attributes.insert(
                        "output_dtype".into(),
                        Attribute::Int(i64::from(output_dtype.to_onnx())),
                    );
                }
            }
            VerifiedGgufOp::PackedGetRows(cfg) => {
                lowered.set_domain(RUNTIME_DOMAIN);
                lowered.op_type = onnx_runtime_ir::dequantize_packed_gather::OP.into();
                lowered.version = Some(1);
                lowered
                    .attributes
                    .insert("format".into(), Attribute::String(cfg.format.name().into()));
                lowered
                    .attributes
                    .insert("shape".into(), Attribute::Ints(cfg.shape));
                if cfg.output_dtype != DataType::Float32 {
                    lowered.attributes.insert(
                        "output_dtype".into(),
                        Attribute::Int(i64::from(cfg.output_dtype.to_onnx())),
                    );
                }
                if cfg.batch_dims != 0 {
                    lowered
                        .attributes
                        .insert("batch_dims".into(), Attribute::Int(cfg.batch_dims));
                }
            }
            VerifiedGgufOp::PackedDequantize(cfg) => {
                lowered.set_domain("");
                lowered.op_type = "DequantizePacked".into();
                lowered.version = Some(29);
                lowered
                    .attributes
                    .insert("format".into(), Attribute::String(cfg.format.name().into()));
                lowered
                    .attributes
                    .insert("shape".into(), Attribute::Ints(cfg.shape));
                if cfg.output_dtype != DataType::Float32 {
                    lowered.attributes.insert(
                        "output_dtype".into(),
                        Attribute::Int(i64::from(cfg.output_dtype.to_onnx())),
                    );
                }
            }
        }
        lowered
    }

    /// Specialize any verified `pkg.gguf` call node into its EP-private dispatch node.
    pub fn specialize_verified(node: &Node) -> Option<Node> {
        let spec = gguf_functions::parse_verified(node)?;
        Some(specialize_op(node, spec))
    }

    /// Verify `function` directly and specialize `node` without mutating it.
    pub fn specialize_for_function(node: &Node, function: &FunctionProto) -> Option<Node> {
        let spec = gguf_functions::parse_for_function(node, function)?;
        Some(specialize_op(node, spec))
    }

    /// Specialize a verified `pkg.gguf::MulMat` packed call node.
    pub fn specialize_packed_mul_mat(node: &Node) -> Option<Node> {
        match gguf_functions::parse_verified(node)? {
            spec @ VerifiedGgufOp::PackedMulMat(_) => Some(specialize_op(node, spec)),
            _ => None,
        }
    }

    /// Specialize a verified `pkg.gguf::MulMat` half-precision call node.
    pub fn specialize_half_mul_mat(node: &Node) -> Option<Node> {
        match gguf_functions::parse_verified(node)? {
            spec @ VerifiedGgufOp::HalfMulMat(_) => Some(specialize_op(node, spec)),
            _ => None,
        }
    }

    /// Specialize a verified `pkg.gguf::MulMatId` / `MulMatIdSwiGLU` call node.
    pub fn specialize_packed_routed(node: &Node) -> Option<Node> {
        match gguf_functions::parse_verified(node)? {
            spec @ VerifiedGgufOp::PackedRouted { .. } => Some(specialize_op(node, spec)),
            _ => None,
        }
    }

    /// Specialize a verified `pkg.gguf::PackedExpertMlp` call node.
    pub fn specialize_packed_expert_mlp(node: &Node) -> Option<Node> {
        match gguf_functions::parse_verified(node)? {
            spec @ VerifiedGgufOp::PackedExpertMlp { .. } => Some(specialize_op(node, spec)),
            _ => None,
        }
    }

    /// Specialize a verified `pkg.gguf::GetRows` call node.
    pub fn specialize_packed_get_rows(node: &Node) -> Option<Node> {
        match gguf_functions::parse_verified(node)? {
            spec @ VerifiedGgufOp::PackedGetRows(_) => Some(specialize_op(node, spec)),
            _ => None,
        }
    }

    /// Specialize a verified `pkg.gguf::Dequantize` call node.
    pub fn specialize_packed_dequantize(node: &Node) -> Option<Node> {
        match gguf_functions::parse_verified(node)? {
            spec @ VerifiedGgufOp::PackedDequantize(_) => Some(specialize_op(node, spec)),
            _ => None,
        }
    }

    type SpecializedNodePredicate = Box<dyn Fn(&Node, &[DataType]) -> bool + Send + Sync>;

    /// EP-scoped optimization pass that specializes verified `pkg.gguf` model-local
    /// function calls into private `pkg.nxrt._private` (or standard `DequantizePacked`)
    /// nodes *inside* an EP's `custom_passes()` pipeline so downstream EP fusions
    /// (`ParallelPackedMatMulFusion`, `PackedGroupedSwiGluFusion`, `RoutedMoeFusion`)
    /// see the canonical private ops without ever emitting `pkg.nxrt._private`
    /// outside the EP boundary.
    pub struct SpecializeGgufFunctions {
        accepts: SpecializedNodePredicate,
    }

    impl SpecializeGgufFunctions {
        /// Create a pass that specializes every verified `pkg.gguf` call whose
        /// specialized dispatch node satisfies `accepts`.
        pub fn selecting<F>(accepts: F) -> Self
        where
            F: Fn(&Node) -> bool + Send + Sync + 'static,
        {
            Self {
                accepts: Box::new(move |node, _| accepts(node)),
            }
        }

        /// Create a pass that specializes every verified `pkg.gguf` call whose
        /// specialized dispatch node and input dtypes satisfy `accepts`.
        pub fn selecting_with_dtypes<F>(accepts: F) -> Self
        where
            F: Fn(&Node, &[DataType]) -> bool + Send + Sync + 'static,
        {
            Self {
                accepts: Box::new(accepts),
            }
        }
    }

    impl onnx_runtime_ir::graph_rewrite::OptimizationPass for SpecializeGgufFunctions {
        fn name(&self) -> &str {
            "specialize_gguf_functions"
        }

        fn run(
            &self,
            graph: &mut onnx_runtime_ir::Graph,
            _ctx: &onnx_runtime_ir::graph_rewrite::PassContext,
        ) -> onnx_runtime_ir::graph_rewrite::Result<()> {
            let node_ids: Vec<_> = graph.nodes().keys().collect();
            for nid in node_ids {
                let Some(node) = graph.try_node(nid) else {
                    continue;
                };
                if node.domain() != gguf_functions::DOMAIN {
                    continue;
                }
                let Some(specialized) = (if graph.model_functions.is_empty() {
                    specialize_verified(node)
                } else {
                    let key = onnx_runtime_ir::ModelFunctionKey::from_node(node);
                    gguf_functions::verify_model_function_in_catalog(&graph.model_functions, &key)
                        .and_then(|(func, _)| specialize_for_function(node, &func.declaration))
                }) else {
                    continue;
                };
                let input_dtypes: Vec<DataType> = node
                    .inputs()
                    .iter()
                    .map(|opt| {
                        opt.map(|vid| graph.value(vid).dtype())
                            .unwrap_or(DataType::Undefined)
                    })
                    .collect();
                if !(self.accepts)(&specialized, &input_dtypes) {
                    continue;
                }
                let opset = if specialized.is_default_domain() {
                    29
                } else {
                    1
                };
                let domain = specialized.domain().to_string();
                if graph.opset_import(&domain).unwrap_or(0) < opset {
                    graph.set_opset_import(&domain, opset);
                }
                graph.replace_node(nid, specialized);
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU8;

    use onnx_runtime_ep_api::{Kernel, KernelFactory, OpRegistry, WorkspacePlanning};
    use onnx_runtime_ir::{
        Attribute, DataType, Node, NodeId, RUNTIME_DOMAIN, ValueId,
        ai_ggml::{DEQUANTIZE, GET_ROWS, MUL_MAT, MUL_MAT_ID, MUL_MAT_ID_SWIGLU},
        dequantize_packed::Format,
        gguf_functions::{
            self, DOMAIN, HalfMulMat, PACKED_EXPERT_MLP, PackedDequantize, PackedExpertMlp,
            PackedGetRows, PackedRouted,
        },
    };

    use crate::{gguf, ops};

    const COMPUTE_DTYPES: [DataType; 3] =
        [DataType::Float32, DataType::Float16, DataType::BFloat16];
    const DEQUANT_DTYPES: [DataType; 4] = [
        DataType::Float32,
        DataType::Float16,
        DataType::BFloat16,
        DataType::Float64,
    ];

    fn make_call(op_type: &str, overload: &str, inputs: usize, tag: u8) -> Node {
        let mut call = Node::new(
            NodeId(0),
            op_type,
            (0..inputs).map(|i| Some(ValueId(i as u32))).collect(),
            vec![ValueId(inputs as u32)],
        );
        call.set_domain(DOMAIN);
        call.overload = overload.into();
        call.set_verified_function_specialization(NonZeroU8::new(tag));
        call
    }

    struct StubFactory;
    impl KernelFactory for StubFactory {
        fn create(
            &self,
            _node: &Node,
            _input_shapes: &[Vec<usize>],
        ) -> onnx_runtime_ep_api::Result<Box<dyn Kernel>> {
            unreachable!("stub factory")
        }
    }

    #[test]
    fn shared_private_op_registration_populates_registry_consistently() {
        let mut registry = OpRegistry::new();
        for &op in ops::PrivateOp::ALL {
            ops::register_private_op(
                &mut registry,
                op,
                WorkspacePlanning::None,
                Box::new(StubFactory),
            );
            assert!(registry.supports(op.op_type(), ops::DOMAIN, ops::VERSION));
            assert_eq!(ops::PrivateOp::from_op(op.op_type(), ops::DOMAIN), Some(op));
            assert!(!op.input_dtypes().is_empty());
            assert!(!op.output_dtypes().is_empty());
            assert!(!op.admitted_dtypes().is_empty());
        }
        assert_eq!(ops::PrivateOp::from_op("MatMul", ""), None);
    }

    #[test]
    fn ep_level_specialization_covers_all_28_formats_and_valid_dtypes() {
        for &fmt in Format::ALL {
            for act in COMPUTE_DTYPES {
                for out in COMPUTE_DTYPES {
                    let func = gguf_functions::packed_mul_mat_typed(fmt, 64, 256, act, out)
                        .expect("packed_mul_mat_typed should succeed");
                    let tag = gguf_functions::verify_tag(&func).expect("should verify");
                    let call = make_call(MUL_MAT, &func.overload, 2, tag);
                    let lowered = gguf::specialize_verified(&call).expect("should specialize");
                    assert_eq!(lowered.domain(), RUNTIME_DOMAIN);
                    assert_eq!(lowered.op_type, onnx_runtime_ir::packed_matmul::OP);
                    assert_eq!(
                        lowered.attr("format").and_then(Attribute::as_str),
                        Some(fmt.name())
                    );
                    if out == DataType::Float32 {
                        assert!(lowered.attr("output_dtype").is_none());
                    } else {
                        assert_eq!(
                            lowered.attr("output_dtype").and_then(Attribute::as_int),
                            Some(i64::from(out.to_onnx()))
                        );
                    }
                    assert_eq!(
                        gguf::specialize_for_function(&call, &func)
                            .as_ref()
                            .map(|n| &n.op_type),
                        Some(&lowered.op_type)
                    );
                }
            }
        }

        for weight in [DataType::Float16, DataType::BFloat16] {
            for act in COMPUTE_DTYPES {
                for out in COMPUTE_DTYPES {
                    let func = HalfMulMat {
                        weight_dtype: weight,
                        width: 64,
                        depth: 128,
                        activation_dtype: act,
                        output_dtype: out,
                    }
                    .function()
                    .expect("HalfMulMat should build");
                    let tag = gguf_functions::verify_tag(&func).expect("should verify");
                    let call = make_call(MUL_MAT, &func.overload, 2, tag);
                    let lowered = gguf::specialize_half_mul_mat(&call).expect("should specialize");
                    assert_eq!(lowered.domain(), RUNTIME_DOMAIN);
                    assert_eq!(lowered.op_type, onnx_runtime_ir::packed_matmul::HALF_OP);
                    assert_eq!(
                        lowered.attr("weight_dtype").and_then(Attribute::as_int),
                        Some(i64::from(weight.to_onnx()))
                    );
                }
            }
        }

        for act in COMPUTE_DTYPES {
            for out in COMPUTE_DTYPES {
                for skip_minus_one in [true, false] {
                    let routed = PackedRouted {
                        gate: Format::Q4K,
                        up: None,
                        shape: [4, 64, 256],
                        skip_minus_one,
                    }
                    .function_typed(act, out)
                    .unwrap();
                    let tag = gguf_functions::verify_tag(&routed).unwrap();
                    let call = make_call(MUL_MAT_ID, &routed.overload, 3, tag);
                    let lowered = gguf::specialize_packed_routed(&call).unwrap();
                    assert_eq!(lowered.domain(), RUNTIME_DOMAIN);
                    assert_eq!(
                        lowered.op_type,
                        onnx_runtime_ir::quantized_grouped::PACKED_OP
                    );
                    assert_eq!(
                        onnx_runtime_ir::quantized_grouped::skips_negative_one(&lowered),
                        skip_minus_one
                    );

                    let swiglu = PackedRouted {
                        gate: Format::Q4K,
                        up: Some(Format::Q6K),
                        shape: [4, 64, 256],
                        skip_minus_one,
                    }
                    .function_typed(act, out)
                    .unwrap();
                    let tag = gguf_functions::verify_tag(&swiglu).unwrap();
                    let call = make_call(MUL_MAT_ID_SWIGLU, &swiglu.overload, 4, tag);
                    let lowered = gguf::specialize_packed_routed(&call).unwrap();
                    assert_eq!(lowered.domain(), RUNTIME_DOMAIN);
                    assert_eq!(
                        lowered.op_type,
                        onnx_runtime_ir::quantized_grouped::PACKED_SWIGLU_OP
                    );
                    assert_eq!(
                        onnx_runtime_ir::quantized_grouped::skips_negative_one(&lowered),
                        skip_minus_one
                    );
                }

                let mlp = PackedExpertMlp {
                    formats: [Format::Q4K, Format::Q4K, Format::Q6K],
                    experts: 4,
                    hidden: 256,
                    depth: 256,
                    width: 64,
                    selections: 2,
                }
                .function_typed(act, out)
                .unwrap();
                let tag = gguf_functions::verify_tag(&mlp).unwrap();
                let call = make_call(PACKED_EXPERT_MLP, &mlp.overload, 6, tag);
                let lowered = gguf::specialize_packed_expert_mlp(&call).unwrap();
                assert_eq!(lowered.domain(), RUNTIME_DOMAIN);
                assert_eq!(
                    lowered.op_type,
                    onnx_runtime_ir::quantized_grouped::PACKED_EXPERT_MLP_OP
                );
            }
        }

        for out in DEQUANT_DTYPES {
            let get_rows = PackedGetRows {
                format: Format::Q8_0,
                shape: vec![16, 64],
                batch_dims: 0,
                output_dtype: out,
            }
            .function()
            .unwrap();
            let tag = gguf_functions::verify_tag(&get_rows).unwrap();
            let call = make_call(GET_ROWS, &get_rows.overload, 2, tag);
            let lowered = gguf::specialize_packed_get_rows(&call).unwrap();
            assert_eq!(lowered.domain(), RUNTIME_DOMAIN);
            assert_eq!(
                lowered.op_type,
                onnx_runtime_ir::dequantize_packed_gather::OP
            );

            let deq = PackedDequantize {
                format: Format::Q4K,
                shape: vec![8, 256],
                output_dtype: out,
            }
            .function()
            .unwrap();
            let tag = gguf_functions::verify_tag(&deq).unwrap();
            let call = make_call(DEQUANTIZE, &deq.overload, 1, tag);
            let lowered = gguf::specialize_packed_dequantize(&call).unwrap();
            assert!(lowered.domain().is_empty());
            assert_eq!(lowered.op_type, "DequantizePacked");
        }
    }

    #[test]
    fn specialize_gguf_functions_rejects_tampered_body_even_with_stale_tag() {
        use onnx_runtime_ir::graph_rewrite::OptimizationPass;
        let decl = gguf_functions::packed_mul_mat_typed(
            Format::Q8_0,
            2,
            32,
            DataType::Float32,
            DataType::Float32,
        )
        .unwrap();
        let tag = gguf_functions::verify_tag(&decl).unwrap();
        let key = onnx_runtime_ir::ModelFunctionKey::from_function(&decl);

        let mut graph = onnx_runtime_ir::Graph::new();
        let x = graph.create_named_value("x", DataType::Float32, vec![]);
        let w = graph.create_named_value("w", DataType::Uint8, vec![]);
        let y = graph.create_named_value("y", DataType::Float32, vec![]);
        let mut call = Node::new(NodeId(0), MUL_MAT, vec![Some(x), Some(w)], vec![y]);
        call.set_domain(DOMAIN);
        call.overload = decl.overload.clone();
        call.set_verified_function_specialization(NonZeroU8::new(tag));
        let call_id = graph.insert_node(call);
        // Valid declaration, tampered (empty) executable IR body.
        graph.model_functions.insert(
            key,
            onnx_runtime_ir::ModelFunction {
                declaration: decl,
                body: onnx_runtime_ir::Graph::new(),
            },
        );

        let pass = gguf::SpecializeGgufFunctions::selecting(|_| true);
        pass.run(
            &mut graph,
            &onnx_runtime_ir::graph_rewrite::PassContext::default(),
        )
        .unwrap();
        assert_eq!(graph.node(call_id).domain(), DOMAIN);
        assert_eq!(graph.node(call_id).op_type, MUL_MAT);
    }
}
