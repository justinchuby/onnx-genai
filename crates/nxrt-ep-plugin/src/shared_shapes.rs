//! Adapter from concrete plugin inputs to the native symbolic shape registry.

use std::collections::HashMap;
use std::sync::OnceLock;

use nxrt_ep_api::TensorView;
use nxrt_ir::{DataType, Dim, Graph, Node, normalize_domain};
use nxrt_shape_inference::{
    DimExpr, InferenceRegistry, MAX_SHAPE_DATA_ELEMS, MergePolicy, NodeIo, ShapeData,
    SymbolInterner, TypeInfo,
};

/// The deliberately small first set of plugin rules delegated to the native
/// shape registry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SharedNativeShapeRule {
    ConstantOfShape,
    Dft,
    Einsum,
    Expand,
    Tile,
}

impl SharedNativeShapeRule {
    const ALL: [Self; 5] = [
        Self::ConstantOfShape,
        Self::Dft,
        Self::Einsum,
        Self::Expand,
        Self::Tile,
    ];

    /// Every rule currently routed through the shared adapter.
    #[cfg(feature = "testutil")]
    pub(crate) const fn all() -> &'static [Self] {
        &Self::ALL
    }

    /// The ONNX operator name for this rule.
    pub(crate) const fn op_type(self) -> &'static str {
        match self {
            Self::ConstantOfShape => "ConstantOfShape",
            Self::Dft => "DFT",
            Self::Einsum => "Einsum",
            Self::Expand => "Expand",
            Self::Tile => "Tile",
        }
    }

    pub(crate) fn for_node(node: &Node) -> Option<Self> {
        if !node.is_default_domain() {
            return None;
        }
        Self::ALL
            .iter()
            .copied()
            .find(|rule| rule.op_type() == node.op_type)
    }
}

/// Result of asking the native shape registry to resolve one plugin node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum SharedShapeResult {
    /// Every output rank and extent was resolved concretely.
    Resolved(Vec<Vec<usize>>),
    /// The rule left an output unknown or symbolic.
    SymbolicOrUnknown,
    /// The native rule rejected malformed input.
    Rejected(String),
}

/// Infer one node through the native registry using concrete plugin metadata.
///
/// Host-accessible rank-0/rank-1 values are supplied as [`ShapeData`], bounded
/// by [`MAX_SHAPE_DATA_ELEMS`]. Device values are deliberately not read: the
/// native rule remains symbolic and the caller can use its existing
/// Compute-time fallback.
///
/// The plugin graph reader stores ORT's `Node_GetSinceVersion` result in
/// [`Node::version`]. That is the selected kernel schema's `since_version`, not
/// necessarily the model's graph-level opset. This adapter therefore dispatches
/// with that exact local version. If it is absent or invalid, it deliberately
/// uses opset 1 rather than guessing the latest version. Future migrations with
/// version-dependent semantics must account for this contract explicitly.
pub(crate) fn infer_shared_node(node: &Node, inputs: &[TensorView<'_>]) -> SharedShapeResult {
    infer_native_node(node, inputs, |_| true)
}

/// Native rules with no plugin fallback. Only the listed operands are read
/// for shape data; all other operands contribute metadata only.
pub(crate) fn native_shape_operands(node: &Node) -> Option<&'static [usize]> {
    use nxrt_ir::ai_ggml;

    let opset = node.local_opset()?;
    let op = node.op_type.as_str();
    // Lowered ggml geometry comes entirely from metadata, including packed
    // byte extents and indices-only TopK. Reuse its native signature rules
    // before the legacy ONNX dispatch can assign different semantics.
    if node.domain() == nxrt_ir::RUNTIME_DOMAIN
        && opset == ai_ggml::VERSION
        && (ai_ggml::reduction::Reduction::parse(op).is_some()
            || ai_ggml::normalization::Kind::parse(op).is_some()
            || ai_ggml::unary::Kind::parse(op).is_some_and(|kind| !kind.direct())
            || matches!(
                op,
                ai_ggml::PACKED_ADD
                    | ai_ggml::movement::PACKED_CPY
                    | ai_ggml::GET_ROWS_BACK
                    | ai_ggml::REPEAT_BACK
                    | ai_ggml::IM2COL_BACK
                    | ai_ggml::POOL_2D_BACK
                    | ai_ggml::selection::TOP_K
                    | ai_ggml::selection::ARG_SORT
                    | ai_ggml::geometry::UPSCALE
            ))
    {
        return Some(&[]);
    }
    if opset == 1 && nxrt_ir::attention_vjp::AttentionVjp::from_node(node).is_some() {
        return Some(&[]);
    }
    if node.domain() == nxrt_ir::gguf_functions::DOMAIN
        && opset == 1
        && node
            .verified_function_specialization()
            .is_some_and(|tag| nxrt_ir::gguf_functions::is_verified_tag(tag.get()))
    {
        return Some(&[]);
    }
    if node.domain() == "pkg.onnax" && op == "SumToShape" && opset == 1 {
        return Some(&[1]);
    }
    if node.domain() == "ai.onnx.ml" && op == "LabelEncoder" && opset >= 2 {
        return Some(&[]);
    }
    if node.domain() == "com.microsoft"
        && matches!(
            op,
            "CDist"
                | "Inverse"
                | "MultiHeadAttention"
                | "PackedMultiHeadAttention"
                | "PagedAttention"
                | "FusedMatMul"
                | "MatMulBlockQuantizedFp4Weight"
                | "MatMulBlockQuantizedFp8Weight"
                | "MRotaryEmbedding"
                | "GatedAdd"
                | "GatedRMSNorm"
                | "LinearAttentionGate"
                | "LinearAttention"
        )
        && opset == 1
    {
        return Some(&[]);
    }
    if node.domain() == nxrt_ir::linalg_ops::TORCH_ATEN_DOMAIN
        && nxrt_ir::linalg_ops::OPS.contains(&op)
        && opset == nxrt_ir::linalg_ops::OPSET
    {
        return Some(&[]);
    }
    if node.domain() == "ai.onnx.ml"
        && opset >= 1
        && matches!(
            op,
            "ArrayFeatureExtractor"
                | "Binarizer"
                | "FeatureVectorizer"
                | "Imputer"
                | "LinearClassifier"
                | "LinearRegressor"
                | "Normalizer"
                | "OneHotEncoder"
                | "Scaler"
                | "SVMClassifier"
                | "SVMRegressor"
        )
    {
        return Some(&[]);
    }
    if node.is_default_domain() {
        // Constant axes remain metadata-only in the legacy rule. Dynamic axes
        // use the canonical native validator through the host-value adapter.
        if op == "Unsqueeze" && opset >= 13 && node.attr("axes").is_none() {
            return Some(&[1]);
        }
        match (op, opset) {
            ("RandomNormal" | "RandomNormalLike" | "RandomUniform" | "RandomUniformLike", 1..)
            | ("Bernoulli", 15..)
            | ("Multinomial", 7..)
            | ("Det", 11..)
            | ("TfIdfVectorizer", 9..)
            | ("NegativeLogLikelihoodLoss" | "SoftmaxCrossEntropyLoss", 12..)
            | ("RNN", 1)
            | ("RNN" | "GRU" | "LSTM", 7..)
            | ("GridSample", 16..)
            | ("RoiAlign", 10..)
            | ("MaxRoiPool", 1..)
            | ("ReverseSequence" | "ConvInteger" | "QLinearConv", 10..) => return Some(&[]),
            ("MaxUnpool", 9 | 11 | 22) => return Some(&[2]),
            ("AffineGrid", 20..) | ("CenterCropPad", 18..) | ("OneHot", 11..) => return Some(&[1]),
            ("Resize", 10) => return Some(&[1]),
            ("Upsample", 1..=8) => return Some(&[]),
            ("Upsample", 9) => return Some(&[1]),
            ("Resize", 11..) => return Some(&[2, 3]),
            ("Col2Im", 18..) => return Some(&[1, 2]),
            ("STFT", 17..) => return Some(&[1, 3]),
            ("MelWeightMatrix", 17..) => return Some(&[0, 1]),
            ("Range", 11..) => return Some(&[0, 1, 2]),
            ("Size", 1..) | ("Dropout", 13..) => return Some(&[]),
            _ => {}
        }
        if (op == "DeformConv" && opset >= 19)
            || (opset >= 26 && matches!(op, "BitCast" | "CumProd"))
        {
            return Some(&[]);
        }
        if matches!(
            (op, opset),
            ("CausalConvWithState", 27..=28) | ("LinearAttention", 27..=29)
        ) {
            return Some(&[]);
        }
        if nxrt_ir::standard_math::OPS
            .iter()
            .any(|&(name, since)| name == op && opset >= since)
        {
            return Some(&[]);
        }
        if opset >= 29 && nxrt_ir::packed_routed::OPS.contains(&op) {
            return Some(if op == "Unpack" { &[1] } else { &[] });
        }
    } else if (node.domain() == "com.microsoft"
        && matches!(
            op,
            "GatherBlockQuantized"
                | nxrt_ir::packed_ssm::VARLEN_CONV
                | nxrt_ir::packed_ssm::GATED_DELTA
        )
        && opset >= 1)
        || (node.domain() == nxrt_ir::RUNTIME_DOMAIN
            && matches!(
                op,
                "BlockQuantizedMatMul"
                    | "BlockQuantizedMultiMatMul"
                    | "BlockQuantizedSwiGLU"
                    | "BlockQuantizedShortConv"
                    | "GatedCausalConvWithState"
                    | nxrt_ir::storage_attention::OP
                    | "BlockQuantizedMoE"
                    | nxrt_ir::affine_gather::OP
                    | nxrt_ir::quantized_grouped::OP
                    | nxrt_ir::dequantize_packed_gather::OP
                    | nxrt_ir::quantized_grouped::PACKED_OP
                    | nxrt_ir::quantized_grouped::PACKED_SWIGLU_OP
                    | nxrt_ir::quantized_grouped::PACKED_EXPERT_MLP_OP
                    | nxrt_ir::packed_matmul::OP
                    | nxrt_ir::packed_matmul::HALF_OP
                    | nxrt_ir::packed_matmul::PARALLEL_OP
                    | nxrt_ir::linear_attention::READOUT_OP
                    | nxrt_ir::routed_moe::OP
                    | nxrt_ir::routed_moe::softmax_first::OP
            ))
    {
        return Some(&[]);
    }
    None
}

pub(crate) fn infer_native_node(
    node: &Node,
    inputs: &[TensorView<'_>],
    read_operand: impl Fn(usize) -> bool,
) -> SharedShapeResult {
    let input_ios = match inputs
        .iter()
        .enumerate()
        .map(|(i, input)| node_io(input, read_operand(i)))
        .collect::<Result<Vec<_>, _>>()
    {
        Ok(inputs) => inputs,
        Err(reason) => return SharedShapeResult::Rejected(reason),
    };
    let opset = node.local_opset().unwrap_or(1);
    let mut imports = HashMap::new();
    imports.insert(normalize_domain(node.domain()).to_string(), opset);
    let mut interner = SymbolInterner::new(0x8000_0000);

    let outputs = match registry().infer_node(
        node,
        &imports,
        input_ios,
        MergePolicy::Permissive,
        &mut interner,
    ) {
        Ok(outputs) => outputs,
        Err(error) => return SharedShapeResult::Rejected(error.to_string()),
    };

    let Some(shapes) = outputs
        .iter()
        .map(|output| {
            output
                .type_info
                .as_ref()?
                .shape
                .iter()
                .map(|dim| dim.as_const().and_then(|n| usize::try_from(n).ok()))
                .collect::<Option<Vec<_>>>()
        })
        .collect::<Option<Vec<_>>>()
    else {
        return SharedShapeResult::SymbolicOrUnknown;
    };

    if shapes.is_empty() {
        SharedShapeResult::SymbolicOrUnknown
    } else {
        SharedShapeResult::Resolved(shapes)
    }
}

fn registry() -> &'static InferenceRegistry {
    static REGISTRY: OnceLock<InferenceRegistry> = OnceLock::new();
    REGISTRY.get_or_init(InferenceRegistry::default_registry)
}

pub(crate) fn infer_node_output_dtypes(
    graph: &Graph,
    node: &Node,
) -> Result<Vec<Option<DataType>>, String> {
    let mut max_symbol = 0x8000_0000_u32.saturating_sub(1);
    let inputs = node
        .inputs()
        .iter()
        .map(|input| {
            let Some(value_id) = input else {
                return Ok(NodeIo::default());
            };
            let value = graph
                .values()
                .get(*value_id)
                .ok_or_else(|| format!("input value {value_id:?} is missing from the graph; reconnect the input to a live value before compiling"))?;
            let Some(dtype) = value.tensor_dtype() else {
                return Ok(NodeIo::default());
            };
            let Some(shape) = value.tensor_shape() else {
                return Ok(NodeIo::unranked_tensor(dtype));
            };
            let shape = shape
                .iter()
                .map(|dim| match dim {
                    Dim::Static(extent) => i64::try_from(*extent)
                        .map(DimExpr::constant)
                        .map_err(|_| format!("input extent {extent} exceeds i64::MAX; reduce the dimension before compiling")),
                    Dim::Symbolic(symbol) => {
                        max_symbol = max_symbol.max(symbol.0);
                        Ok(DimExpr::symbol(*symbol))
                    }
                })
                .collect::<Result<Vec<_>, _>>()?;
            Ok(NodeIo::typed(TypeInfo::new(dtype, shape)))
        })
        .collect::<Result<Vec<_>, String>>()?;
    let next_symbol = max_symbol.checked_add(1).ok_or_else(|| "input symbolic dimension IDs exhaust u32; re-intern dimensions before inferring absent output types".to_string())?;
    let mut interner = SymbolInterner::new(next_symbol);
    let outputs = registry()
        .infer_node(
            node,
            graph.opset_imports(),
            inputs,
            MergePolicy::Permissive,
            &mut interner,
        )
        .map_err(|error| error.to_string())?;
    Ok(outputs
        .iter()
        .map(|output| {
            output
                .tensor_dtype()
                .filter(|&dtype| dtype != DataType::Undefined)
        })
        .collect())
}

fn node_io(input: &TensorView<'_>, read_operand: bool) -> Result<NodeIo, String> {
    if input.is_absent() {
        return Ok(NodeIo::default());
    }
    let shape = input
        .shape
        .iter()
        .map(|&extent| {
            i64::try_from(extent).map(DimExpr::constant).map_err(|_| {
                format!(
                    "input extent {extent} exceeds i64::MAX; reduce the dimension before compiling"
                )
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let type_info = TypeInfo::new(input.dtype, shape);
    Ok(NodeIo {
        type_info: Some(type_info),
        shape_data: read_operand.then(|| tensor_shape_data(input)).flatten(),
        value_type: None,
    })
}

fn tensor_shape_data(input: &TensorView<'_>) -> Option<ShapeData> {
    if !input.device.is_host_accessible() || input.shape.len() > 1 {
        return None;
    }
    let numel = input.shape.first().copied().unwrap_or(1);
    if numel > MAX_SHAPE_DATA_ELEMS {
        return None;
    }
    let element_size = input.dtype.byte_size();
    if element_size == 0 || (numel != 0 && input.data.is_null()) {
        return None;
    }

    let mut bytes = Vec::with_capacity(numel.checked_mul(element_size)?);
    let stride = isize::try_from(input.strides.first().copied().unwrap_or(1)).ok()?;
    let element_size_isize = isize::try_from(element_size).ok()?;
    let origin = input.data.as_ptr::<u8>();
    for index in 0..numel {
        let element_offset = isize::try_from(index).ok()?.checked_mul(stride)?;
        let byte_offset = element_offset.checked_mul(element_size_isize)?;
        // SAFETY: TensorView's contract makes each logical element address
        // readable, including negative strides; only the bounded scalar/vector
        // shape-data subset is copied.
        let element = unsafe { origin.add(input.byte_offset).offset(byte_offset) };
        // SAFETY: `element` addresses one complete element under that contract.
        bytes.extend_from_slice(unsafe { std::slice::from_raw_parts(element, element_size) });
    }
    ShapeData::from_tensor(input.dtype, input.shape, &bytes)
}

#[cfg(test)]
mod tests {
    use nxrt_ep_api::DevicePtr;
    use nxrt_ir::{DataType, DeviceId, Graph, NodeId, ValueId, static_shape};

    use super::*;

    fn node_at(op: &str, input_count: usize, version: Option<i64>) -> Node {
        let mut node = Node::new(
            NodeId(0),
            op,
            (0..input_count)
                .map(|index| Some(ValueId(index as u32)))
                .collect(),
            vec![ValueId(100)],
        );
        node.version = version;
        node
    }

    fn node(op: &str, input_count: usize) -> Node {
        node_at(op, input_count, Some(13))
    }

    fn view<'a>(
        data: *const u8,
        dtype: DataType,
        shape: &'a [usize],
        strides: &'a [i64],
        device: DeviceId,
    ) -> TensorView<'a> {
        TensorView::new(DevicePtr(data.cast()), dtype, shape, strides, device)
    }

    #[test]
    fn classification_losses_route_new_ops_with_metadata_only() {
        let scores = view(
            std::ptr::dangling::<u8>(),
            DataType::Float32,
            &[2, 3],
            &[3, 1],
            DeviceId::cpu(),
        );
        let labels = view(
            std::ptr::dangling::<u8>(),
            DataType::Int64,
            &[2],
            &[1],
            DeviceId::cpu(),
        );
        for op in ["NegativeLogLikelihoodLoss", "SoftmaxCrossEntropyLoss"] {
            assert_eq!(native_shape_operands(&node_at(op, 2, Some(11))), None);
            for opset in [12, 13, 22, 23] {
                let node = node_at(op, 2, Some(opset));
                let operands = native_shape_operands(&node).expect("metadata-only loss rule");
                assert!(operands.is_empty());
                assert_eq!(
                    infer_native_node(&node, &[scores, labels], |index| operands.contains(&index)),
                    SharedShapeResult::Resolved(vec![vec![]])
                );
            }
        }
    }

    #[test]
    fn determinant_uses_metadata_at_and_after_its_initial_opset() {
        let x = view(
            std::ptr::dangling::<u8>(),
            DataType::Float32,
            &[2, 3, 4, 4],
            &[48, 16, 4, 1],
            DeviceId::cpu(),
        );
        assert_eq!(native_shape_operands(&node_at("Det", 1, Some(10))), None);
        for opset in [11, 22, 29] {
            let node = node_at("Det", 1, Some(opset));
            let operands = native_shape_operands(&node).expect("metadata-only Det rule");
            assert!(operands.is_empty());
            assert_eq!(
                infer_native_node(&node, std::slice::from_ref(&x), |index| operands
                    .contains(&index)),
                SharedShapeResult::Resolved(vec![vec![2, 3]])
            );
        }
    }

    #[test]
    fn private_block_shapes_use_metadata_and_reject_invalid_arithmetic() {
        use nxrt_ir::Attribute;
        for (op, inputs, expected) in [
            ("BlockQuantizedMatMul", 3, vec![2, 7]),
            ("BlockQuantizedMoE", 5, vec![2, 32]),
        ] {
            let mut node = node_at(op, inputs, Some(1));
            node.set_domain(nxrt_ir::RUNTIME_DOMAIN);
            node.attributes.insert("N".into(), Attribute::Int(7));
            assert_eq!(native_shape_operands(&node), Some(&[][..]));
            // A device pointer is deliberately unreadable: these shape rules
            // depend only on metadata, never activation or bank payloads.
            let activation = view(
                std::ptr::dangling::<u8>(),
                DataType::Float32,
                &[2, 32],
                &[32, 1],
                DeviceId::cpu(),
            );
            assert_eq!(
                infer_shared_node(&node, &[activation]),
                SharedShapeResult::Resolved(vec![expected])
            );
            node.attributes.insert(
                "activation_arithmetic".into(),
                Attribute::String("unsupported".as_bytes().to_vec()),
            );
            assert!(
                matches!(infer_shared_node(&node, &[activation]), SharedShapeResult::Rejected(message) if message.contains("activation_arithmetic"))
            );
        }
    }

    #[test]
    fn packed_matmul_shape_reads_metadata_not_weight_bytes() {
        use nxrt_ir::Attribute;
        let mut node = node_at(nxrt_ir::packed_matmul::OP, 2, Some(1));
        node.set_domain(nxrt_ir::RUNTIME_DOMAIN);
        node.attributes
            .insert("format".into(), Attribute::String(b"gguf:q8_0".to_vec()));
        node.attributes
            .insert("shape".into(), Attribute::Ints(vec![7, 32]));
        assert_eq!(native_shape_operands(&node), Some(&[][..]));
        let activation = view(
            std::ptr::dangling::<u8>(),
            DataType::Float32,
            &[2, 32],
            &[32, 1],
            DeviceId::cpu(),
        );
        assert_eq!(
            infer_shared_node(&node, &[activation]),
            SharedShapeResult::Resolved(vec![vec![2, 7]])
        );
    }

    #[test]
    fn absent_normalization_outputs_use_schema_dtypes() {
        let mut graph = Graph::default();
        graph.set_opset_import(String::new(), 17);
        graph.set_opset_import("com.microsoft", 1);
        let x = graph.create_value(DataType::Float16, static_shape([2, 4]));
        let scale = graph.create_value(DataType::Float16, static_shape([4]));
        let bias = graph.create_value(DataType::Float16, static_shape([4]));

        let mut layer = Node::new(
            NodeId(0),
            "LayerNormalization",
            vec![Some(x), Some(scale), Some(bias)],
            vec![ValueId(100)],
        );
        layer.version = Some(17);
        layer.set_outputs(vec![Some(ValueId(100)), None, None]);
        assert_eq!(
            infer_node_output_dtypes(&graph, &layer).unwrap(),
            vec![
                Some(DataType::Float16),
                Some(DataType::Float32),
                Some(DataType::Float32)
            ]
        );

        let mut skip = Node::new(
            NodeId(1),
            "SkipLayerNormalization",
            vec![Some(x), Some(x), Some(scale)],
            vec![ValueId(101)],
        );
        skip.set_domain("com.microsoft");
        skip.version = Some(1);
        skip.set_outputs(vec![Some(ValueId(101)), None, None, Some(ValueId(102))]);
        assert_eq!(
            infer_node_output_dtypes(&graph, &skip).unwrap(),
            vec![
                Some(DataType::Float16),
                Some(DataType::Float32),
                Some(DataType::Float32),
                Some(DataType::Float16)
            ]
        );
    }

    #[test]
    fn absent_causal_conv_state_scratch_uses_past_dtype() {
        let mut graph = Graph::new();
        graph.set_opset_import("com.microsoft", 1);
        let x = graph.create_value(DataType::Float16, static_shape([1, 3, 5]));
        let weight = graph.create_value(DataType::Float16, Vec::new());
        graph.mark_value_shape_unknown(weight);
        let past = graph.create_value(DataType::Float32, static_shape([1, 3, 2]));
        let y = graph.create_value(DataType::Float16, static_shape([1, 3, 5]));
        let mut node = Node::new_with_output_slots(
            NodeId(0),
            "CausalConvWithState",
            vec![Some(x), Some(weight), None, Some(past)],
            vec![Some(y), None],
        );
        node.set_domain("com.microsoft");
        assert_eq!(
            infer_node_output_dtypes(&graph, &node).unwrap(),
            [Some(DataType::Float16), Some(DataType::Float32)]
        );
        graph.mark_value_type_unknown(past);
        assert_eq!(
            infer_node_output_dtypes(&graph, &node).unwrap(),
            [Some(DataType::Float16), None]
        );
    }

    #[test]
    fn absent_dtype_adapter_preserves_mixed_types_and_leaves_unknown_metadata_unresolved() {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let x = graph.create_value(DataType::Float16, static_shape([2, 4]));
        let mut node = Node::new(NodeId(0), "Dropout", vec![Some(x)], vec![]);
        node.set_outputs(vec![Some(ValueId(100)), None]);
        assert_eq!(
            infer_node_output_dtypes(&graph, &node).unwrap(),
            vec![Some(DataType::Float16), Some(DataType::Bool)]
        );
        let mut unknown = node.clone();
        unknown.op_type = "NotRegistered".into();
        assert_eq!(
            infer_node_output_dtypes(&graph, &unknown).unwrap(),
            vec![None, None]
        );
        graph.mark_value_shape_unknown(x);
        assert_eq!(
            infer_node_output_dtypes(&graph, &node).unwrap(),
            vec![None, None]
        );
        graph.mark_value_shape_known(x);
        graph.mark_value_type_unknown(x);
        assert_eq!(
            infer_node_output_dtypes(&graph, &node).unwrap(),
            vec![None, None]
        );
        graph.mark_value_type_known(x);
        node.set_input(0, Some(ValueId(999)));
        let error = infer_node_output_dtypes(&graph, &node).unwrap_err();
        assert!(
            error.contains("999") && error.contains("missing"),
            "{error}"
        );
    }

    #[test]
    fn device_value_leaves_the_native_answer_symbolic() {
        let data = [0.0f32; 3];
        let target = [1i64, 4];
        let inputs = [
            view(
                data.as_ptr().cast(),
                DataType::Float32,
                &[3, 1],
                &[1, 1],
                DeviceId::cpu(),
            ),
            view(
                target.as_ptr().cast(),
                DataType::Int64,
                &[2],
                &[1],
                DeviceId::cuda(0),
            ),
        ];

        assert_eq!(
            infer_shared_node(&node("Expand", 2), &inputs),
            SharedShapeResult::SymbolicOrUnknown
        );
    }

    #[test]
    fn dangling_device_shape_pointer_is_never_host_dereferenced() {
        let data = [0.0f32; 3];
        let inputs = [
            view(
                data.as_ptr().cast(),
                DataType::Float32,
                &[3, 1],
                &[1, 1],
                DeviceId::cpu(),
            ),
            view(
                std::ptr::dangling::<u8>(),
                DataType::Int64,
                &[2],
                &[1],
                DeviceId::cuda(0),
            ),
        ];

        assert_eq!(
            infer_shared_node(&node("Expand", 2), &inputs),
            SharedShapeResult::SymbolicOrUnknown
        );
    }

    #[test]
    fn expand_dispatches_with_the_exact_node_version_not_latest() {
        let data = [0.0f32; 3];
        let target = [1i64, 4];
        let inputs = [
            view(
                data.as_ptr().cast(),
                DataType::Float32,
                &[3, 1],
                &[1, 1],
                DeviceId::cpu(),
            ),
            view(
                target.as_ptr().cast(),
                DataType::Int64,
                &[2],
                &[1],
                DeviceId::cpu(),
            ),
        ];

        assert_eq!(
            infer_shared_node(&node_at("Expand", 2, Some(7)), &inputs),
            SharedShapeResult::SymbolicOrUnknown,
            "Expand was introduced at opset 8"
        );
        assert_eq!(
            infer_shared_node(&node_at("Expand", 2, Some(8)), &inputs),
            SharedShapeResult::Resolved(vec![vec![3, 4]])
        );
        assert_eq!(
            infer_shared_node(&node_at("Expand", 2, None), &inputs),
            SharedShapeResult::SymbolicOrUnknown,
            "an absent version must use opset 1, not silently select latest"
        );
    }

    #[test]
    fn shared_rule_selection_requires_the_default_domain() {
        let mut foreign = node("Expand", 2);
        foreign.set_domain("example.foreign");
        assert_eq!(SharedNativeShapeRule::for_node(&foreign), None);
        assert_eq!(
            SharedNativeShapeRule::for_node(&node("Expand", 2)),
            Some(SharedNativeShapeRule::Expand)
        );
    }

    #[test]
    fn unregistered_operator_is_symbolic_not_rejected() {
        assert_eq!(
            infer_shared_node(&node("NotRegisteredAnywhere", 0), &[]),
            SharedShapeResult::SymbolicOrUnknown
        );
    }

    #[test]
    fn malformed_input_is_a_rejection_not_an_unknown_shape() {
        let data = [0.0f32; 6];
        let repeats = [3i64];
        let inputs = [
            view(
                data.as_ptr().cast(),
                DataType::Float32,
                &[2, 3],
                &[3, 1],
                DeviceId::cpu(),
            ),
            view(
                repeats.as_ptr().cast(),
                DataType::Int64,
                &[1],
                &[1],
                DeviceId::cpu(),
            ),
        ];

        assert!(matches!(
            infer_shared_node(&node("Tile", 2), &inputs),
            SharedShapeResult::Rejected(reason) if reason.contains("input rank is 2")
        ));
    }

    #[test]
    fn strided_shape_data_is_copied_in_logical_order() {
        let data = [0.0f32; 3];
        let target = [1i64, 99, 4];
        let inputs = [
            view(
                data.as_ptr().cast(),
                DataType::Float32,
                &[3, 1],
                &[1, 1],
                DeviceId::cpu(),
            ),
            view(
                target.as_ptr().cast(),
                DataType::Int64,
                &[2],
                &[2],
                DeviceId::cpu(),
            ),
        ];

        assert_eq!(
            infer_shared_node(&node("Expand", 2), &inputs),
            SharedShapeResult::Resolved(vec![vec![3, 4]])
        );
    }
}
