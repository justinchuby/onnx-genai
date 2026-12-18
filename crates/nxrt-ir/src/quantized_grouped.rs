//! Shared operator names and GGUF grouped-projection eligibility.

use crate::{
    Attribute, DataType, Dim, Graph, Node, RUNTIME_DOMAIN, as_static_shape, is_default_domain,
};

pub const OP: &str = "AffineQuantizedGroupedMatMul";
pub const PACKED_OP: &str = "PackedGroupedMatMul";
pub const PACKED_SWIGLU_OP: &str = "PackedGroupedSwiGLU";
pub const PACKED_EXPERT_MLP_OP: &str = "PackedExpertMlp";

/// The GGML import path opts into a skipped route without changing ONNX
/// GroupedMatMul's nonnegative route contract.
pub const SKIP_MINUS_ONE: &str = "skip_minus_one";

pub fn skips_negative_one(node: &Node) -> bool {
    matches!(
        node.op_type.as_str(),
        PACKED_OP | PACKED_SWIGLU_OP | PACKED_EXPERT_MLP_OP
    ) && node.attr(SKIP_MINUS_ONE).and_then(Attribute::as_int) == Some(1)
}

/// Activation, byte-encoded bank, integer routes, affine scales and optional
/// byte-encoded zero points. GGUF banks retain only the first three operands.
pub const INPUT_DTYPES: &[(usize, &[DataType])] = &[
    (0, &[DataType::Float32]),
    (1, &[DataType::Uint8]),
    (2, &[DataType::Int32, DataType::Int64]),
    (3, &[DataType::Float32]),
    (4, &[DataType::Uint8]),
];
pub const FLOAT_COMPUTE_DTYPES: &[DataType] =
    &[DataType::Float32, DataType::Float16, DataType::BFloat16];
pub const PACKED_INPUT_DTYPES: &[(usize, &[DataType])] = &[
    (0, FLOAT_COMPUTE_DTYPES),
    (1, &[DataType::Uint8]),
    (2, &[DataType::Int32, DataType::Int64]),
];
pub const PACKED_SWIGLU_INPUT_DTYPES: &[(usize, &[DataType])] = &[
    (0, FLOAT_COMPUTE_DTYPES),
    (1, &[DataType::Uint8]),
    (2, &[DataType::Uint8]),
    (3, &[DataType::Int32, DataType::Int64]),
];
pub const PACKED_EXPERT_MLP_INPUT_DTYPES: &[(usize, &[DataType])] = &[
    (0, FLOAT_COMPUTE_DTYPES),
    (1, &[DataType::Uint8]),
    (2, &[DataType::Uint8]),
    (3, &[DataType::Uint8]),
    (4, &[DataType::Int32, DataType::Int64]),
    (5, FLOAT_COMPUTE_DTYPES),
];
pub const OUTPUT_DTYPES: &[(usize, &[DataType])] = &[(0, FLOAT_COMPUTE_DTYPES)];

/// Validate a direct GGUF producer. The caller must prove that the decoded
/// bank does not escape the region before removing the producer.
pub fn recognize_packed(
    g: &Graph,
    root: &Node,
) -> Result<(Vec<crate::NodeId>, Node), &'static str> {
    recognize_packed_with_producer(g, root, |_| None)
}

/// Recognize a direct packed producer after optionally resolving it to an
/// equivalent canonical node. The resolver must preserve the producer's
/// semantics; the matcher still uses the original edges and node identity.
pub fn recognize_packed_with_producer(
    g: &Graph,
    root: &Node,
    resolve: impl FnOnce(&Node) -> Option<Node>,
) -> Result<(Vec<crate::NodeId>, Node), &'static str> {
    let [Some(a), Some(w), Some(idx)] = root.inputs.as_slice() else {
        return Err("expected unbiased grouped projection");
    };
    let [Some(y)] = root.outputs.as_slice() else {
        return Err("expected one grouped projection output");
    };
    if root.op_type != "GroupedMatMul"
        || !is_default_domain(&root.domain)
        || !root.overload.is_empty()
        || g.effective_opset(root) != Some(29)
        || root.attributes.len() != 1
        || root.attr("transB").and_then(Attribute::as_int) != Some(1)
        || g.value(*a).dtype() != DataType::Float32
        || g.value(*y).dtype() != DataType::Float32
        || !matches!(g.value(*idx).dtype(), DataType::Int32 | DataType::Int64)
    {
        return Err("expected transposed FLOAT GroupedMatMul with integer routes and no bias");
    }
    let producer = g
        .value(*w)
        .producer
        .map(|id| g.node(id))
        .ok_or("missing packed producer")?;
    let resolved = resolve(producer);
    let dq = resolved.as_ref().unwrap_or(producer);
    if resolved.is_some() && (dq.inputs != producer.inputs || dq.outputs != producer.outputs) {
        return Err("resolving the packed producer must preserve its inputs and outputs");
    }
    if dq.op_type != "DequantizePacked"
        || !is_default_domain(&dq.domain)
        || !dq.overload.is_empty()
        || dq.outputs.as_slice() != [Some(*w)]
        || g.effective_opset(dq) != Some(29)
        || !dq.attributes.keys().all(|name| {
            matches!(name.as_str(), "format" | "shape" | "output_dtype")
                || crate::packed_arithmetic::is_attribute(name)
        })
    {
        return Err("expected standard DequantizePacked-29 attributes");
    }
    // A declared arithmetic is copied to the replacement with the other decode
    // attributes; the executing grouped kernel must honor or refuse it.
    crate::packed_arithmetic::ActivationArithmetic::from_node(dq)
        .map_err(|_| "invalid declared packed activation arithmetic")?;
    let [Some(packed)] = dq.inputs.as_slice() else {
        return Err("DequantizePacked requires one packed input");
    };
    let metadata = crate::dequantize_packed::Metadata::from_node(dq)
        .map_err(|_| "invalid DequantizePacked metadata")?;
    let [groups, n, k] = *metadata.shape() else {
        return Err("decoded packed expert bank must have shape [groups,N,K]");
    };
    let shape = |id| {
        g.value(id)
            .tensor_shape()
            .and_then(|dims| as_static_shape(dims))
    };
    // The packed kernel checks that the bound row counts agree, just like
    // GroupedMatMul. Separate reshape paths can name that count differently.
    let activation_shape = g.value(*a).tensor_shape();
    let Some([m, Dim::Static(depth)]) = activation_shape.map(Vec::as_slice) else {
        return Err("expected grouped activation shape [M, static K]");
    };
    let route_shape = g.value(*idx).tensor_shape();
    let Some([route_rows, Dim::Static(lanes)]) = route_shape.map(Vec::as_slice) else {
        return Err("expected grouped route shape [M, static lanes]");
    };
    let Some(
        [
            output_rows,
            Dim::Static(output_lanes),
            Dim::Static(output_width),
        ],
    ) = g.value(*y).tensor_shape().map(Vec::as_slice)
    else {
        return Err("expected grouped projection output [M, static lanes, static N]");
    };
    let mut known_rows = [*m, *route_rows, *output_rows]
        .into_iter()
        .filter_map(Dim::as_static);
    let rows_disagree = known_rows
        .next()
        .is_some_and(|first| known_rows.any(|rows| rows != first));
    if groups == 0
        || n == 0
        || k == 0
        || !k.is_multiple_of(metadata.format().block().0)
        || *depth != k
        || rows_disagree
        || output_lanes != lanes
        || *output_width != n
        || metadata.dtype() != DataType::Float32
        || g.value(*w).dtype() != DataType::Float32
        || shape(*w).as_deref() != Some(metadata.shape())
        || g.value(*packed).dtype() != DataType::Uint8
        || shape(*packed).as_deref() != Some(&[metadata.packed_bytes()])
    {
        return Err("packed expert bank or grouped projection shapes are incompatible");
    }
    let mut replacement = root.clone();
    replacement.domain = RUNTIME_DOMAIN.into();
    replacement.op_type = PACKED_OP.into();
    replacement.version = Some(1);
    replacement.inputs = vec![Some(*a), Some(*packed), Some(*idx)];
    replacement.attributes = dq.attributes.clone();
    Ok((vec![producer.id], replacement))
}
