//! Host-only packed arithmetic admission shared by claim and direct factories.
use nxrt_ep_api::{EpError, Result};
use nxrt_ir::{Node, packed_arithmetic::ActivationArithmetic};
pub(crate) fn validate(node: &Node) -> Result<()> {
    let arithmetic = ActivationArithmetic::from_node(node).map_err(EpError::KernelFailed)?;
    if arithmetic == ActivationArithmetic::Float32 {
        return Ok(());
    }
    let format = node.attr("format").and_then(|value| value.as_str());
    // Grouped projections name their bank format through packed metadata,
    // which accepts only canonical `gguf:*` names.
    let grouped_format = (node.op_type == nxrt_ir::quantized_grouped::PACKED_OP)
        .then(|| nxrt_ir::dequantize_packed::Metadata::from_node(node).ok())
        .flatten()
        .map(|metadata| metadata.format().name().to_owned());
    let implemented = match node.op_type.as_str() {
        "BlockQuantizedMatMul" => format,
        nxrt_ir::quantized_grouped::PACKED_OP => grouped_format.as_deref(),
        _ => None,
    }
    .is_some_and(|format| super::q8_projection::implements(arithmetic, format));
    if implemented {
        return Ok(());
    }
    Err(EpError::KernelFailed(format!(
        "{}: CUDA EP does not implement activation_arithmetic='{}' for weight format {}; CUDA implements q8_k (gguf:q4_k, gguf:q5_k, gguf:q6_k) and q8_0 (gguf:q8_0, gguf:q4_0, gguf:q5_0) for BlockQuantizedMatMul and PackedGroupedMatMul. Select 'float32' with block_layout_version=1 or an EP implementing the requested arithmetic and weight format",
        node.op_type,
        arithmetic.name(),
        format.unwrap_or("<missing>")
    )))
}
#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{Attribute, NodeId};
    #[test]
    fn integer_arithmetic_is_admitted_only_for_implemented_block_quantized_matmul_formats() {
        let node = |op: &str, arithmetic: &str, format: &str| {
            let mut node = Node::new(NodeId(0), op, vec![], vec![]);
            node.attributes.insert(
                "activation_arithmetic".into(),
                Attribute::String(arithmetic.as_bytes().to_vec()),
            );
            let version = if arithmetic == "q8_k" { 3 } else { 2 };
            node.attributes
                .insert("block_layout_version".into(), Attribute::Int(version));
            node.attributes.insert(
                "format".into(),
                Attribute::String(format.as_bytes().to_vec()),
            );
            node.attributes
                .insert("shape".into(), Attribute::Ints(vec![4, 8, 256]));
            node
        };
        validate(&node("BlockQuantizedMatMul", "q8_k", "gguf:q4_k")).unwrap();
        validate(&node("BlockQuantizedMatMul", "q8_k", "gguf:q6_k")).unwrap();
        validate(&node("BlockQuantizedMatMul", "q8_0", "gguf:q5_0")).unwrap();
        validate(&node("BlockQuantizedMatMul", "q8_0", "gguf:q8_0")).unwrap();
        validate(&node("PackedGroupedMatMul", "q8_k", "gguf:q4_k")).unwrap();
        validate(&node("PackedGroupedMatMul", "q8_0", "gguf:q8_0")).unwrap();
        for (op, arithmetic, format) in [
            ("BlockQuantizedMatMul", "q8_k", "gguf:q4_0"),
            ("BlockQuantizedMatMul", "q8_0", "gguf:q4_k"),
            ("BlockQuantizedMoE", "q8_k", "gguf:q4_k"),
            ("PackedGroupedMatMul", "q8_k", "gguf:q3_k"),
            // Dense-only alias: grouped banks name canonical GGUF formats.
            ("PackedGroupedMatMul", "q8_0", "q8_0"),
        ] {
            let error = validate(&node(op, arithmetic, format))
                .unwrap_err()
                .to_string();
            assert!(
                error.contains(op) && error.contains(format) && error.contains("float32"),
                "{error}"
            );
        }
    }
    #[test]
    fn explicit_and_default_float32_remain_admitted() {
        for op in ["BlockQuantizedMatMul", "BlockQuantizedMoE"] {
            let mut node = Node::new(NodeId(0), op, vec![], vec![]);
            validate(&node).unwrap();
            node.attributes.insert(
                "activation_arithmetic".into(),
                Attribute::String(b"float32".to_vec()),
            );
            validate(&node).unwrap();
        }
    }
    #[test]
    fn quantized_and_malformed_arithmetic_are_rejected_without_a_cuda_device() {
        for op in ["BlockQuantizedMatMul", "BlockQuantizedMoE"] {
            for value in [
                Attribute::String(b"q8_0".to_vec()),
                Attribute::Int(1),
                Attribute::String(b"auto".to_vec()),
            ] {
                let mut node = Node::new(NodeId(0), op, vec![], vec![]);
                node.attributes
                    .insert("activation_arithmetic".into(), value);
                node.attributes
                    .insert("block_layout_version".into(), Attribute::Int(2));
                let error = validate(&node).unwrap_err().to_string();
                assert!(
                    error.contains(op)
                        && error.contains("activation_arithmetic")
                        && error.contains("float32"),
                    "{error}"
                );
            }
        }
    }
}
