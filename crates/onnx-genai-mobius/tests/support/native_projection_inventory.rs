use onnx_runtime_session::InferenceSession;
use std::collections::BTreeMap;

pub fn record(component: &str, session: &InferenceSession) {
    let mut operators = BTreeMap::<String, usize>::new();
    let mut projections = Vec::new();
    for (_, node) in session.graph().nodes().iter() {
        *operators
            .entry(format!("{}::{}", node.domain(), node.op_type))
            .or_default() += 1;
        if node.op_type.contains("MatMul")
            || node.op_type == "DequantizePackedGather"
            || node.attr("formats").is_some()
        {
            projections.push(serde_json::json!({
                "name": node.name,
                "domain": node.domain(),
                "op_type": node.op_type,
                "activation_arithmetic": node
                    .attr("activation_arithmetic")
                    .and_then(|value| value.as_str()),
                "block_layout_version": node
                    .attr("block_layout_version")
                    .and_then(|value| value.as_int()),
                "format": node.attr("format").and_then(|value| value.as_str()),
                "ns": node.attr("ns").and_then(|value| value.as_ints()),
                "has_down": node.attr("has_down").and_then(|value| value.as_int()),
                "has_out_proj": node.attr("has_out_proj").and_then(|value| value.as_int()),
                "attributes": node
                    .attributes
                    .iter()
                    .map(|(name, value)| (name, format!("{value:?}")))
                    .collect::<BTreeMap<_, _>>(),
            }));
        }
    }
    eprintln!(
        "native-projection-inventory {}",
        serde_json::json!({
            "component": component,
            "scope": "optimized Native graph sites, not executed kernel-call counts",
            "operators": operators,
            "projections": projections,
        })
    );
}
