use nxrt_ep_api::Result;
use nxrt_ir::Node;

use crate::fp32_pair::unsupported;

pub(crate) const NAME: &str = "opset-29 Add";

pub(crate) fn matches(node: &Node) -> bool {
    node.is_default_domain() && node.op_type == "Add"
}

pub(crate) fn check_operator(node: &Node, opset: u64) -> Result<()> {
    if matches(node)
        && opset == crate::ONNX_OPSET
        && node.overload.is_empty()
        && node.attributes.is_empty()
        && matches!(node.inputs(), [Some(_), Some(_)])
        && matches!(node.outputs(), [Some(_)])
    {
        Ok(())
    } else {
        Err(unsupported(
            NAME,
            format!(
                "node '{}' at opset {opset} must be a plain standard Add with two inputs and one output; use opset 29",
                node.name
            ),
        ))
    }
}
