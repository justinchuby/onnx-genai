//! Native AMD GPU execution through HIP and MIGraphX on Linux.

#[cfg(target_os = "linux")]
mod add;
#[cfg(target_os = "linux")]
mod attention;
#[cfg(target_os = "linux")]
mod ffi;
#[cfg(target_os = "linux")]
mod fp32_pair;
#[cfg(target_os = "linux")]
mod hip;
#[cfg(target_os = "linux")]
mod hiprtc;
#[cfg(target_os = "linux")]
mod matmul;
#[cfg(target_os = "linux")]
mod migraphx;
#[cfg(target_os = "linux")]
mod packed_get_rows;
#[cfg(target_os = "linux")]
mod packed_projection;
#[cfg(target_os = "linux")]
mod provider;
#[cfg(target_os = "linux")]
mod residual_rms;
#[cfg(target_os = "linux")]
mod rms_norm;
#[cfg(target_os = "linux")]
mod rotary_embedding;
#[cfg(target_os = "linux")]
mod rotary_phase;
#[cfg(target_os = "linux")]
mod swiglu;

#[cfg(target_os = "linux")]
pub use provider::AmdGpuExecutionProvider;

/// ONNX opset supported by the native AMD GPU path.
pub const ONNX_OPSET: u64 = 29;

/// Whether this exact compiled kernel has no portable semantic state.
#[cfg(target_os = "linux")]
#[doc(hidden)]
pub fn is_stateless_kernel(kernel: &dyn nxrt_ep_api::Kernel) -> bool {
    kernel.as_any().is::<fp32_pair::Fp32Pair>()
        || kernel.as_any().is::<matmul::MatMul>()
        || kernel.as_any().is::<packed_projection::Projection>()
        || kernel.as_any().is::<packed_get_rows::GetRows>()
        || kernel.as_any().is::<attention::Attention>()
        || kernel.as_any().is::<rms_norm::RmsNorm>()
        || kernel.as_any().is::<residual_rms::ResidualRms>()
        || kernel.as_any().is::<rotary_embedding::RotaryEmbedding>()
        || kernel.as_any().is::<rotary_phase::RotaryPhase>()
}

#[cfg(target_os = "linux")]
enum PackedGeometry {
    Projection(packed_projection::Geometry),
    GetRows(packed_get_rows::Geometry),
}

#[cfg(target_os = "linux")]
impl PackedGeometry {
    fn classify(
        node: &nxrt_ir::Node,
        opset: u64,
        verified: Option<nxrt_ir::gguf_functions::VerifiedGgufOp>,
    ) -> nxrt_ep_api::Result<Self> {
        use nxrt_ir::gguf_functions::{PACKED_GET_ROWS, VERSION, VerifiedGgufOp};
        if node.op_type == PACKED_GET_ROWS {
            if opset == VERSION as u64
                && matches!(node.inputs(), [Some(_), Some(_)])
                && matches!(node.outputs(), [Some(_)])
                && let Some(VerifiedGgufOp::PackedGetRows(spec)) = verified
            {
                return packed_get_rows::Geometry::from_spec(spec).map(Self::GetRows);
            }
            return Err(nxrt_ep_api::EpError::KernelFailed(format!(
                "AMD GPU node '{}' requires a verified canonical opset-1 pkg.gguf GetRows call with packed table, IDs, and one result on an opset-29 model",
                node.name,
            )));
        }
        packed_projection::Geometry::from_spec(node, opset, verified).map(Self::Projection)
    }

    fn from_node(node: &nxrt_ir::Node, opset: u64) -> nxrt_ep_api::Result<Self> {
        Self::classify(node, opset, nxrt_ir::gguf_functions::parse_verified(node))
    }
}

/// Classify a canonical portable function for the native plugin's ABI.
#[cfg(target_os = "linux")]
#[doc(hidden)]
pub fn classify_packed_function(bytes: &[u8], opset: u64) -> u8 {
    use nxrt_ir::{Node, NodeId, ValueId, gguf_functions};
    use prost::Message;

    if opset != gguf_functions::VERSION as u64 {
        return 0;
    }
    let Ok(function) = nxrt_ir::onnx::FunctionProto::decode(bytes) else {
        return 0;
    };
    let mut node = Node::new(
        NodeId(0),
        &function.name,
        vec![Some(ValueId(0)), Some(ValueId(1))],
        vec![ValueId(2)],
    );
    node.set_domain(&function.domain);
    node.overload.clone_from(&function.overload);
    let verified = gguf_functions::parse_for_function(&node, &function);
    match PackedGeometry::classify(&node, opset, verified) {
        Ok(PackedGeometry::Projection(_)) => gguf_functions::PACKED_MUL_MAT_TAG,
        Ok(PackedGeometry::GetRows(_)) => gguf_functions::PACKED_GET_ROWS_TAG,
        Err(_) => 0,
    }
}
