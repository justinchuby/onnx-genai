//! Native AMD GPU execution through HIP and MIGraphX on Linux.

#[cfg(target_os = "linux")]
mod ffi;
#[cfg(target_os = "linux")]
mod hip;
#[cfg(target_os = "linux")]
mod hiprtc;
#[cfg(target_os = "linux")]
mod matmul;
#[cfg(target_os = "linux")]
mod migraphx;
#[cfg(target_os = "linux")]
mod provider;
#[cfg(target_os = "linux")]
mod q8_projection;

#[cfg(target_os = "linux")]
pub use provider::AmdGpuExecutionProvider;

/// ONNX opset supported by the native AMD GPU path.
pub const ONNX_OPSET: u64 = 29;

/// Whether this exact compiled kernel has no portable semantic state.
#[cfg(target_os = "linux")]
#[doc(hidden)]
pub fn is_stateless_kernel(kernel: &dyn nxrt_ep_api::Kernel) -> bool {
    kernel.as_any().is::<matmul::MatMul>() || kernel.as_any().is::<q8_projection::Projection>()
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
    if q8_projection::Q8Geometry::from_spec(&node, opset, verified).is_ok() {
        gguf_functions::PACKED_MUL_MAT_TAG
    } else {
        0
    }
}
