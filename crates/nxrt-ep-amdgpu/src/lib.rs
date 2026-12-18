//! Native AMD GPU execution through HIP and MIGraphX on Linux.

#[cfg(target_os = "linux")]
mod ffi;
#[cfg(target_os = "linux")]
mod hip;
#[cfg(target_os = "linux")]
mod matmul;
#[cfg(target_os = "linux")]
mod migraphx;
#[cfg(target_os = "linux")]
mod provider;

#[cfg(target_os = "linux")]
pub use provider::AmdGpuExecutionProvider;

/// ONNX opset supported by the native AMD GPU path.
pub const ONNX_OPSET: u64 = 29;

/// Whether this exact compiled kernel has no portable semantic state.
#[cfg(target_os = "linux")]
#[doc(hidden)]
pub fn is_stateless_kernel(kernel: &dyn nxrt_ep_api::Kernel) -> bool {
    kernel.as_any().is::<matmul::MatMul>()
}
