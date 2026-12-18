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
