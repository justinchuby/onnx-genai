//! Materialize one immutable inline tensor into a caller-provided Host view.

use nxrt_ir::TensorData;

use crate::kernel::check_arity;
use crate::{EpError, Kernel, Result, TensorMut, TensorView};

use super::host::{validate_host_output, write_dense_bytes};

/// A kernel that materializes a retained inline value without converting its
/// representation. Only contiguous destinations can represent packed values.
pub struct HostInlineTensor {
    op: &'static str,
    value: TensorData,
}

impl HostInlineTensor {
    pub fn new(op: &'static str, value: TensorData) -> Self {
        Self { op, value }
    }
}

impl Kernel for HostInlineTensor {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        check_arity(self.op, inputs, outputs, 0, 0, 1)?;
        write_inline_tensor(self.op, &self.value, &mut outputs[0])
    }
}

fn write_inline_tensor(op: &str, value: &TensorData, output: &mut TensorMut<'_>) -> Result<()> {
    if output.is_absent() {
        return Err(EpError::KernelFailed(format!(
            "{op}: output is absent; bind a writable Host tensor for the inline value"
        )));
    }
    validate_host_output(op, output)?;
    if value.dtype.byte_size() == 0 && !value.dtype.is_sub_byte() {
        return Err(EpError::KernelFailed(format!(
            "{op}: {:?} has no supported inline byte layout; use a fixed-width or packed numeric tensor",
            value.dtype
        )));
    }
    if output.dtype != value.dtype || output.shape != value.dims {
        return Err(EpError::KernelFailed(format!(
            "{op}: value has dtype {:?} and shape {:?}, but output declares {:?} {:?}; bind an output matching the value",
            value.dtype, value.dims, output.dtype, output.shape
        )));
    }
    let bytes = value
        .checked_expected_bytes()
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or_else(|| {
            EpError::KernelFailed(format!(
                "{op}: storage for {:?} {:?} exceeds addressable Host bytes; use a smaller tensor",
                value.dtype, value.dims
            ))
        })?;
    let data = value.data.as_slice();
    if bytes != data.len() {
        return Err(EpError::KernelFailed(format!(
            "{op}: value for {:?} {:?} has {} bytes; expected {bytes}; repair the inline tensor data",
            value.dtype,
            value.dims,
            data.len()
        )));
    }
    if bytes == 0 {
        return Ok(());
    }
    if !value.dtype.is_sub_byte() && !output.is_contiguous() {
        return write_dense_bytes(output, data);
    }
    if !output.is_contiguous() {
        return Err(EpError::KernelFailed(format!(
            "{op}: packed output must be contiguous row-major; allocate a contiguous output buffer"
        )));
    }
    // SAFETY: immutable bytes are owned by the initializer and the caller
    // supplies distinct, writable backing for exactly this Host layout.
    unsafe {
        std::ptr::copy_nonoverlapping(data.as_ptr(), output.data_ptr_mut::<u8>(), data.len());
    }
    Ok(())
}
