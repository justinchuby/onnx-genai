//! Borrowed dense device tensor bindings for synchronous Session execution.

use nxrt_ep_api::ExternalDeviceAllocation;
use nxrt_ir::DataType;

use crate::{DeviceBindingOutputs, DeviceBindingTransferStats};
use crate::{ExternalMemorySpec, InferenceSession, Result, Tensor};

enum Access<'a> {
    Read(&'a dyn ExternalDeviceAllocation),
    Write(&'a mut dyn ExternalDeviceAllocation),
    Alias(&'a str, &'a mut Tensor),
}

/// Loan a caller-owned tensor to one synchronous execution.
pub struct ExternalTensorBinding<'a> {
    name: &'a str,
    dtype: DataType,
    shape: &'a [usize],
    access: Access<'a>,
}

impl<'a> ExternalTensorBinding<'a> {
    pub fn input(
        name: &'a str,
        dtype: DataType,
        shape: &'a [usize],
        allocation: &'a dyn ExternalDeviceAllocation,
    ) -> Self {
        Self {
            name,
            dtype,
            shape,
            access: Access::Read(allocation),
        }
    }

    pub fn output(
        name: &'a str,
        dtype: DataType,
        shape: &'a [usize],
        allocation: &'a mut dyn ExternalDeviceAllocation,
    ) -> Self {
        Self {
            name,
            dtype,
            shape,
            access: Access::Write(allocation),
        }
    }

    /// Bind an exclusively owned Host tensor as both input and output.
    /// The graph must allow aliasing; failed execution can modify its bytes.
    pub fn alias_host(past: &'a str, present: &'a str, state: &'a mut Tensor) -> Self {
        Self {
            name: past,
            dtype: state.dtype,
            shape: &[],
            access: Access::Alias(present, state),
        }
    }

    pub fn name(&self) -> &str {
        self.name
    }

    pub fn dtype(&self) -> DataType {
        self.dtype
    }

    pub fn shape(&self) -> &[usize] {
        match &self.access {
            Access::Alias(_, state) => &state.shape,
            _ => self.shape,
        }
    }

    pub fn is_output(&self) -> bool {
        matches!(self.access, Access::Write(_))
    }

    fn memory_spec(&mut self, session: &InferenceSession) -> Result<ExternalMemorySpec> {
        Ok(match &mut self.access {
            Access::Read(owner) => {
                ExternalMemorySpec::dense_input(self.name, self.dtype, self.shape, *owner)
            }
            Access::Write(owner) => {
                ExternalMemorySpec::dense_output(self.name, self.dtype, self.shape, *owner)
            }
            Access::Alias(present, state) => {
                if state.device() != session.device_id()
                    || !state.layout.is_contiguous(&state.shape)
                {
                    return Err(crate::SessionError::Internal(format!(
                        "state '{}' must be contiguous and allocated on the session device",
                        self.name
                    )));
                }
                let shape = state.shape.clone();
                let bytes = state.unique_host_bytes_mut()?;
                ExternalMemorySpec::input(
                    self.name,
                    Some(*present),
                    self.dtype,
                    shape.clone(),
                    shape,
                    bytes.as_mut_ptr().cast(),
                    bytes.len(),
                )
            }
        })
    }
}

impl InferenceSession {
    /// Execute one eager forward and return transfer statistics in binding order.
    /// The temporary bindings cannot be extracted or retained by the caller.
    ///
    /// # Safety
    /// Each allocation must belong to this Session's selected device and context,
    /// meet its alignment requirements, and have the requested read/write access.
    /// The provider must complete all accesses through these bindings before
    /// returning, including on error or unwind. A registered Host alias may
    /// retain outstanding read-only work if the provider quarantines the
    /// original owner before returning. No write may remain outstanding.
    pub unsafe fn run_with_external_tensor_bindings(
        &mut self,
        inputs: &[(&str, &Tensor)],
        external: &mut [ExternalTensorBinding<'_>],
    ) -> Result<(DeviceBindingOutputs, Vec<DeviceBindingTransferStats>)> {
        let mut bindings = Vec::with_capacity(external.len());
        for binding in external {
            // SAFETY: the owners remain borrowed and the caller guarantees device,
            // alignment and synchronous completion for all of these allocations.
            let mut loan =
                unsafe { self.device_binding_from_external_memory(binding.memory_spec(self)?) }?;
            if let Access::Alias(_, state) = &binding.access
                && let Some(owner) = state.retained_host_owner()
            {
                // SAFETY: this loan was created above from this exact state's
                // external Host memory specification.
                unsafe { loan.retain_scoped_input_owner(owner) };
            }
            bindings.push(loan);
        }
        self.exec
            .require_persistent("execution with persistent device bindings/state")?;
        let outputs = self
            .exec
            .core_mut()
            .run_with_scoped_device_bindings(inputs, &mut bindings)?;
        let stats = bindings
            .iter()
            .map(|binding| binding.transfer_stats())
            .collect();
        Ok((outputs, stats))
    }
}
