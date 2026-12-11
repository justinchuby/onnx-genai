//! Borrowed dense device tensor bindings for synchronous Session execution.

use onnx_runtime_ep_api::ExternalDeviceAllocation;
use onnx_runtime_ir::DataType;

use crate::{DeviceBindingOutputs, DeviceBindingTransferStats};
use crate::{ExternalMemorySpec, InferenceSession, Result, Tensor};

enum Access<'a> {
    Read(&'a dyn ExternalDeviceAllocation),
    Write(&'a mut dyn ExternalDeviceAllocation),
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

    pub fn name(&self) -> &str {
        self.name
    }

    pub fn dtype(&self) -> DataType {
        self.dtype
    }

    pub fn shape(&self) -> &[usize] {
        self.shape
    }

    pub fn is_output(&self) -> bool {
        matches!(self.access, Access::Write(_))
    }

    fn memory_spec(&mut self) -> ExternalMemorySpec {
        match &mut self.access {
            Access::Read(owner) => {
                ExternalMemorySpec::dense_input(self.name, self.dtype, self.shape, *owner)
            }
            Access::Write(owner) => {
                ExternalMemorySpec::dense_output(self.name, self.dtype, self.shape, *owner)
            }
        }
    }
}

impl InferenceSession {
    /// Bind fresh, exact-size Host buffers for designated outputs. No payload
    /// becomes readable or escapes until the synchronous execution succeeds.
    pub fn run_with_fixed_host_outputs(
        &mut self,
        inputs: &[(&str, &Tensor)],
        outputs: &[(usize, DataType, Vec<usize>)],
    ) -> Result<Vec<Tensor>> {
        use std::collections::HashSet;

        if outputs.is_empty() {
            return self.run(inputs);
        }
        if !self.device_id().is_host_accessible() {
            return Err(crate::SessionError::Internal(
                "fixed Host outputs require a Host-accessible synchronous session".into(),
            ));
        }
        let host = self.host_tensor_allocator()?;
        let mut slots = HashSet::with_capacity(outputs.len());
        let mut pending = Vec::with_capacity(outputs.len());
        let mut bindings = Vec::with_capacity(outputs.len());
        for (slot, dtype, shape) in outputs {
            let meta = self.outputs().get(*slot).ok_or_else(|| {
                crate::SessionError::Internal(format!("Host output slot {slot} does not exist"))
            })?;
            let bytes = onnx_runtime_ir::checked_expected_bytes(*dtype, shape)
                .filter(|&bytes| bytes > 0)
                .ok_or_else(|| {
                    crate::SessionError::Internal(format!(
                        "Host output '{}' requires nonempty fixed-width storage",
                        meta.name
                    ))
                })?;
            if !slots.insert(*slot) || meta.dtype != *dtype {
                return Err(crate::SessionError::Internal(format!(
                    "Host output '{}' appears twice or has a different declared dtype",
                    meta.name
                )));
            }
            let output = host.pending_output(*dtype, shape.clone())?;
            let spec = ExternalMemorySpec::output(
                meta.name.clone(),
                *dtype,
                shape.clone(),
                shape.clone(),
                output.tensor().device_ptr().cast_mut(),
                bytes,
            );
            // SAFETY: this fresh allocation is exclusive and remains owned by
            // pending through the entire synchronous scoped execution.
            bindings.push(unsafe { self.device_binding_from_external_memory(spec) }?);
            pending.push((*slot, output));
        }
        let mut result = self
            .exec
            .run_with_scoped_device_bindings(inputs, &mut bindings)?;
        drop(bindings);
        // Audit all return slots before any provisional buffer is published.
        if result.len() != self.outputs().len() {
            return Err(crate::SessionError::Internal(
                "synchronous execution returned the wrong number of Host outputs".into(),
            ));
        }
        for (slot, tensor) in result.iter().enumerate() {
            if tensor.is_some() == slots.contains(&slot) {
                return Err(crate::SessionError::Internal(format!(
                    "Host output slot {slot} did not honor its fixed output binding"
                )));
            }
        }
        for (slot, output) in pending {
            result[slot] = Some(output.publish());
        }
        result
            .into_iter()
            .enumerate()
            .map(|(slot, tensor)| {
                tensor.ok_or_else(|| {
                    crate::SessionError::Internal(format!(
                        "synchronous execution did not return Host output slot {slot}"
                    ))
                })
            })
            .collect()
    }

    /// Execute one eager forward and return transfer statistics in binding order.
    /// The temporary bindings cannot be extracted or retained by the caller.
    ///
    /// # Safety
    /// Each allocation must belong to this Session's selected device and context,
    /// meet its alignment requirements, and have the requested read/write access.
    /// The provider must complete all accesses through these bindings before
    /// returning, including on error or unwind. Use persistent bindings for
    /// executions that can leave device work outstanding.
    pub unsafe fn run_with_external_tensor_bindings(
        &mut self,
        inputs: &[(&str, &Tensor)],
        external: &mut [ExternalTensorBinding<'_>],
    ) -> Result<(DeviceBindingOutputs, Vec<DeviceBindingTransferStats>)> {
        let mut bindings = Vec::with_capacity(external.len());
        for binding in external {
            // SAFETY: the owners remain borrowed and the caller guarantees device,
            // alignment and synchronous completion for all of these allocations.
            bindings
                .push(unsafe { self.device_binding_from_external_memory(binding.memory_spec()) }?);
        }
        let outputs = self
            .exec
            .run_with_scoped_device_bindings(inputs, &mut bindings)?;
        let stats = bindings
            .iter()
            .map(|binding| binding.transfer_stats())
            .collect();
        Ok((outputs, stats))
    }
}
