//! Borrowed dense device tensor bindings for synchronous Session execution.

use nxrt_ep_api::ExternalDeviceAllocation;
use nxrt_ir::DataType;

use crate::{DeviceBindingOutputs, DeviceBindingTransferStats};
use crate::{ExternalMemorySpec, InferenceSession, Result, Tensor};

enum Access<'a> {
    Read(&'a dyn ExternalDeviceAllocation),
    Write(&'a mut dyn ExternalDeviceAllocation),
    Host(Option<&'a str>, &'a mut Tensor),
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
            access: Access::Host(Some(present), state),
        }
    }

    /// Publish into an exclusively owned contiguous Host tensor. A failed
    /// run may leave partial writes. The owner must discard that result.
    pub fn output_host(name: &'a str, state: &'a mut Tensor) -> Self {
        Self {
            name,
            dtype: state.dtype,
            shape: &[],
            access: Access::Host(None, state),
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
            Access::Host(_, state) => &state.shape,
            _ => self.shape,
        }
    }

    pub fn is_output(&self) -> bool {
        matches!(self.access, Access::Write(_) | Access::Host(None, _))
    }

    fn memory_spec(&mut self, session: &InferenceSession) -> Result<ExternalMemorySpec> {
        Ok(match &mut self.access {
            Access::Read(owner) => {
                ExternalMemorySpec::dense_input(self.name, self.dtype, self.shape, *owner)
            }
            Access::Write(owner) => {
                ExternalMemorySpec::dense_output(self.name, self.dtype, self.shape, *owner)
            }
            Access::Host(present, state) => {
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
                let ptr = bytes.as_mut_ptr().cast();
                let len = bytes.len();
                if let Some(output) = present {
                    ExternalMemorySpec::input(
                        self.name,
                        Some(*output),
                        self.dtype,
                        shape.clone(),
                        shape,
                        ptr,
                        len,
                    )
                } else {
                    ExternalMemorySpec::output(
                        self.name,
                        self.dtype,
                        shape.clone(),
                        shape,
                        ptr,
                        len,
                    )
                }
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
            if let Access::Host(Some(_), state) = &binding.access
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

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{Dim, Graph, Node, NodeId};

    #[test]
    fn output_host_reuses_distinct_storage_and_checks_geometry() -> Result<()> {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 18);
        let [x, y] = ["x", "y"]
            .map(|name| graph.create_named_value(name, DataType::Float32, vec![Dim::Static(2)]));
        graph.add_input(x);
        graph.add_output(y);
        graph.insert_node(Node::new(NodeId(0), "Add", vec![Some(x), Some(x)], vec![y]));
        let mut session = InferenceSession::builder()
            .model_graph(
                graph,
                std::sync::Arc::new(nxrt_loader::WeightStore::default()),
            )
            .build()?;
        let mut run = |input: &Tensor, output: &mut Tensor| {
            let binding = ExternalTensorBinding::output_host("y", output);
            assert!(binding.is_output());
            // SAFETY: exclusive Host output of a synchronous CPU graph.
            unsafe { session.run_with_external_tensor_bindings(&[("x", input)], &mut [binding]) }
        };
        let mut past = Tensor::from_f32(&[2], &[1., -2.])?;
        let mut next = Tensor::from_f32(&[2], &[99., 99.])?;
        let addr = past.as_bytes().as_ptr();
        let (out, stats) = run(&past, &mut next)?;
        assert!(out[0].is_none());
        assert_eq!(stats[0].host_upload_bytes + stats[0].host_download_bytes, 0);
        assert_eq!(
            past.as_bytes(),
            Tensor::from_f32(&[2], &[1., -2.])?.as_bytes()
        );
        run(&next, &mut past)?;
        assert_eq!(past.as_bytes().as_ptr(), addr);
        assert_eq!(
            past.as_bytes(),
            Tensor::from_f32(&[2], &[4., -8.])?.as_bytes()
        );
        let mut short = Tensor::from_f32(&[1], &[7.])?;
        assert!(run(&past, &mut short).is_err());
        Ok(())
    }
}
