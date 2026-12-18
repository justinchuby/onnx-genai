//! Synchronous Host graph kernel calls through a compiled selected runtime.

use std::sync::{Arc, Mutex, MutexGuard};

use nxrt_ep_api::{EpError, HostTensorRef, Kernel, KernelSizedOutput, TensorMut, TensorView};
use nxrt_tensor::Tensor;
use smallvec::SmallVec;

/// The selected runtime accepts invocation-scoped loans and returns owned tensors.
pub trait ScopedHostGraph: Send + 'static {
    fn execute_host_graph(
        &mut self,
        inputs: &[(&str, HostTensorRef<'_>)],
    ) -> nxrt_ep_api::Result<Vec<Tensor>>;
}

struct OwnedHostOutput(Tensor);
impl AsRef<[u8]> for OwnedHostOutput {
    fn as_ref(&self) -> &[u8] {
        self.0.as_bytes()
    }
}

pub struct NativeGraphKernel<E> {
    caller_resources: Option<Arc<nxrt_ep_api::resources::ExecutionResources>>,
    execution: Mutex<E>,
    inputs: Vec<(String, usize)>,
    input_slots: usize,
    output_slots: usize,
}
impl<E: ScopedHostGraph> NativeGraphKernel<E> {
    pub fn new(
        execution: E,
        caller_resources: Option<Arc<nxrt_ep_api::resources::ExecutionResources>>,
        inputs: Vec<(String, usize)>,
        input_slots: usize,
        output_slots: usize,
    ) -> nxrt_ep_api::Result<Self> {
        if let Some((name, slot)) = inputs.iter().find(|(_, slot)| *slot >= input_slots) {
            return Err(EpError::KernelFailed(format!(
                "native graph input '{name}' refers to slot {slot} outside its {input_slots}-slot boundary; use the complete lowered graph boundary"
            )));
        }
        Ok(Self {
            execution: Mutex::new(execution),
            caller_resources,
            inputs,
            input_slots,
            output_slots,
        })
    }

    fn lock_execution(&self) -> nxrt_ep_api::Result<MutexGuard<'_, E>> {
        self.execution.lock().map_err(|_| EpError::KernelFailed("native graph execution was poisoned by an earlier panic; rebuild the session before executing it again".into()))
    }

    /// Inspect the installed executor without acquiring mutable access.
    #[doc(hidden)]
    pub fn inspect_execution(&self) -> nxrt_ep_api::Result<impl std::ops::Deref<Target = E> + '_> {
        self.lock_execution()
    }
}

impl<E: ScopedHostGraph> Kernel for NativeGraphKernel<E> {
    fn execute(&self, _: &[TensorView], _: &mut [TensorMut]) -> nxrt_ep_api::Result<()> {
        Err(EpError::KernelFailed("native graph requires kernel-sized output dispatch; invoke execute_kernel_sized with actual host input geometry".into()))
    }
    fn has_kernel_sized_outputs(&self) -> bool {
        true
    }
    fn execute_kernel_sized(
        &self,
        values: &[TensorView],
        requested: &[bool],
        kernel_execution_context: nxrt_ep_api::resources::KernelExecutionContext<'_>,
    ) -> nxrt_ep_api::Result<Vec<Option<KernelSizedOutput>>> {
        let _ = kernel_execution_context.workspace();

        if values.len() != self.input_slots || requested.len() != self.output_slots {
            return Err(EpError::KernelFailed(format!(
                "native graph expected {} input and {} output slots, got {} and {}; preserve the compiled ONNX boundary",
                self.input_slots,
                self.output_slots,
                values.len(),
                requested.len()
            )));
        }
        let mut inputs: SmallVec<[(&str, HostTensorRef<'_>); 8]> = SmallVec::new();
        for (name, slot) in &self.inputs {
            let value = &values[*slot];
            if !value.device.is_host_accessible() || !value.is_contiguous() {
                return Err(EpError::KernelFailed(format!(
                    "native graph input '{name}' requires a contiguous host tensor; materialize its declared layout before dispatch"
                )));
            }
            let length = value.checked_byte_size().filter(|&bytes| bytes <= isize::MAX as usize).ok_or_else(|| EpError::KernelFailed(format!("native graph input '{name}' has unaddressable {:?} shape {:?}; provide valid fixed-width host geometry", value.dtype, value.shape)))?;
            let pointer = value.data_ptr::<u8>();
            if pointer.is_null() && length != 0 {
                return Err(EpError::KernelFailed(format!(
                    "native graph input '{name}' has a null pointer for {length} bytes; supply live input backing"
                )));
            }
            // SAFETY: Kernel's input contract supplies the validated live extent
            // for this call. The view and source backing stay borrowed through
            // run_scoped_host_inputs, including error and unwind cleanup.
            let bytes = if length == 0 {
                &[]
            } else {
                unsafe { std::slice::from_raw_parts(pointer, length) }
            };
            inputs.push((
                name,
                HostTensorRef::new(value.dtype, value.shape, bytes)
                    .and_then(|input| match value.retained_backing() {
                        Some(owner) => input.with_retained_backing(owner),
                        None => Ok(input),
                    })
                    .map_err(|error| {
                        EpError::KernelFailed(format!("native graph input '{name}': {error}"))
                    })?,
            ));
        }
        let mut executor = self.lock_execution()?;
        match (self.caller_resources.as_deref(), kernel_execution_context.resources()) {
            (None, None) => {},
            (Some(prepared), Some(actual)) if std::ptr::eq(prepared, actual) => {},
            _ => return Err(EpError::KernelFailed("native graph resource envelope differs from its compilation configuration; compile the complete nested graph with the enclosing session's prepared resources".into())),
        }
        let outputs = executor.execute_host_graph(&inputs)?;
        if outputs.len() != requested.len() {
            return Err(EpError::KernelFailed(
                "native graph output arity changed; preserve graph output slots during compilation"
                    .into(),
            ));
        }
        Ok(outputs
            .into_iter()
            .zip(requested)
            .map(|(tensor, &present)| {
                present.then(|| KernelSizedOutput {
                    shape: tensor.shape.clone(),
                    dtype: tensor.dtype,
                    bytes: nxrt_ep_api::HostOutputBytes::retain(OwnedHostOutput(tensor)),
                })
            })
            .collect())
    }
}
