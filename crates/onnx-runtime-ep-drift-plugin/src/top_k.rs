use std::{
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node, squeeze::normalize_axes};

use super::{Backend, DeviceGraph, bhwc, diagnostic};

pub(super) struct TopK {
    axis: usize,
    largest: bool,
}

impl TopK {
    pub(super) fn parse(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        if node.op_type != "TopK"
            || !node.is_default_domain()
            || opset < 10
            || !matches!(node.inputs.as_slice(), [Some(_), Some(_)])
            || !matches!(node.outputs.as_slice(), [Some(_), Some(_)])
        {
            return None;
        }
        let [data, k] = shapes else { return None };
        bhwc(data)?;
        if k != &[1] {
            return None;
        }
        let mut axis = -1;
        let mut largest = true;
        for (name, attr) in &node.attributes {
            let value = attr.as_int()?;
            match name.as_str() {
                "axis" => axis = value,
                "largest" if opset >= 11 && matches!(value, 0 | 1) => largest = value == 1,
                "sorted" if opset >= 11 && matches!(value, 0 | 1) => {}
                _ => return None,
            }
        }
        Some(Self {
            axis: normalize_axes(&[axis], data.len()).ok()?[0],
            largest,
        })
    }

    pub(super) fn prepare(self, backend: Arc<Backend>, shape: &[usize]) -> Box<dyn Kernel> {
        Box::new(TopKKernel {
            backend,
            spec: self,
            input: shape.to_vec(),
            graph: Mutex::new(None),
        })
    }
}

struct TopKKernel {
    backend: Arc<Backend>,
    spec: TopK,
    input: Vec<usize>,
    graph: Mutex<Option<(usize, DeviceGraph)>>,
}

impl Kernel for TopKKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let malformed = || {
            EpError::KernelFailed(
            "ML Drift TopK requires dense host FP32 input and values, a one-element INT64 K and dense INT64 indices".into()
        )
        };
        let ([input, k], [values, indices]) = (inputs, outputs) else {
            return Err(malformed());
        };
        let dense = |view: &TensorView| {
            view.device.is_host_accessible() && view.is_contiguous() && !view.is_absent()
        };
        let source = input.data_ptr::<f32>();
        let count = k.data_ptr::<i64>();
        if input.shape != self.input
            || input.dtype != DataType::Float32
            || k.dtype != DataType::Int64
            || k.shape != [1]
            || !dense(input)
            || !dense(k)
            || source.is_null()
            || !source.is_aligned()
            || count.is_null()
        {
            return Err(malformed());
        }
        // SAFETY: the validated K view contains one live INT64 element.
        let requested = unsafe { count.read_unaligned() };
        let extent = self.input[self.spec.axis];
        let k = usize::try_from(requested)
            .ok()
            .filter(|&k| (1..=extent).contains(&k))
            .ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "ML Drift TopK requires K in 1..={extent}, got {requested}"
                ))
            })?;
        let mut shape = self.input.clone();
        shape[self.spec.axis] = k;
        let value_ptr = values.data_ptr_mut::<f32>();
        let index_ptr = indices.data_ptr_mut::<i64>();
        if values.shape != shape
            || indices.shape != shape
            || values.dtype != DataType::Float32
            || indices.dtype != DataType::Int64
            || !values.device.is_host_accessible()
            || !indices.device.is_host_accessible()
            || !values.is_contiguous()
            || !indices.is_contiguous()
            || values.is_absent()
            || indices.is_absent()
            || value_ptr.is_null()
            || !value_ptr.is_aligned()
            || index_ptr.is_null()
            || !index_ptr.is_aligned()
        {
            return Err(malformed());
        }

        let mut compiled = self.graph.lock().map_err(|_| {
            EpError::KernelFailed("ML Drift TopK compiled graph lock is poisoned".into())
        })?;
        if compiled.as_ref().is_none_or(|(count, _)| *count != k) {
            const TOP_K: u32 = 20;
            let dims = bhwc(&self.input).ok_or_else(malformed)?;
            let params = [
                (4 - self.input.len() + self.spec.axis) as i32,
                k as i32,
                i32::from(self.spec.largest),
                0,
            ];
            let mut error = [0; 1024];
            // SAFETY: the descriptors have four live elements each.
            let handle = unsafe {
                (self.backend.compile_layout)(
                    TOP_K,
                    dims.as_ptr(),
                    params.as_ptr(),
                    error.as_mut_ptr(),
                    error.len(),
                )
            };
            *compiled = Some((
                k,
                DeviceGraph {
                    handle: NonNull::new(handle)
                        .ok_or_else(|| diagnostic("compile TopK", &error))?,
                    backend: Arc::clone(&self.backend),
                },
            ));
        }
        let (_, graph) = compiled.as_ref().ok_or_else(malformed)?;
        let mut wire_indices = vec![0i32; shape.iter().product()];
        let mut error = [0; 1024];
        // SAFETY: live buffers match the compiled input and two output ports.
        let status = unsafe {
            (graph.backend.run)(
                graph.handle.as_ptr(),
                [source.cast()].as_ptr(),
                [value_ptr.cast(), wire_indices.as_mut_ptr().cast()].as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(diagnostic("execute TopK", &error));
        }
        // SAFETY: the checked output has one writable INT64 per wire index.
        let indices = unsafe { std::slice::from_raw_parts_mut(index_ptr, wire_indices.len()) };
        for (slot, index) in indices.iter_mut().zip(wire_indices) {
            *slot = i64::from(index);
        }
        Ok(())
    }
}
