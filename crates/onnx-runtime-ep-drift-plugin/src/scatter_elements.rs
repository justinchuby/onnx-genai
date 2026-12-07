use std::{
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{
    DataType, Node, checked_numel, compute_contiguous_strides, scatter::ScatterReduction,
};

use super::{Backend, DeviceGraph, diagnostic, normalize_indices};

pub(super) type Compile = unsafe extern "C" fn(i32, i32, i32, *mut c_char, usize) -> *mut c_void;

pub(super) struct ScatterElements {
    shapes: Vec<Vec<usize>>,
    counts: [i32; 2],
    data_steps: Vec<i64>,
    update_steps: Vec<i64>,
    axis: usize,
    reduction: ScatterReduction,
}

impl ScatterElements {
    pub(super) fn parse(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        if !node.is_default_domain()
            || node.op_type != "ScatterElements"
            || opset < 11
            || !matches!(node.inputs.as_slice(), [Some(_), Some(_), Some(_)])
            || !matches!(node.outputs.as_slice(), [Some(_)])
            || node
                .attributes
                .keys()
                .any(|name| !matches!(name.as_str(), "axis" | "reduction"))
        {
            return None;
        }
        let [data, indices, updates] = shapes else {
            return None;
        };
        let raw_axis = match node.attr("axis") {
            Some(axis) => axis.as_int()?,
            None => 0,
        };
        let axis = onnx_runtime_ir::squeeze::normalize_axes(&[raw_axis], data.len()).ok()?[0];
        let reduction = ScatterReduction::parse(node, opset).ok()?;
        if reduction == ScatterReduction::Mean
            || indices != updates
            || indices.len() != data.len()
            || indices
                .iter()
                .zip(data)
                .enumerate()
                .any(|(d, (rows, bound))| d != axis && rows > bound)
            || data[axis] > i32::MAX as usize
        {
            return None;
        }
        let count = |shape: &[usize]| {
            i32::try_from(checked_numel(shape)?)
                .ok()
                .filter(|&n| n <= i32::MAX - 3)
        };
        Some(Self {
            shapes: shapes.to_vec(),
            counts: [count(data)?, count(updates)?],
            data_steps: compute_contiguous_strides(data).ok()?,
            update_steps: compute_contiguous_strides(updates).ok()?,
            axis,
            reduction,
        })
    }

    pub(super) fn supports(&self, dtypes: &[DataType]) -> bool {
        match dtypes {
            [
                DataType::Float32,
                DataType::Int32 | DataType::Int64,
                DataType::Float32,
            ] => true,
            [
                data @ (DataType::Int32 | DataType::Uint32),
                DataType::Int32 | DataType::Int64,
                updates,
            ] => data == updates && self.reduction == ScatterReduction::None,
            _ => false,
        }
    }

    pub(super) fn prepare(self, backend: Arc<Backend>) -> Box<dyn Kernel> {
        Box::new(ScatterKernel {
            spec: self,
            backend,
            graph: Mutex::new(None),
        })
    }
}

struct ScatterKernel {
    spec: ScatterElements,
    backend: Arc<Backend>,
    graph: Mutex<Option<DeviceGraph>>,
}

impl Kernel for ScatterKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let failure =
            |reason: &str| EpError::KernelFailed(format!("ML Drift ScatterElements: {reason}"));
        let ([data, indices, updates], [output]) = (inputs, outputs) else {
            return Err(failure("expected data, indices, updates and one output"));
        };
        if !self
            .spec
            .supports(&[data.dtype, indices.dtype, updates.dtype])
            || inputs.iter().zip(&self.spec.shapes).any(|(input, shape)| {
                input.shape != shape
                    || !input.is_contiguous()
                    || !input.device.device_type.is_host_accessible()
            })
            || output.shape != data.shape
            || output.dtype != data.dtype
            || !output.is_contiguous()
            || !output.device.device_type.is_host_accessible()
            || output.is_absent()
        {
            return Err(failure(
                "expected dense host tensors matching compiled shapes and supported dtypes",
            ));
        }
        for input in inputs {
            input.validate()?;
        }
        output.validate()?;
        let [count, update_count] = self.spec.counts;
        if count == 0 && update_count == 0 {
            return Ok(());
        }
        let mut heads = vec![-1i32; count as usize];
        let mut next = vec![-1i32; (update_count.max(1)) as usize];
        if update_count != 0 {
            let selected =
                normalize_indices(indices, data.shape[self.spec.axis] as i32).map_err(|err| {
                    EpError::KernelFailed(format!("ML Drift ScatterElements indices: {err}"))
                })?;
            if count == 0 {
                return Err(failure("cannot apply nonempty updates to empty data"));
            }
            // Build per-output update chains in reverse so reductions visit inputs in their original order.
            for (linear, &index) in selected.iter().enumerate().rev() {
                let mut remaining = linear as i64;
                let mut target = 0;
                for (axis, (&src_step, &dst_step)) in self
                    .spec
                    .update_steps
                    .iter()
                    .zip(&self.spec.data_steps)
                    .enumerate()
                {
                    let coord = remaining / src_step;
                    remaining %= src_step;
                    target += (if axis == self.spec.axis {
                        i64::from(index)
                    } else {
                        coord
                    }) * dst_step;
                }
                next[linear] = std::mem::replace(&mut heads[target as usize], linear as i32);
            }
        }
        let mut graph = self
            .graph
            .lock()
            .map_err(|_| failure("graph cache lock is poisoned"))?;
        let mut error = [0; 1024];
        let graph = match graph.as_ref() {
            Some(graph) => graph,
            None => {
                // SAFETY: element counts and reduction were validated at compilation time.
                let handle = unsafe {
                    (self.backend.compile_scatter_elements)(
                        count,
                        update_count.max(1),
                        self.spec.reduction as i32,
                        error.as_mut_ptr(),
                        error.len(),
                    )
                };
                graph.insert(DeviceGraph {
                    handle: NonNull::new(handle)
                        .ok_or_else(|| diagnostic("compile ScatterElements", &error))?,
                    backend: Arc::clone(&self.backend),
                })
            }
        };
        let dummy = 0u32;
        let update = if update_count == 0 {
            &dummy
        } else {
            updates.data_ptr::<u32>()
        };
        // SAFETY: all source arrays and the output match the graph's validated shape.
        let status = unsafe {
            (graph.backend.run)(
                graph.handle.as_ptr(),
                [
                    data.data_ptr::<u32>().cast(),
                    update.cast(),
                    heads.as_ptr().cast(),
                    next.as_ptr().cast(),
                ]
                .as_ptr(),
                [output.data_ptr_mut::<u32>().cast()].as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(diagnostic("execute ScatterElements", &error));
        }
        Ok(())
    }
}
