use std::{
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node, squeeze::normalize_axes};

use super::{Backend, DeviceGraph, bhwc, diagnostic, word_buffer::with_word_buffers};

enum KSource {
    Attribute(usize),
    Input,
}

pub(super) struct TopK {
    axis: usize,
    largest: bool,
    k: KSource,
    elements: usize,
}

impl TopK {
    pub(super) fn parse(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        if node.op_type != "TopK"
            || !node.is_default_domain()
            || opset == 0
            || !matches!(node.outputs.as_slice(), [Some(_), Some(_)])
        {
            return None;
        }
        let data = match (opset < 10, shapes, node.inputs.as_slice()) {
            (true, [data], [Some(_)]) => data,
            (false, [data, k], [Some(_), Some(_)]) if k == &[1] => data,
            _ => return None,
        };
        if !(1..=4).contains(&data.len())
            || data.iter().any(|&extent| extent > i32::MAX as usize)
            || (!data.contains(&0) && bhwc(data).is_none())
        {
            return None;
        }
        let mut axis = -1;
        let mut largest = true;
        let mut k_attr = None;
        for (name, attr) in &node.attributes {
            let value = attr.as_int()?;
            match name.as_str() {
                "axis" => axis = value,
                "k" if opset < 10 => k_attr = usize::try_from(value).ok(),
                "largest" if opset >= 11 && matches!(value, 0 | 1) => largest = value == 1,
                "sorted" if opset >= 11 && matches!(value, 0 | 1) => {}
                _ => return None,
            }
        }
        let axis = normalize_axes(&[axis], data.len()).ok()?[0];
        let extent = data[axis];
        if extent == 0 {
            return None;
        }
        let k = if opset < 10 {
            KSource::Attribute(k_attr.filter(|k| (1..=extent).contains(k))?)
        } else {
            KSource::Input
        };
        let elements = if data.contains(&0) {
            0
        } else {
            data.iter().product()
        };
        Some(Self {
            axis,
            largest,
            k,
            elements,
        })
    }

    pub(super) fn supports(&self, node: &Node, opset: u64, dtypes: &[DataType]) -> bool {
        let Some((&data, trailing)) = dtypes.split_first() else {
            return false;
        };
        Self::storage(data).is_some()
            && (!data.is_int() || opset >= 11)
            && self
                .elements
                .checked_mul(data.byte_size())
                .is_some_and(|bytes| bytes.div_ceil(4) <= (i32::MAX - 3) as usize)
            && onnx_runtime_ir::topk::validate_bfloat16_opset(node, opset, data).is_ok()
            && match self.k {
                KSource::Input => trailing == [DataType::Int64],
                KSource::Attribute(_) => trailing.is_empty(),
            }
    }

    fn storage(dtype: DataType) -> Option<i32> {
        Some(match dtype {
            DataType::Float32 => 0,
            DataType::Float16 => 1,
            DataType::BFloat16 => 2,
            DataType::Int32 => 3,
            DataType::Uint32 => 4,
            DataType::Int64 => 5,
            DataType::Uint64 => 6,
            DataType::Int16 => 7,
            DataType::Uint16 => 8,
            DataType::Int8 => 9,
            DataType::Uint8 => 10,
            DataType::Float64 => 11,
            _ => return None,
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
    graph: Mutex<Option<((usize, i32), DeviceGraph)>>,
}

impl Kernel for TopKKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let malformed = || {
            EpError::KernelFailed(
                "ML Drift TopK needs matching dense host floating-point or integer data and values, INT64 indices, and a one-element INT64 K for opset 10 or newer".into()
            )
        };
        let [values, indices] = outputs else {
            return Err(malformed());
        };
        let dense = |view: &TensorView| {
            view.device.is_host_accessible() && view.is_contiguous() && !view.is_absent()
        };
        let (input, requested) = match (&self.spec.k, inputs) {
            (KSource::Attribute(k), [input]) => (input, *k as i64),
            (KSource::Input, [input, k]) => {
                if k.dtype != DataType::Int64 || k.shape != [1] || !dense(k) {
                    return Err(malformed());
                }
                k.validate()?;
                // SAFETY: the validated K view contains one live INT64 element.
                (input, unsafe { k.data_ptr::<i64>().read_unaligned() })
            }
            _ => return Err(malformed()),
        };
        let storage = TopK::storage(input.dtype).ok_or_else(malformed)?;
        if input.shape != self.input || !dense(input) {
            return Err(malformed());
        }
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
        let index_ptr = indices.data_ptr_mut::<i64>();
        if values.shape != shape
            || indices.shape != shape
            || values.dtype != input.dtype
            || indices.dtype != DataType::Int64
            || !values.device.is_host_accessible()
            || !indices.device.is_host_accessible()
            || !values.is_contiguous()
            || !indices.is_contiguous()
            || values.is_absent()
            || indices.is_absent()
            || !index_ptr.is_aligned()
        {
            return Err(malformed());
        }
        input.validate()?;
        values.validate()?;
        indices.validate()?;
        if shape.contains(&0) {
            return Ok(());
        }

        let key = (k, storage);
        let mut compiled = self.graph.lock().map_err(|_| {
            EpError::KernelFailed("ML Drift TopK compiled graph lock is poisoned".into())
        })?;
        let graph = match compiled.as_ref() {
            Some((cached, graph)) if *cached == key => graph,
            _ => {
                const TOP_K: u32 = 20;
                let dims = bhwc(&self.input).ok_or_else(malformed)?;
                let params = [
                    (4 - self.input.len() + self.spec.axis) as i32,
                    k as i32,
                    i32::from(self.spec.largest),
                    storage,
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
                &compiled
                    .insert((
                        key,
                        DeviceGraph {
                            handle: NonNull::new(handle)
                                .ok_or_else(|| diagnostic("compile TopK", &error))?,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };

        let mut wire_indices = vec![0i32; shape.iter().product()];
        let mut error = [0; 1024];
        // SAFETY: validation established the live, disjoint dense ports and lengths.
        // Word staging pads the final odd FP16/BF16 element without changing its bits.
        unsafe {
            let source = std::slice::from_raw_parts(input.data_ptr::<u8>(), input.byte_size());
            with_word_buffers(
                source,
                values.data_ptr_mut::<u8>(),
                values.byte_size(),
                |src, dst| {
                    let status = (graph.backend.run)(
                        graph.handle.as_ptr(),
                        [src.cast()].as_ptr(),
                        [dst.cast(), wire_indices.as_mut_ptr().cast()].as_ptr(),
                        error.as_mut_ptr(),
                        error.len(),
                    );
                    if status == 0 {
                        Ok(())
                    } else {
                        Err(diagnostic("execute TopK", &error))
                    }
                },
            )?;
            let indices = std::slice::from_raw_parts_mut(index_ptr, wire_indices.len());
            for (slot, index) in indices.iter_mut().zip(wire_indices) {
                *slot = i64::from(index);
            }
        }
        Ok(())
    }
}
