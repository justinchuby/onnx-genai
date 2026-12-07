use std::{
    ffi::c_void,
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node, Shape};

use super::{Backend, DeviceGraph, checked_dims, diagnostic};

pub(super) fn matches(node: &Node, opset: u64) -> bool {
    node.domain == "com.microsoft" && node.op_type == "MultiHeadAttention" && opset == 1
}

struct Attributes {
    heads: usize,
    causal: bool,
    filter: f32,
    scale: f32,
}

impl Attributes {
    fn from_node(node: &Node, opset: u64) -> Option<Self> {
        if !matches(node, opset)
            || !(3..=8).contains(&node.inputs.len())
            || !(1..=4).contains(&node.outputs.len())
            || node.inputs[..3].iter().any(Option::is_none)
            || node.outputs[0].is_none()
        {
            return None;
        }
        if node.inputs.get(6).is_some_and(Option::is_some)
            != node.inputs.get(7).is_some_and(Option::is_some)
        {
            return None;
        }

        let mut heads = None;
        let mut causal = false;
        let mut filter = -10000.0;
        let mut scale = 0.0;
        for (name, attribute) in &node.attributes {
            match name.as_str() {
                "num_heads" => heads = usize::try_from(attribute.as_int()?).ok(),
                "unidirectional" => match attribute.as_int()? {
                    0 => {}
                    1 => causal = true,
                    _ => return None,
                },
                "scale" => scale = attribute.as_float()?,
                "mask_filter_value" => filter = attribute.as_float()?,
                _ => return None,
            }
        }
        let heads = heads.filter(|&value| value != 0)?;
        if !scale.is_finite() || scale < 0.0 || !filter.is_finite() {
            return None;
        }

        Some(Self {
            heads,
            causal,
            filter,
            scale,
        })
    }
}

fn supports_dtype(slot: usize, dtype: DataType) -> bool {
    match dtype {
        DataType::Int32 if slot == 4 => true,
        DataType::Int64 if slot == 4 => cfg!(target_endian = "little"),
        DataType::Float32 if slot != 4 => true,
        _ => false,
    }
}

pub(super) fn admits(node: &Node, opset: u64, shapes: &[Shape], dtypes: &[DataType]) -> bool {
    if Attributes::from_node(node, opset).is_none() {
        return false;
    }
    let concrete = node
        .inputs
        .iter()
        .enumerate()
        .map(|(slot, name)| {
            if name.is_none() {
                return Some(Vec::new());
            }
            shapes
                .get(slot)?
                .iter()
                .map(|dim| dim.as_static())
                .collect()
        })
        .collect::<Option<Vec<_>>>();
    if let Some(shapes) = concrete {
        return MultiHeadAttention::parse(node, opset, &shapes, dtypes).is_some();
    }

    // Runtime geometry is validated again against concrete input shapes at dispatch.
    // Before placement, require known ranks and storage types for each supplied input.
    if shapes.get(1).map(Vec::len) != shapes.get(2).map(Vec::len) {
        return false;
    }
    node.inputs.iter().enumerate().all(|(slot, name)| {
        if name.is_none() {
            return true;
        }
        let Some((shape, dtype)) = shapes.get(slot).zip(dtypes.get(slot)) else {
            return false;
        };
        let rank = shape.len();
        supports_dtype(slot, *dtype)
            && match slot {
                0 => rank == 3,
                1 | 2 => rank == 3 || rank == 4,
                3 => rank == 1,
                4 => (1..=3).contains(&rank),
                _ => rank == 4,
            }
    })
}

pub(super) fn prepare(node: &Node, backend: Arc<Backend>) -> Box<dyn Kernel> {
    Box::new(Dispatch {
        node: node.clone(),
        backend,
        compiled: Mutex::new(None),
    })
}

struct Dispatch {
    node: Node,
    backend: Arc<Backend>,
    compiled: Mutex<Option<(MultiHeadAttention, Arc<MultiHeadAttentionKernel>)>>,
}

impl Kernel for Dispatch {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let shapes = inputs
            .iter()
            .map(|view| view.shape.to_vec())
            .collect::<Vec<_>>();
        let dtypes = inputs.iter().map(|view| view.dtype).collect::<Vec<_>>();
        let plan = MultiHeadAttention::parse(&self.node, 1, &shapes, &dtypes).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "ML Drift MultiHeadAttention requires FP32 Q/K/V with compatible head and cache geometry and an optional INT32/INT64 padding mask, got shapes {shapes:?} and dtypes {dtypes:?}"
            ))
        })?;
        let kernel = {
            let mut compiled = self.compiled.lock().map_err(|_| {
                EpError::KernelFailed(
                    "ML Drift MultiHeadAttention graph cache lock was poisoned".into(),
                )
            })?;
            if let Some((cached, kernel)) = &*compiled
                && cached == &plan
            {
                Arc::clone(kernel)
            } else {
                let kernel = Arc::new(plan.compile(Arc::clone(&self.backend))?);
                *compiled = Some((plan, Arc::clone(&kernel)));
                kernel
            }
        };
        kernel.execute(inputs, outputs)
    }
}

#[derive(PartialEq, Eq)]
pub(super) struct MultiHeadAttention {
    geometry: [i32; 16],
    mask: Option<[i32; 4]>,
    inputs: Vec<Option<(Vec<usize>, DataType)>>,
    outputs: Vec<Option<Vec<usize>>>,
}

impl MultiHeadAttention {
    pub(super) fn parse(
        node: &Node,
        opset: u64,
        shapes: &[Vec<usize>],
        dtypes: &[DataType],
    ) -> Option<Self> {
        let Attributes {
            heads,
            causal,
            filter,
            mut scale,
        } = Attributes::from_node(node, opset)?;
        let has = |slot| node.inputs.get(slot).is_some_and(Option::is_some);

        let inputs = node
            .inputs
            .iter()
            .enumerate()
            .map(|(slot, name)| {
                if name.is_none() {
                    return Some(None);
                }
                let dtype = *dtypes.get(slot)?;
                if !supports_dtype(slot, dtype) {
                    return None;
                }
                Some(Some((shapes.get(slot)?.clone(), dtype)))
            })
            .collect::<Option<Vec<_>>>()?;
        let shape = |slot: usize| Some(inputs.get(slot)?.as_ref()?.0.as_slice());
        let [batch, queries, hidden] = *shape(0)? else {
            return None;
        };
        checked_dims(shape(0)?)?;
        if hidden % heads != 0 {
            return None;
        }
        let depth = hidden / heads;
        let key = shape(1)?;
        let value = shape(2)?;
        checked_dims(key)?;
        checked_dims(value)?;
        let (keys, value_depth, pretransposed) = match (key, value) {
            ([kb, k, kh], [vb, v, vh])
                if *kb == batch && *vb == batch && k == v && *kh == hidden && vh % heads == 0 =>
            {
                (*k, vh / heads, false)
            }
            ([kb, kh, k, kd], [vb, vh, v, vd])
                if *kb == batch
                    && *vb == batch
                    && *kh == heads
                    && kh == vh
                    && k == v
                    && *kd == depth =>
            {
                (*k, *vd, true)
            }
            _ => return None,
        };
        let value_hidden = heads.checked_mul(value_depth)?;
        let past = if has(6) {
            let [pb, ph, length, pd] = *shape(6)? else {
                return None;
            };
            if (pb, ph, pd) != (batch, heads, depth)
                || shape(7)? != [batch, heads, length, value_depth]
            {
                return None;
            }
            length
        } else {
            0
        };
        let total = keys.checked_add(past)?;
        let candidates = [
            vec![batch, queries, value_hidden],
            vec![batch, heads, total, depth],
            vec![batch, heads, total, value_depth],
            vec![batch, heads, queries, total],
        ];
        for dims in &candidates {
            checked_dims(dims)?;
        }
        if has(3) {
            let width = hidden.checked_mul(2)?.checked_add(value_hidden)?;
            if shape(3)? != [width] {
                return None;
            }
            checked_dims(&[width])?;
        }
        let (pad_mode, pad_words) = if has(4) {
            let (sizes, dtype) = inputs[4].as_ref()?;
            let words = usize::from(*dtype == DataType::Int64) + 1;
            let max_index = checked_dims(sizes)?
                .into_iter()
                .try_fold(words, |n, dim| n.checked_mul(dim as usize))?;
            if max_index > (i32::MAX - 3) as usize {
                return None;
            }
            let mode = if sizes == &[batch] {
                1
            } else if sizes == &[batch.checked_mul(3)?.checked_add(2)?] {
                2
            } else if sizes == &[batch, total] {
                3
            } else if sizes == &[batch, queries, total] {
                4
            } else {
                return None;
            };
            (mode, words as i32)
        } else {
            (0, 0)
        };
        let mask = if has(5) {
            let dims = shape(5)?;
            let [mb, mh, q, k] = *dims else {
                return None;
            };
            if (mb != 1 && mb != batch) || (mh != 1 && mh != heads) || q != queries || k != total {
                return None;
            }
            Some(checked_dims(dims)?.try_into().ok()?)
        } else {
            None
        };
        let mut output_flags = 0;
        let outputs = node
            .outputs
            .iter()
            .zip(candidates)
            .enumerate()
            .map(|(slot, (name, shape))| {
                name.as_ref().map(|_| {
                    output_flags |= 1 << slot;
                    shape
                })
            })
            .collect();
        let flags = i32::from(pretransposed) | (i32::from(has(3)) << 1) | (i32::from(causal) << 2);
        if scale == 0.0 {
            scale = 1.0 / (depth as f32).sqrt();
        }
        Some(Self {
            geometry: [
                batch as i32,
                heads as i32,
                queries as i32,
                keys as i32,
                past as i32,
                depth as i32,
                value_depth as i32,
                output_flags,
                flags,
                scale.to_bits() as i32,
                pad_mode,
                pad_words,
                filter.to_bits() as i32,
                0,
                0,
                0,
            ],
            mask,
            inputs,
            outputs,
        })
    }

    fn compile(&self, backend: Arc<Backend>) -> Result<MultiHeadAttentionKernel> {
        let mut error = [0; 1024];
        let mask = self
            .mask
            .as_ref()
            .map_or(std::ptr::null(), |shape| shape.as_ptr());
        // SAFETY: compilation borrows the live fixed-size geometry and optional mask arrays.
        let graph = unsafe {
            (backend.compile_multi_head_attention)(
                self.geometry.as_ptr(),
                mask,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        let handle =
            NonNull::new(graph).ok_or_else(|| diagnostic("compile MultiHeadAttention", &error))?;
        Ok(MultiHeadAttentionKernel {
            graph: DeviceGraph { handle, backend },
            inputs: self.inputs.clone(),
            outputs: self.outputs.clone(),
        })
    }
}

struct MultiHeadAttentionKernel {
    graph: DeviceGraph,
    inputs: Vec<Option<(Vec<usize>, DataType)>>,
    outputs: Vec<Option<Vec<usize>>>,
}

impl Kernel for MultiHeadAttentionKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let invalid = |slot: usize, port: &str| {
            EpError::KernelFailed(format!(
                "ML Drift MultiHeadAttention {port} {slot} must match its compiled dtype and shape in a dense host buffer"
            ))
        };
        let mut sources = Vec::with_capacity(self.inputs.len());
        for (slot, spec) in self.inputs.iter().enumerate() {
            let Some((shape, dtype)) = spec else {
                continue;
            };
            let view = inputs.get(slot).ok_or_else(|| invalid(slot, "input"))?;
            if view.is_absent()
                || view.dtype != *dtype
                || view.shape != shape
                || !view.is_contiguous()
                || !view.device.is_host_accessible()
            {
                return Err(invalid(slot, "input"));
            }
            // A zero-length past is represented by the same native graph as absent past.
            if slot >= 6 && shape[2] == 0 {
                continue;
            }
            let pointer = view.data_ptr::<u32>();
            if pointer.is_null() || !pointer.is_aligned() {
                return Err(invalid(slot, "input"));
            }
            sources.push(pointer.cast::<c_void>());
        }
        let mut destinations = Vec::with_capacity(self.outputs.len());
        for (slot, expected) in self.outputs.iter().enumerate() {
            let Some(shape) = expected else {
                continue;
            };
            let output = outputs
                .get_mut(slot)
                .ok_or_else(|| invalid(slot, "output"))?;
            let pointer = output.data_ptr_mut::<f32>();
            if output.is_absent()
                || output.dtype != DataType::Float32
                || output.shape != shape
                || !output.is_contiguous()
                || !output.device.is_host_accessible()
                || pointer.is_null()
                || !pointer.is_aligned()
            {
                return Err(invalid(slot, "output"));
            }
            destinations.push(pointer.cast());
        }
        let mut error = [0; 1024];
        // SAFETY: the validated dense buffers match the compiled graph ports and stay live.
        let status = unsafe {
            (self.graph.backend.run)(
                self.graph.handle.as_ptr(),
                sources.as_ptr(),
                destinations.as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(diagnostic("run MultiHeadAttention", &error));
        }
        Ok(())
    }
}
