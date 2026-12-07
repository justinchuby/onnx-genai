use std::{
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::Arc,
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node};

use super::{Backend, DeviceGraph, bhwc, checked_dims, diagnostic};

pub(super) type Compile =
    unsafe extern "C" fn(*const i32, *const i32, *mut c_char, usize) -> *mut c_void;

pub(super) struct Attention<'a> {
    inputs: &'a [Vec<usize>],
    outputs: Vec<Vec<usize>>,
    geometry: [i32; 16],
    mask: Option<[i32; 4]>,
    has_past: bool,
    external_cache: bool,
}

impl<'a> Attention<'a> {
    pub(super) fn parse(node: &Node, opset: u64, inputs: &'a [Vec<usize>]) -> Option<Self> {
        if node.op_type != "Attention"
            || !node.is_default_domain()
            || opset < 23
            || !matches!(
                node.outputs.as_slice(),
                [Some(_)] | [Some(_), Some(_), Some(_)]
            )
        {
            return None;
        }
        let [Some(_), Some(_), Some(_), ..] = node.inputs.as_slice() else {
            return None;
        };
        if node.inputs.len() > 7 {
            return None;
        }
        let mask_present = node.inputs.get(3).is_some_and(Option::is_some);
        let has_past = node.inputs.get(4).is_some_and(Option::is_some);
        let external_cache = node.inputs.get(6).is_some_and(Option::is_some);
        if has_past != node.inputs.get(5).is_some_and(Option::is_some)
            || (external_cache && (opset < 24 || has_past || node.outputs.len() != 1))
        {
            return None;
        }

        let mut q_heads = None;
        let mut kv_heads = None;
        let mut causal = false;
        let mut scale = None;
        let mut softcap = 0.0f32;
        for (name, value) in &node.attributes {
            match name.as_str() {
                "q_num_heads" => q_heads = Some(usize::try_from(value.as_int()?).ok()?),
                "kv_num_heads" => kv_heads = Some(usize::try_from(value.as_int()?).ok()?),
                "is_causal" if matches!(value.as_int(), Some(0 | 1)) => {
                    causal = value.as_int()? == 1
                }
                "scale" => scale = Some(value.as_float()?),
                "softcap" => softcap = value.as_float()?,
                "softmax_precision" if matches!(value.as_int(), Some(0 | 1)) => {}
                "qk_matmul_output_mode" if value.as_int() == Some(0) => {}
                _ => return None,
            }
        }
        let [query, key, value, ..] = inputs else {
            return None;
        };
        let sequence_first = query.len() == 3;
        let resolve = |shape: &[usize], configured: Option<usize>| -> Option<[usize; 4]> {
            checked_dims(shape)?;
            match shape {
                [batch, heads, seq, depth] if !sequence_first && configured.is_none() => {
                    Some([*batch, *heads, *seq, *depth])
                }
                [batch, seq, hidden] if sequence_first => {
                    let heads =
                        configured.filter(|&count| count > 0 && hidden.is_multiple_of(count))?;
                    Some([*batch, heads, *seq, hidden / heads])
                }
                _ => None,
            }
        };
        let [batch, qh, qseq, depth] = resolve(query, q_heads)?;
        let [kb, kvh, kseq, kd] = resolve(key, kv_heads)?;
        let [vb, vh, vseq, vd] = resolve(value, kv_heads)?;
        if kb != batch || vb != batch || vh != kvh || vseq != kseq || kd != depth || qh % kvh != 0 {
            return None;
        }

        let past = if has_past {
            let [pb, ph, seq, pd] = inputs.get(4)?.as_slice() else {
                return None;
            };
            if *pb != batch
                || *ph != kvh
                || *pd != depth
                || inputs.get(5)?.as_slice() != [batch, kvh, *seq, vd]
            {
                return None;
            }
            *seq
        } else {
            0
        };
        if external_cache && inputs.get(6)?.as_slice() != [batch] {
            return None;
        }
        let total = kseq.checked_add(past)?;
        checked_dims(&[batch, kvh, total, depth])?;
        checked_dims(&[batch, kvh, total, vd])?;
        let score_shape = [batch, qh, qseq, total];
        checked_dims(&score_shape)?;
        let mask = if mask_present {
            let dims = bhwc(inputs.get(3)?)?;
            if !dims
                .iter()
                .zip(score_shape)
                .enumerate()
                .all(|(axis, (&actual, extent))| {
                    actual == 1
                        || actual as usize == extent
                        || (axis == 3 && (actual as usize) < extent)
                })
            {
                return None;
            }
            Some(dims)
        } else {
            None
        };

        let present = node.outputs.len() == 3;
        let mut outputs = vec![if sequence_first {
            vec![batch, qseq, qh.checked_mul(vd)?]
        } else {
            vec![batch, qh, qseq, vd]
        }];
        checked_dims(&outputs[0])?;
        if present {
            outputs.push(vec![batch, kvh, total, depth]);
            outputs.push(vec![batch, kvh, total, vd]);
        }
        let scale = scale.unwrap_or(0.0);
        if !scale.is_finite() || scale < 0.0 || !softcap.is_finite() || softcap < 0.0 {
            return None;
        }
        let scale = if scale == 0.0 {
            1.0 / (depth as f32).sqrt()
        } else {
            scale
        };
        let flags = i32::from(causal)
            | (i32::from(present) << 1)
            | (i32::from(sequence_first) << 2)
            | (i32::from(external_cache) << 3);
        Some(Self {
            inputs,
            outputs,
            mask,
            has_past,
            external_cache,
            geometry: [
                batch as i32,
                qh as i32,
                kvh as i32,
                qseq as i32,
                kseq as i32,
                past as i32,
                depth as i32,
                vd as i32,
                flags,
                scale.to_bits() as i32,
                softcap.to_bits() as i32,
                i32::from(mask_present && inputs[3].is_empty()),
                0,
                -1,
                0,
                0,
            ],
        })
    }

    pub(super) fn supports(&self, types: &[DataType]) -> bool {
        matches!(
            types,
            [DataType::Float32, DataType::Float32, DataType::Float32, ..]
        ) && (self.mask.is_none()
            || matches!(types.get(3), Some(DataType::Bool | DataType::Float32)))
            && (!self.has_past || types.get(4..6) == Some(&[DataType::Float32, DataType::Float32]))
            && (!self.external_cache || types.get(6) == Some(&DataType::Int64))
    }

    pub(super) fn compile(self, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
        let mut error = [0; 1024];
        let mask = self
            .mask
            .as_ref()
            .map_or(std::ptr::null(), |dims| dims.as_ptr());
        // SAFETY: the geometry and optional mask descriptors remain live for compilation.
        let handle = unsafe {
            (backend.compile_attention)(
                self.geometry.as_ptr(),
                mask,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        Ok(Box::new(AttentionKernel {
            graph: DeviceGraph {
                handle: NonNull::new(handle)
                    .ok_or_else(|| diagnostic("compile Attention", &error))?,
                backend,
            },
            inputs: self.inputs.to_vec(),
            outputs: self.outputs,
            mask: self.mask.is_some(),
            has_past: self.has_past,
            past: self.geometry[5] as usize,
            external_cache: self.external_cache,
            cache_length: self.geometry[4],
        }))
    }
}

struct AttentionKernel {
    graph: DeviceGraph,
    inputs: Vec<Vec<usize>>,
    outputs: Vec<Vec<usize>>,
    mask: bool,
    has_past: bool,
    past: usize,
    external_cache: bool,
    cache_length: i32,
}

impl Kernel for AttentionKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let invalid = || {
            EpError::KernelFailed(
            "ML Drift Attention requires dense host FP32 activations, caches and outputs, and an optional boolean or FP32 mask".into()
        )
        };
        let input = |index: usize| {
            let view = inputs.get(index)?;
            (view.shape == self.inputs.get(index)?.as_slice()
                && view.is_contiguous()
                && view.device.is_host_accessible()
                && !view.is_absent())
            .then_some(view)
        };
        let mut sources = Vec::with_capacity(6);
        let bind_float = |index| {
            let view = input(index)
                .filter(|view| view.dtype == DataType::Float32)
                .ok_or_else(invalid)?;
            let pointer = view.data_ptr::<f32>();
            if pointer.is_null() || !pointer.is_aligned() {
                return Err(invalid());
            }
            Ok(pointer.cast::<c_void>())
        };
        for index in 0..3 {
            sources.push(bind_float(index)?);
        }
        let mask_bias;
        if self.mask {
            let mask = input(3).ok_or_else(invalid)?;
            match mask.dtype {
                DataType::Float32 => sources.push(bind_float(3)?),
                DataType::Bool => {
                    let pointer = mask.data_ptr::<u8>();
                    if pointer.is_null() {
                        return Err(invalid());
                    }
                    // SAFETY: each element of the validated dense boolean view is one byte.
                    let values =
                        unsafe { std::slice::from_raw_parts(pointer, mask.shape.iter().product()) };
                    mask_bias = values
                        .iter()
                        .map(|&value| if value == 0 { f32::NEG_INFINITY } else { 0.0 })
                        .collect::<Vec<_>>();
                    sources.push(mask_bias.as_ptr().cast());
                }
                _ => return Err(invalid()),
            }
        }
        if self.has_past {
            for index in 4..6 {
                if self.past > 0 {
                    sources.push(bind_float(index)?);
                } else {
                    input(index)
                        .filter(|view| view.dtype == DataType::Float32)
                        .ok_or_else(invalid)?;
                }
            }
        }
        let lengths;
        if self.external_cache {
            let view = input(6)
                .filter(|view| view.dtype == DataType::Int64)
                .ok_or_else(invalid)?;
            let pointer = view.data_ptr::<i64>();
            if pointer.is_null() || !pointer.is_aligned() {
                return Err(invalid());
            }
            // SAFETY: the validated dense INT64 vector has one entry per batch.
            let raw = unsafe { std::slice::from_raw_parts(pointer, view.shape[0]) };
            lengths = raw.iter().enumerate().map(|(index, &length)| {
                if (0..=i64::from(self.cache_length)).contains(&length) {
                    Ok(length as i32)
                } else {
                    Err(EpError::KernelFailed(format!(
                        "ML Drift Attention nonpad_kv_seqlen[{index}]={length} must be in 0..={}",
                        self.cache_length,
                    )))
                }
            }).collect::<Result<Vec<_>>>()?;
            sources.push(lengths.as_ptr().cast());
        }
        if outputs.len() != self.outputs.len() {
            return Err(invalid());
        }
        let mut destinations = Vec::with_capacity(outputs.len());
        for (output, expected) in outputs.iter_mut().zip(&self.outputs) {
            let pointer = output.data_ptr_mut::<f32>();
            if output.shape != expected
                || output.dtype != DataType::Float32
                || !output.is_contiguous()
                || !output.device.is_host_accessible()
                || output.is_absent()
                || pointer.is_null()
                || !pointer.is_aligned()
            {
                return Err(invalid());
            }
            destinations.push(pointer.cast());
        }
        let mut error = [0; 1024];
        // SAFETY: dense input and output buffers match the compiled ports and remain live.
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
            return Err(diagnostic("execute Attention", &error));
        }
        Ok(())
    }
}
