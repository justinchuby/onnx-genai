use std::{
    ffi::c_void,
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node};

use super::{Backend, DeviceGraph, checked_dims, diagnostic};

pub(super) struct GroupQueryAttention<'a> {
    inputs: &'a [Vec<usize>],
    geometry: [i32; 16],
    packed: bool,
    has_past: bool,
}

impl<'a> GroupQueryAttention<'a> {
    pub(super) fn parse(node: &Node, opset: u64, inputs: &'a [Vec<usize>]) -> Option<Self> {
        if node.op_type != "GroupQueryAttention"
            || node.domain != "com.microsoft"
            || opset != 1
            || !matches!(node.outputs.as_slice(), [Some(_), Some(_), Some(_)])
        {
            return None;
        }
        let [
            Some(_),
            key,
            value,
            past_key,
            past_value,
            Some(_),
            Some(_),
            tail @ ..,
        ] = node.inputs.as_slice()
        else {
            return None;
        };
        if key.is_some() != value.is_some()
            || past_key.is_some() != past_value.is_some()
            || tail.iter().any(Option::is_some)
        {
            return None;
        }
        let packed = key.is_none();
        let has_past = past_key.is_some();
        let mut heads = None;
        let mut kv_heads = None;
        let mut window = -1;
        let mut scale = 0.0f32;
        let mut softcap = 0.0f32;
        for (name, attr) in &node.attributes {
            let positive = || usize::try_from(attr.as_int()?).ok().filter(|&n| n > 0);
            match name.as_str() {
                "num_heads" => heads = positive(),
                "kv_num_heads" => kv_heads = positive(),
                "local_window_size" => window = i32::try_from(attr.as_int()?).ok()?,
                "scale" => scale = attr.as_float()?,
                "softcap" => softcap = attr.as_float()?,
                "do_rotary" | "rotary_interleaved" | "output_qk" if attr.as_int() == Some(0) => {}
                _ => return None,
            }
        }
        let (heads, kv_heads) = (heads?, kv_heads?);
        if heads % kv_heads != 0
            || (window != -1 && window <= 0)
            || !softcap.is_finite()
            || softcap < 0.0
            || !scale.is_finite()
            || scale < 0.0
        {
            return None;
        }
        let [batch, queries, hidden] = inputs.first()?.as_slice() else {
            return None;
        };
        checked_dims(&[*batch, *queries, *hidden])?;
        let packed_heads = if packed {
            heads.checked_add(2_usize.checked_mul(kv_heads)?)?
        } else {
            heads
        };
        if !hidden.is_multiple_of(packed_heads) {
            return None;
        }
        let depth = hidden / packed_heads;
        let keys = if packed {
            *queries
        } else {
            let [kb, keys, width] = inputs.get(1)?.as_slice() else {
                return None;
            };
            if *kb != *batch
                || *width != kv_heads.checked_mul(depth)?
                || inputs.get(1)? != inputs.get(2)?
            {
                return None;
            }
            checked_dims(inputs.get(1)?)?;
            *keys
        };
        let past = if has_past {
            let [pb, ph, past, pd] = inputs.get(3)?.as_slice() else {
                return None;
            };
            if *pb != *batch
                || *ph != kv_heads
                || *pd != depth
                || inputs.get(3)? != inputs.get(4)?
            {
                return None;
            }
            if *past > 0 {
                checked_dims(inputs.get(3)?)?;
            }
            *past
        } else {
            0
        };
        let lengths_shape = inputs.get(5)?.as_slice();
        if lengths_shape != [*batch]
            && lengths_shape != [*batch, 1]
            && !(lengths_shape.is_empty() && *batch == 1)
        {
            return None;
        }
        if !matches!(inputs.get(6)?.as_slice(), [] | [1]) {
            return None;
        }
        let flags = 1 | 2 | 4 | 8 | 16 | (i32::from(packed) << 5);
        let scale = if scale == 0.0 {
            1.0 / (depth as f32).sqrt()
        } else {
            scale
        };
        Some(Self {
            inputs,
            packed,
            has_past,
            geometry: [
                *batch as i32,
                heads as i32,
                kv_heads as i32,
                *queries as i32,
                keys as i32,
                past as i32,
                depth as i32,
                depth as i32,
                flags,
                scale.to_bits() as i32,
                softcap.to_bits() as i32,
                0,
                0,
                window,
                0,
                0,
            ],
        })
    }

    pub(super) fn supports(&self, types: &[DataType]) -> bool {
        types.first() == Some(&DataType::Float32)
            && (self.packed || types.get(1..3) == Some(&[DataType::Float32; 2]))
            && (!self.has_past || types.get(3..5) == Some(&[DataType::Float32; 2]))
            && types.get(5) == Some(&DataType::Int32)
            && matches!(types.get(6), Some(DataType::Int32 | DataType::Int64))
    }

    pub(super) fn prepare(self, backend: Arc<Backend>) -> Box<dyn Kernel> {
        Box::new(GroupQueryKernel {
            backend,
            inputs: self.inputs.to_vec(),
            geometry: self.geometry,
            packed: self.packed,
            has_past: self.has_past,
            compiled: Mutex::new(None),
        })
    }
}

struct GroupQueryKernel {
    backend: Arc<Backend>,
    inputs: Vec<Vec<usize>>,
    geometry: [i32; 16],
    packed: bool,
    has_past: bool,
    compiled: Mutex<Option<(usize, DeviceGraph)>>,
}

impl Kernel for GroupQueryKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let invalid = || {
            EpError::KernelFailed(
            "ML Drift GroupQueryAttention requires dense host FP32 activations, FP32 caches and integer sequence lengths".into()
        )
        };
        let input = |index: usize, dtype| {
            let view = inputs.get(index)?;
            (view.dtype == dtype
                && view.shape == self.inputs.get(index)?.as_slice()
                && view.is_contiguous()
                && view.device.is_host_accessible()
                && !view.is_absent())
            .then_some(view)
        };
        let float = |index| {
            let pointer = input(index, DataType::Float32)
                .ok_or_else(invalid)?
                .data_ptr::<f32>();
            if pointer.is_null() || !pointer.is_aligned() {
                return Err(invalid());
            }
            Ok(pointer.cast::<c_void>())
        };
        let mut sources = vec![float(0)?];
        if !self.packed {
            sources.push(float(1)?);
            sources.push(float(2)?);
        }
        let [batch, heads, kv_heads, queries, keys, past, depth] = self.geometry[..7] else {
            unreachable!("GroupQueryAttention has a fixed geometry descriptor")
        };
        if self.has_past {
            for index in 3..5 {
                if past > 0 {
                    sources.push(float(index)?);
                } else {
                    input(index, DataType::Float32).ok_or_else(invalid)?;
                }
            }
        }
        let total_dtype = inputs.get(6).ok_or_else(invalid)?.dtype;
        let total = input(6, total_dtype).ok_or_else(invalid)?;
        let total_ptr = total.data_ptr::<u8>();
        if total_ptr.is_null() {
            return Err(invalid());
        }
        // SAFETY: the checked host view holds one element of total_dtype.
        let total = unsafe {
            match total_dtype {
                DataType::Int32 => i64::from(total_ptr.cast::<i32>().read_unaligned()),
                DataType::Int64 => total_ptr.cast::<i64>().read_unaligned(),
                _ => return Err(invalid()),
            }
        };
        let length_ptr = input(5, DataType::Int32)
            .ok_or_else(invalid)?
            .data_ptr::<i32>();
        if length_ptr.is_null() || !length_ptr.is_aligned() {
            return Err(invalid());
        }
        // SAFETY: the checked sequence-length view contains one contiguous INT32 entry per batch.
        let lengths = unsafe { std::slice::from_raw_parts(length_ptr, batch as usize) };
        let totals = lengths.iter().enumerate().map(|(index, &last)| {
            let count = i64::from(last) + 1;
            let minimum = i64::from(keys.max(queries));
            let maximum = i64::from(past) + i64::from(keys);
            if (minimum..=maximum).contains(&count) && count <= i64::from(i32::MAX) {
                Ok(count as i32)
            } else {
                Err(EpError::KernelFailed(format!(
                    "ML Drift GroupQueryAttention seqlens_k[{index}]={last} implies {count} tokens, expected {minimum}..={maximum}"
                )))
            }
        }).collect::<Result<Vec<_>>>()?;
        if totals.iter().copied().max().map(i64::from) != Some(total) {
            return Err(EpError::KernelFailed(format!(
                "ML Drift GroupQueryAttention total_sequence_length {total} must equal max(seqlens_k + 1)"
            )));
        }
        sources.push(totals.as_ptr().cast());
        let capacity = total.max(i64::from(past)) as usize;
        let y_shape = [batch as usize, queries as usize, (heads * depth) as usize];
        let cache_shape = [batch as usize, kv_heads as usize, capacity, depth as usize];
        let [y, k, v] = outputs else {
            return Err(invalid());
        };
        let mut destinations = Vec::with_capacity(3);
        for (output, shape) in [
            (y, y_shape.as_slice()),
            (k, &cache_shape),
            (v, &cache_shape),
        ] {
            let pointer = output.data_ptr_mut::<f32>();
            if output.shape != shape
                || output.dtype != DataType::Float32
                || !output.is_contiguous()
                || output.is_absent()
                || !output.device.is_host_accessible()
                || pointer.is_null()
                || !pointer.is_aligned()
            {
                return Err(invalid());
            }
            destinations.push(pointer.cast::<c_void>());
        }
        let mut compiled = self.compiled.lock().map_err(|_| {
            EpError::KernelFailed(
                "ML Drift GroupQueryAttention compiled graph lock is poisoned".into(),
            )
        })?;
        let mut error = [0; 1024];
        if compiled
            .as_ref()
            .is_none_or(|(bound, _)| *bound != capacity)
        {
            let mut geometry = self.geometry;
            geometry[12] = capacity as i32;
            // SAFETY: the descriptor is live and this operator does not accept an additive mask.
            let handle = unsafe {
                (self.backend.compile_attention)(
                    geometry.as_ptr(),
                    std::ptr::null(),
                    error.as_mut_ptr(),
                    error.len(),
                )
            };
            *compiled = Some((
                capacity,
                DeviceGraph {
                    handle: NonNull::new(handle)
                        .ok_or_else(|| diagnostic("compile GroupQueryAttention", &error))?,
                    backend: Arc::clone(&self.backend),
                },
            ));
        }
        let (_, graph) = compiled.as_ref().ok_or_else(invalid)?;
        // SAFETY: all dense buffers match the validated compiled ports for this capacity.
        let status = unsafe {
            (graph.backend.run)(
                graph.handle.as_ptr(),
                sources.as_ptr(),
                destinations.as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(diagnostic("execute GroupQueryAttention", &error));
        }
        Ok(())
    }
}
