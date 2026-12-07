use std::{
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node, Shape, as_static_shape};

use super::{
    Backend, DeviceGraph, checked_dims, diagnostic,
    word_buffer::{WordInput, with_word_output},
};

pub(super) type Compile =
    unsafe extern "C" fn(*const i32, *const i32, *const i32, *mut c_char, usize) -> *mut c_void;

pub(super) fn matches(node: &Node, opset: u64) -> bool {
    node.domain == "com.microsoft" && node.op_type == "PackedMultiHeadAttention" && opset == 1
}

fn failure(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift PackedMultiHeadAttention: {reason}"))
}

struct Attributes {
    heads: usize,
    scale: f32,
    packed: bool,
    bias: bool,
    mask: bool,
}

impl Attributes {
    fn parse(node: &Node) -> Result<Self> {
        if !(6..=7).contains(&node.inputs.len())
            || !matches!(node.outputs.as_slice(), [Some(_)])
            || [0, 4, 5]
                .into_iter()
                .any(|slot| node.inputs[slot].is_none())
            || node.inputs[1].is_some() != node.inputs[2].is_some()
        {
            return Err(failure(
                "requires QKV or matched separate Q, K and V, packing metadata and one output",
            ));
        }
        let mut heads = None;
        let mut scale = 0.0;
        for (name, attr) in &node.attributes {
            match name.as_str() {
                "num_heads" => {
                    heads = attr
                        .as_int()
                        .and_then(|value| usize::try_from(value).ok())
                        .filter(|&value| value > 0);
                }
                "scale" => {
                    scale = attr
                        .as_float()
                        .filter(|value| value.is_finite() && *value >= 0.0)
                        .ok_or_else(|| failure("scale must be finite and nonnegative"))?;
                }
                "mask_filter_value" if attr.as_float().is_some() => {
                    // Pads are absent from the segment score matrices. The
                    // padding fill cannot affect attention among real tokens.
                }
                _ => {
                    return Err(failure(format_args!(
                        "unsupported or malformed attribute {name}"
                    )));
                }
            }
        }
        Ok(Self {
            heads: heads.ok_or_else(|| failure("num_heads must be a positive integer"))?,
            scale,
            packed: node.inputs[1].is_none(),
            bias: node.inputs[3].is_some(),
            mask: node.inputs.get(6).is_some_and(Option::is_some),
        })
    }

    fn data_slots(&self) -> impl Iterator<Item = usize> {
        let packed = self.packed;
        let bias = self.bias;
        let mask = self.mask;
        [0, 1, 2, 3, 6].into_iter().filter(move |slot| match slot {
            1 | 2 => !packed,
            3 => bias,
            6 => mask,
            _ => true,
        })
    }

    fn geometry(&self, shapes: &[Vec<usize>], dtype: DataType) -> Result<Geometry> {
        let query = shapes
            .first()
            .map(Vec::as_slice)
            .ok_or_else(|| failure("query shape is missing"))?;
        let (tokens, depth, value_depth) = if self.packed {
            let [tokens, heads, 3, depth] = *query else {
                return Err(failure(
                    "packed QKV must have shape [tokens,heads,3,head_size]",
                ));
            };
            if heads != self.heads || depth == 0 {
                return Err(failure(
                    "packed QKV heads must match num_heads and head_size must be positive",
                ));
            }
            (tokens, depth, depth)
        } else {
            let [tokens, hidden] = *query else {
                return Err(failure("separate query must have shape [tokens,hidden]"));
            };
            let [v_tokens, v_hidden] = *shapes[2] else {
                return Err(failure("separate value must have shape [tokens,v_hidden]"));
            };
            if query != &shapes[1]
                || tokens != v_tokens
                || hidden == 0
                || v_hidden == 0
                || hidden % self.heads != 0
                || v_hidden % self.heads != 0
            {
                return Err(failure(
                    "Q/K geometry must match, with equal Q/K/V token counts and positive widths divisible by num_heads",
                ));
            }
            (tokens, hidden / self.heads, v_hidden / self.heads)
        };
        let [batch, padded] = *shapes[4] else {
            return Err(failure(
                "token_offset must have shape [batch,padded_sequence]",
            ));
        };
        if batch
            .checked_add(1)
            .is_none_or(|length| shapes[5] != [length])
            || batch
                .checked_mul(padded)
                .is_none_or(|count| tokens > count || count > (i32::MAX - 3) as usize)
            || padded > (i32::MAX - 3) as usize
        {
            return Err(failure(
                "cumulative_sequence_length and token_offset geometry do not cover the packed token count",
            ));
        }

        let q_hidden = self.heads.checked_mul(depth);
        let v_hidden = self.heads.checked_mul(value_depth);
        let (Some(q_hidden), Some(v_hidden)) = (q_hidden, v_hidden) else {
            return Err(failure("head dimensions overflow"));
        };
        if self.bias {
            let total = q_hidden
                .checked_mul(2)
                .and_then(|size| size.checked_add(v_hidden));
            if total.is_none_or(|width| shapes.get(3).is_none_or(|shape| shape != &[width])) {
                return Err(failure(
                    "projection bias must contain the concatenated Q, K and V widths",
                ));
            }
        }
        let mask = if self.mask {
            let Some([mb, mh, mq, mk]) = shapes.get(6).map(Vec::as_slice) else {
                return Err(failure(
                    "attention_bias must have shape [batch|1,heads|1,padded,padded]",
                ));
            };
            if (*mb != 1 && *mb != batch)
                || (*mh != 1 && *mh != self.heads)
                || *mq != padded
                || *mk != padded
            {
                return Err(failure(
                    "attention_bias dimensions must match the padded sequence and broadcast over batch and heads",
                ));
            }
            Some([*mb, *mh, *mq, *mk])
        } else {
            None
        };
        let limit = (i32::MAX - 3) as usize;
        for slot in self.data_slots() {
            let shape = &shapes[slot];
            if !shape.contains(&0) && checked_dims(shape).is_none() {
                return Err(failure(format_args!(
                    "input {slot} dimensions exceed GPU indexing limits: {shape:?}"
                )));
            }
        }
        if [
            tokens,
            batch,
            padded,
            self.heads,
            depth,
            value_depth,
            v_hidden,
        ]
        .into_iter()
        .any(|n| n > limit)
            || tokens
                .checked_mul(v_hidden)
                .is_none_or(|count| count > limit)
        {
            return Err(failure("attention geometry exceeds the GPU limit"));
        }

        let scale = if self.scale == 0.0 {
            1.0 / (depth as f32).sqrt()
        } else {
            self.scale
        };
        let flags = i32::from(self.packed) | (i32::from(self.bias) << 1);
        Ok(Geometry {
            descriptor: [
                tokens as i32,
                self.heads as i32,
                depth as i32,
                value_depth as i32,
                batch as i32,
                padded as i32,
                flags,
                scale.to_bits() as i32,
                match dtype {
                    DataType::Float16 => 1,
                    DataType::BFloat16 => 2,
                    _ => 0,
                },
            ],
            mask: mask.map(|shape| shape.map(|extent| extent as i32)),
            output: [tokens, v_hidden],
        })
    }

    fn check_dtypes(&self, dtypes: &[DataType]) -> Result<DataType> {
        let dtype = *dtypes
            .first()
            .ok_or_else(|| failure("QKV input type is missing"))?;
        let supported = dtype == DataType::Float32
            || (matches!(dtype, DataType::Float16 | DataType::BFloat16)
                && cfg!(target_endian = "little"));
        if !supported
            || self
                .data_slots()
                .any(|slot| dtypes.get(slot) != Some(&dtype))
            || dtypes.get(4..6) != Some(&[DataType::Int32, DataType::Int32])
        {
            return Err(failure(
                "Q/K/V and optional biases must share FP32, FP16 or BF16; token_offset and cumulative_sequence_length must be INT32",
            ));
        }
        Ok(dtype)
    }
}

#[derive(PartialEq, Eq)]
struct Geometry {
    descriptor: [i32; 9],
    mask: Option<[i32; 4]>,
    output: [usize; 2],
}

pub(super) fn admit(node: &Node, shapes: &[Shape], dtypes: &[DataType]) -> Result<()> {
    let attrs = Attributes::parse(node)?;
    let dtype = attrs.check_dtypes(dtypes)?;
    if shapes.len() < node.inputs.len()
        || shapes[0].len() != if attrs.packed { 4 } else { 2 }
        || (!attrs.packed && (shapes[1].len() != 2 || shapes[2].len() != 2))
        || (attrs.bias && shapes[3].len() != 1)
        || shapes[4].len() != 2
        || shapes[5].len() != 1
        || (attrs.mask && shapes[6].len() != 4)
    {
        return Err(failure(
            "invalid geometry for QKV, packing metadata or optional biases",
        ));
    }
    if let Some(concrete) = shapes
        .iter()
        .map(|shape| as_static_shape(shape))
        .collect::<Option<Vec<_>>>()
    {
        attrs.geometry(&concrete, dtype)?;
    }
    Ok(())
}

pub(super) fn prepare(node: &Node, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
    Ok(Box::new(PackedAttention {
        attrs: Attributes::parse(node)?,
        backend,
        compiled: Mutex::new(None),
    }))
}

struct PackedAttention {
    attrs: Attributes,
    backend: Arc<Backend>,
    compiled: Mutex<Option<(Geometry, Vec<i32>, DeviceGraph)>>,
}

fn read_metadata<'a>(view: &'a TensorView<'_>, name: &str) -> Result<&'a [i32]> {
    if view.byte_size() == 0 {
        return Ok(&[]);
    }
    let pointer = view.data_ptr::<i32>();
    if pointer.is_null() || !pointer.is_aligned() {
        return Err(failure(format_args!(
            "{name} requires aligned dense INT32 data"
        )));
    }
    // SAFETY: the caller validated contiguous host INT32 storage and its bounds.
    Ok(unsafe { std::slice::from_raw_parts(pointer, view.byte_size() / size_of::<i32>()) })
}

impl Kernel for PackedAttention {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let [output] = outputs else {
            return Err(failure("expected exactly one output"));
        };
        if !(6..=7).contains(&inputs.len()) || (self.attrs.mask && inputs.len() != 7) {
            return Err(failure("required input slots are missing"));
        }
        let dtypes = inputs.iter().map(|view| view.dtype).collect::<Vec<_>>();
        let dtype = self.attrs.check_dtypes(&dtypes)?;
        let shapes = inputs
            .iter()
            .map(|view| view.shape.to_vec())
            .collect::<Vec<_>>();
        let geometry = self.attrs.geometry(&shapes, dtype)?;
        for slot in self.attrs.data_slots().chain([4, 5]) {
            let view = &inputs[slot];
            if view.is_absent() || !view.is_contiguous() || !view.device.is_host_accessible() {
                return Err(failure(format_args!(
                    "input {slot} requires a dense host tensor"
                )));
            }
            view.validate()?;
        }
        if output.is_absent()
            || !output.is_contiguous()
            || !output.device.is_host_accessible()
            || output.dtype != dtype
            || output.shape != geometry.output
        {
            return Err(failure(format_args!(
                "output must be dense host {dtype:?} with shape {:?}",
                geometry.output
            )));
        }
        output.validate()?;
        let cumulative = read_metadata(&inputs[5], "cumulative_sequence_length")?;
        let offsets = read_metadata(&inputs[4], "token_offset")?;
        let [tokens, _, _, _, _, padded, _, _, _] = geometry.descriptor;
        if cumulative.first() != Some(&0) || cumulative.last() != Some(&tokens) {
            return Err(failure(format_args!(
                "cumulative_sequence_length must start at 0 and end at {tokens}"
            )));
        }
        let mut lengths = Vec::with_capacity(cumulative.len() - 1);
        for (batch, positions) in cumulative.windows(2).enumerate() {
            let start = positions[0];
            let end = positions[1];
            if start < 0 || end < start || end > tokens || end - start > padded {
                return Err(failure(format_args!(
                    "sequence {batch} range {start}..{end} must be monotonic and fit its {padded} padded positions"
                )));
            }
            let length = end - start;
            if length != 0
                && checked_dims(&[self.attrs.heads, length as usize, length as usize]).is_none()
            {
                return Err(failure(format_args!(
                    "sequence {batch} score matrix exceeds GPU limits"
                )));
            }
            for (local, &offset) in offsets[start as usize..end as usize].iter().enumerate() {
                let expected = batch * padded as usize + local;
                if offset != expected as i32 {
                    return Err(failure(format_args!(
                        "token_offset[{}]={offset} must be {expected} for right-padded sequence {batch}",
                        start as usize + local
                    )));
                }
            }
            lengths.push(length);
        }
        if tokens == 0 {
            return Ok(());
        }

        let mut error = [0; 1024];
        let mut compiled = self
            .compiled
            .lock()
            .map_err(|_| failure("compiled graph cache lock was poisoned"))?;
        let graph = match compiled.as_ref() {
            Some((cached, segments, graph)) if cached == &geometry && segments == &lengths => graph,
            _ => {
                let mask = geometry
                    .mask
                    .as_ref()
                    .map_or(std::ptr::null(), |shape| shape.as_ptr());
                // SAFETY: the metadata arrays match the declared batch and remain live for compilation.
                let handle = unsafe {
                    (self.backend.compile_packed_attention)(
                        geometry.descriptor.as_ptr(),
                        lengths.as_ptr(),
                        mask,
                        error.as_mut_ptr(),
                        error.len(),
                    )
                };
                &compiled
                    .insert((
                        geometry,
                        lengths,
                        DeviceGraph {
                            backend: Arc::clone(&self.backend),
                            handle: NonNull::new(handle).ok_or_else(|| {
                                diagnostic("compile PackedMultiHeadAttention", &error)
                            })?,
                        },
                    ))
                    .2
            }
        };
        let data = self
            .attrs
            .data_slots()
            .map(|slot| {
                let input = &inputs[slot];
                // SAFETY: all shader inputs are nonempty validated dense host views.
                let bytes = unsafe {
                    std::slice::from_raw_parts(input.data_ptr::<u8>(), input.byte_size())
                };
                WordInput::new(bytes)
            })
            .collect::<Vec<_>>();
        let sources = data
            .iter()
            .map(|input| input.as_ptr().cast())
            .collect::<Vec<_>>();
        let run = |destination: *mut u32| {
            // SAFETY: all buffers match the native ports and remain live for synchronous dispatch.
            let status = unsafe {
                (graph.backend.run)(
                    graph.handle.as_ptr(),
                    sources.as_ptr(),
                    [destination.cast()].as_ptr(),
                    error.as_mut_ptr(),
                    error.len(),
                )
            };
            if status == 0 {
                Ok(())
            } else {
                Err(diagnostic("execute PackedMultiHeadAttention", &error))
            }
        };
        // SAFETY: the output is writable, dense, and disjoint from the input buffers.
        unsafe { with_word_output(output.data_ptr_mut::<u8>(), output.byte_size(), run) }
    }
}
