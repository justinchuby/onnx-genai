use std::{
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node, Shape};

use super::{
    Backend, DeviceGraph, checked_dims, diagnostic,
    word_buffer::{WordInput, with_word_output},
};

pub(super) type Compile = unsafe extern "C" fn(*const i32, *mut c_char, usize) -> *mut c_void;

pub(super) fn is_multimodal(node: &Node, opset: u64) -> bool {
    node.op_type == "MRotaryEmbedding" && node.domain == "com.microsoft" && opset == 1
}

struct RotaryAttributes {
    heads: usize,
    rotary: usize,
    interleaved: bool,
    layout: i32,
    sections: Option<[i32; 3]>,
    scale: f32,
}

impl RotaryAttributes {
    fn parse(node: &Node, multimodal: bool) -> Option<Self> {
        let mut attrs = Self {
            heads: 0,
            rotary: 0,
            interleaved: false,
            layout: 0,
            sections: None,
            scale: 1.0,
        };
        for (name, attr) in &node.attributes {
            match name.as_str() {
                "num_heads" => attrs.heads = usize::try_from(attr.as_int()?).ok()?,
                "rotary_embedding_dim" => attrs.rotary = usize::try_from(attr.as_int()?).ok()?,
                "interleaved" if matches!(attr.as_int(), Some(0 | 1)) => {
                    attrs.interleaved = attr.as_int()? == 1
                }
                "mrope_layout" if multimodal && matches!(attr.as_int(), Some(0 | 1)) => {
                    attrs.layout = attr.as_int()? as i32
                }
                "mrope_section" if multimodal => {
                    let &[t, h, w] = attr.as_ints()? else {
                        return None;
                    };
                    let [t, h, w] = [
                        i32::try_from(t).ok()?,
                        i32::try_from(h).ok()?,
                        i32::try_from(w).ok()?,
                    ];
                    if t < 0 || h < 0 || w < 0 {
                        return None;
                    }
                    attrs.sections = Some([t, h, w]);
                }
                "scale" if multimodal => attrs.scale = attr.as_float()?,
                "is_packed_batching" if multimodal && attr.as_int() == Some(0) => {}
                _ => return None,
            }
        }
        if multimodal {
            let sections = attrs.sections?;
            let half = sections.into_iter().map(i64::from).sum::<i64>();
            if half <= 0
                || half > i64::from(i32::MAX) / 2
                || !attrs.scale.is_finite()
                || (attrs.rotary > 0 && (attrs.heads == 0 || attrs.rotary != 2 * half as usize))
            {
                return None;
            }
        }
        Some(attrs)
    }
}

fn multimodal_storage(dtype: DataType) -> Option<i32> {
    match dtype {
        DataType::Float32 => Some(0),
        DataType::Float16 if cfg!(target_endian = "little") => Some(1),
        DataType::BFloat16 if cfg!(target_endian = "little") => Some(2),
        _ => None,
    }
}

pub(super) fn admit_multimodal(node: &Node, shapes: &[Shape], dtypes: &[DataType]) -> Result<()> {
    let failure = || {
        EpError::KernelFailed(
        "ML Drift MRotaryEmbedding requires rank-3 or rank-4 FP32, FP16 or BF16 activations, INT64 [3,B,S] positions, matching rank-2 caches, and three nonnegative sections covering an even rotary dimension".into(),
    )
    };
    let ([activation, positions, cos, sin], [dtype, DataType::Int64, cos_dtype, sin_dtype]) =
        (shapes, dtypes)
    else {
        return Err(failure());
    };
    if multimodal_storage(*dtype).is_none() || dtype != cos_dtype || dtype != sin_dtype {
        return Err(failure());
    }
    let attrs = RotaryAttributes::parse(node, true).ok_or_else(failure)?;
    if !matches!(node.inputs.as_slice(), [Some(_), Some(_), Some(_), Some(_)])
        || !matches!(node.outputs.as_slice(), [Some(_)])
        || positions.len() != 3
        || cos.len() != 2
        || sin.len() != 2
        || positions[0].as_static().is_some_and(|extent| extent != 3)
        || !(activation.len() == 4 || (activation.len() == 3 && attrs.heads > 0))
    {
        return Err(failure());
    }
    if let Some(concrete) = shapes
        .iter()
        .map(|shape| super::as_static_shape(shape))
        .collect::<Option<Vec<_>>>()
    {
        Rotary::parse(node, 1, &concrete).ok_or_else(failure)?;
    }
    Ok(())
}

pub(super) fn prepare_multimodal(node: &Node, backend: Arc<Backend>) -> Box<dyn Kernel> {
    Box::new(MultimodalDispatch {
        node: node.clone(),
        backend,
        compiled: Mutex::new(None),
    })
}

type CompiledRotary = (Vec<Vec<usize>>, DataType, Box<dyn Kernel>);

struct MultimodalDispatch {
    node: Node,
    backend: Arc<Backend>,
    compiled: Mutex<Option<CompiledRotary>>,
}

impl Kernel for MultimodalDispatch {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let shapes = inputs
            .iter()
            .map(|view| view.shape.to_vec())
            .collect::<Vec<_>>();
        let [activation, positions, cos, sin] = inputs else {
            return Err(EpError::KernelFailed(
                "ML Drift MRotaryEmbedding requires four inputs".into(),
            ));
        };
        let dtype = activation.dtype;
        if multimodal_storage(dtype).is_none()
            || positions.dtype != DataType::Int64
            || cos.dtype != dtype
            || sin.dtype != dtype
        {
            return Err(EpError::KernelFailed(
                "ML Drift MRotaryEmbedding requires matching FP32, FP16, or BF16 activation and caches with INT64 positions".into(),
            ));
        }
        let mut compiled = self.compiled.lock().map_err(|_| {
            EpError::KernelFailed("ML Drift MRotaryEmbedding graph cache lock was poisoned".into())
        })?;
        let kernel = match compiled.as_ref() {
            Some((cached, cached_dtype, kernel)) if cached == &shapes && *cached_dtype == dtype => {
                kernel
            }
            _ => {
                let plan = Rotary::parse(&self.node, 1, &shapes).ok_or_else(|| {
                    EpError::KernelFailed(format!(
                        "ML Drift MRotaryEmbedding input and cache dimensions do not agree with the position streams and rotary sections: {shapes:?}"
                    ))
                })?;
                let kernel = plan.compile_dtype(Arc::clone(&self.backend), dtype)?;
                &compiled.insert((shapes, dtype, kernel)).2
            }
        };
        kernel.execute(inputs, outputs)
    }
}

pub(super) struct Rotary<'a> {
    shapes: &'a [Vec<usize>],
    geometry: [i32; 13],
    cos: usize,
    sin: usize,
    position: Option<usize>,
    int32_positions: bool,
    op_name: &'static str,
}

impl<'a> Rotary<'a> {
    pub(super) fn parse(node: &Node, opset: u64, shapes: &'a [Vec<usize>]) -> Option<Self> {
        let multimodal = is_multimodal(node, opset);
        if (node.op_type != "RotaryEmbedding" && !multimodal)
            || !matches!(node.outputs.as_slice(), [Some(_)])
        {
            return None;
        }
        let contrib = node.domain == "com.microsoft" && opset == 1;
        let (cos, sin, position) = if contrib || multimodal {
            if !matches!(node.inputs.as_slice(), [Some(_), Some(_), Some(_), Some(_)]) {
                return None;
            }
            (2, 3, Some(1))
        } else if node.is_default_domain() && opset >= 23 {
            match node.inputs.as_slice() {
                [Some(_), Some(_), Some(_)] | [Some(_), Some(_), Some(_), None] => (1, 2, None),
                [Some(_), Some(_), Some(_), Some(_)] => (1, 2, Some(3)),
                _ => return None,
            }
        } else {
            return None;
        };
        let attrs = RotaryAttributes::parse(node, multimodal)?;
        let configured_heads = attrs.heads;
        let mut rotary = attrs.rotary;
        let input = shapes.first()?;
        checked_dims(input)?;
        let (batch, sequence, heads, width, heads_first) = match input.as_slice() {
            [batch, heads, sequence, width]
                if configured_heads == 0 || configured_heads == *heads =>
            {
                (*batch, *sequence, *heads, *width, true)
            }
            [batch, sequence, hidden]
                if configured_heads != 0 && hidden.is_multiple_of(configured_heads) =>
            {
                (
                    *batch,
                    *sequence,
                    configured_heads,
                    hidden / configured_heads,
                    false,
                )
            }
            _ => return None,
        };
        if rotary == 0 {
            rotary = width;
        }
        let sections = attrs.sections.unwrap_or_default();
        if rotary > width
            || rotary % 2 != 0
            || (multimodal
                && sections.into_iter().map(i64::from).sum::<i64>() != (rotary / 2) as i64)
        {
            return None;
        }
        let cache = shapes.get(cos)?;
        if cache != shapes.get(sin)? {
            return None;
        }
        checked_dims(cache)?;
        let cache_rows = if let Some(index) = position {
            let [rows, half] = cache.as_slice() else {
                return None;
            };
            let expected = [3, batch, sequence];
            let position_shape = &expected[usize::from(!multimodal)..];
            checked_dims(position_shape)?;
            if *half != rotary / 2 || shapes.get(index)? != position_shape {
                return None;
            }
            *rows
        } else {
            if cache.as_slice() != [batch, sequence, rotary / 2] {
                return None;
            }
            batch * sequence
        };
        let flags = i32::from(heads_first)
            | (i32::from(attrs.interleaved) << 1)
            | (i32::from(position.is_some()) << 2);
        Some(Self {
            shapes,
            geometry: [
                batch as i32,
                sequence as i32,
                heads as i32,
                width as i32,
                rotary as i32,
                cache_rows as i32,
                flags,
                attrs.layout,
                sections[0],
                sections[1],
                sections[2],
                attrs.scale.to_bits() as i32,
                0,
            ],
            cos,
            sin,
            position,
            int32_positions: contrib && !multimodal,
            op_name: if multimodal {
                "MRotaryEmbedding"
            } else {
                "RotaryEmbedding"
            },
        })
    }

    pub(super) fn supports(&self, types: &[DataType]) -> bool {
        [0, self.cos, self.sin]
            .into_iter()
            .all(|slot| types.get(slot) == Some(&DataType::Float32))
            && self.position.is_none_or(|slot| {
                types
                    .get(slot)
                    .is_some_and(|&dtype| self.accepts_position(dtype))
            })
    }

    fn accepts_position(&self, dtype: DataType) -> bool {
        dtype == DataType::Int64 || (self.int32_positions && dtype == DataType::Int32)
    }

    pub(super) fn compile(self, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
        self.compile_dtype(backend, DataType::Float32)
    }

    fn compile_dtype(mut self, backend: Arc<Backend>, dtype: DataType) -> Result<Box<dyn Kernel>> {
        self.geometry[12] = multimodal_storage(dtype).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "ML Drift {} does not support {dtype:?} storage",
                self.op_name
            ))
        })?;
        let mut error = [0; 1024];
        let compile = if self.geometry[12] != 0 {
            backend.compile_mrotary_packed
        } else if self.op_name == "MRotaryEmbedding" {
            backend.compile_mrotary
        } else {
            backend.compile_rotary
        };
        // SAFETY: the live descriptor contains the required prefix for either compiler.
        let handle = unsafe { compile(self.geometry.as_ptr(), error.as_mut_ptr(), error.len()) };
        Ok(Box::new(RotaryKernel {
            graph: DeviceGraph {
                handle: NonNull::new(handle)
                    .ok_or_else(|| diagnostic(&format!("compile {}", self.op_name), &error))?,
                backend,
            },
            shapes: self.shapes.to_vec(),
            cos: self.cos,
            sin: self.sin,
            position: self.position,
            int32_positions: self.int32_positions,
            op_name: self.op_name,
            cache_rows: self.geometry[5],
            dtype,
        }))
    }
}

struct RotaryKernel {
    graph: DeviceGraph,
    shapes: Vec<Vec<usize>>,
    cos: usize,
    sin: usize,
    position: Option<usize>,
    int32_positions: bool,
    op_name: &'static str,
    cache_rows: i32,
    dtype: DataType,
}

impl Kernel for RotaryKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let invalid = || {
            EpError::KernelFailed(format!(
                "ML Drift {} requires dense host {:?} activation and caches with matching output and integer positions",
                self.op_name, self.dtype
            ))
        };
        let [output] = outputs else {
            return Err(invalid());
        };
        let checked = |index: usize| {
            let input = inputs.get(index)?;
            (input.shape == self.shapes.get(index)?.as_slice()
                && input.is_contiguous()
                && input.device.is_host_accessible()
                && !input.is_absent())
            .then_some(input)
        };
        let mut storage = Vec::with_capacity(3);
        for index in [0, self.cos, self.sin] {
            let input = checked(index)
                .filter(|input| input.dtype == self.dtype)
                .ok_or_else(invalid)?;
            input.validate()?;
            // SAFETY: the core validated this nonempty, contiguous host tensor.
            let bytes =
                unsafe { std::slice::from_raw_parts(input.data_ptr::<u8>(), input.byte_size()) };
            storage.push(WordInput::new(bytes));
        }
        let mut sources = storage
            .iter()
            .map(|buffer| buffer.as_ptr().cast())
            .collect::<Vec<_>>();
        let positions;
        if let Some(index) = self.position {
            let input = checked(index).ok_or_else(invalid)?;
            input.validate()?;
            let bound = |id: i64| {
                if (0..i64::from(self.cache_rows)).contains(&id) {
                    Ok(id as i32)
                } else {
                    Err(EpError::KernelFailed(format!(
                        "ML Drift {} position {id} is outside cache rows 0..{}",
                        self.op_name, self.cache_rows
                    )))
                }
            };
            let count = input.shape.iter().product();
            positions = match input.dtype {
                DataType::Int64 => {
                    let pointer = input.data_ptr::<i64>();
                    if pointer.is_null() || !pointer.is_aligned() {
                        return Err(invalid());
                    }
                    // SAFETY: the validated dense INT64 position tensor contains count values.
                    let ids = unsafe { std::slice::from_raw_parts(pointer, count) };
                    ids.iter()
                        .map(|&id| bound(id))
                        .collect::<Result<Vec<_>>>()?
                }
                DataType::Int32 if self.int32_positions => {
                    let pointer = input.data_ptr::<i32>();
                    if pointer.is_null() || !pointer.is_aligned() {
                        return Err(invalid());
                    }
                    // SAFETY: the validated dense INT32 position tensor contains count values.
                    let ids = unsafe { std::slice::from_raw_parts(pointer, count) };
                    ids.iter()
                        .map(|&id| bound(i64::from(id)))
                        .collect::<Result<Vec<_>>>()?
                }
                _ => return Err(invalid()),
            };
            sources.push(positions.as_ptr().cast());
        }
        if output.dtype != self.dtype
            || output.shape != self.shapes[0]
            || !output.device.is_host_accessible()
            || !output.is_contiguous()
            || output.is_absent()
        {
            return Err(invalid());
        }
        output.validate()?;
        let mut error = [0; 1024];
        let run = |destination: *mut u32| {
            // SAFETY: the buffers match the native ports and stay live through dispatch.
            let status = unsafe {
                (self.graph.backend.run)(
                    self.graph.handle.as_ptr(),
                    sources.as_ptr(),
                    [destination.cast()].as_ptr(),
                    error.as_mut_ptr(),
                    error.len(),
                )
            };
            if status == 0 {
                Ok(())
            } else {
                Err(diagnostic(&format!("execute {}", self.op_name), &error))
            }
        };
        // SAFETY: the output is validated, writable and disjoint from the input buffers.
        unsafe { with_word_output(output.data_ptr_mut::<u8>(), output.byte_size(), run) }
    }
}
