use std::{
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::Arc,
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node};

use super::{Backend, DeviceGraph, checked_dims, diagnostic};

pub(super) type Compile = unsafe extern "C" fn(*const i32, *mut c_char, usize) -> *mut c_void;

pub(super) struct Rotary<'a> {
    shapes: &'a [Vec<usize>],
    geometry: [i32; 8],
    cos: usize,
    sin: usize,
    position: Option<usize>,
    contrib: bool,
}

impl<'a> Rotary<'a> {
    pub(super) fn parse(node: &Node, opset: u64, shapes: &'a [Vec<usize>]) -> Option<Self> {
        if node.op_type != "RotaryEmbedding" || !matches!(node.outputs.as_slice(), [Some(_)]) {
            return None;
        }
        let contrib = node.domain == "com.microsoft" && opset == 1;
        let (cos, sin, position) = if contrib {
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
        let mut configured_heads = 0;
        let mut rotary = 0;
        let mut interleaved = false;
        for (name, attr) in &node.attributes {
            let value = attr.as_int()?;
            match name.as_str() {
                "num_heads" => configured_heads = usize::try_from(value).ok()?,
                "rotary_embedding_dim" => rotary = usize::try_from(value).ok()?,
                "interleaved" if matches!(value, 0 | 1) => interleaved = value != 0,
                _ => return None,
            }
        }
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
        if rotary > width || rotary % 2 != 0 {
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
            if *half != rotary / 2 || shapes.get(index)? != &[batch, sequence] {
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
            | (i32::from(interleaved) << 1)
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
                0,
            ],
            cos,
            sin,
            position,
            contrib,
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
        dtype == DataType::Int64 || (self.contrib && dtype == DataType::Int32)
    }

    pub(super) fn compile(self, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
        let mut error = [0; 1024];
        // SAFETY: geometry is a live eight-element descriptor.
        let handle = unsafe {
            (backend.compile_rotary)(self.geometry.as_ptr(), error.as_mut_ptr(), error.len())
        };
        Ok(Box::new(RotaryKernel {
            graph: DeviceGraph {
                handle: NonNull::new(handle)
                    .ok_or_else(|| diagnostic("compile RotaryEmbedding", &error))?,
                backend,
            },
            shapes: self.shapes.to_vec(),
            cos: self.cos,
            sin: self.sin,
            position: self.position,
            contrib: self.contrib,
            cache_rows: self.geometry[5],
        }))
    }
}

struct RotaryKernel {
    graph: DeviceGraph,
    shapes: Vec<Vec<usize>>,
    cos: usize,
    sin: usize,
    position: Option<usize>,
    contrib: bool,
    cache_rows: i32,
}

impl Kernel for RotaryKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let invalid = || {
            EpError::KernelFailed(
            "ML Drift RotaryEmbedding requires dense host FP32 activation and caches with matching output and integer positions".into()
        )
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
        let mut sources = Vec::with_capacity(4);
        for index in [0, self.cos, self.sin] {
            let input = checked(index)
                .filter(|input| input.dtype == DataType::Float32)
                .ok_or_else(invalid)?;
            let pointer = input.data_ptr::<f32>();
            if pointer.is_null() || !pointer.is_aligned() {
                return Err(invalid());
            }
            sources.push(pointer.cast());
        }
        let positions;
        if let Some(index) = self.position {
            let input = checked(index).ok_or_else(invalid)?;
            let bound = |id: i64| {
                if (0..i64::from(self.cache_rows)).contains(&id) {
                    Ok(id as i32)
                } else {
                    Err(EpError::KernelFailed(format!(
                        "ML Drift RotaryEmbedding position {id} is outside cache rows 0..{}",
                        self.cache_rows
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
                DataType::Int32 if self.contrib => {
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
        let destination = output.data_ptr_mut::<f32>();
        if output.dtype != DataType::Float32
            || output.shape != self.shapes[0]
            || !output.device.is_host_accessible()
            || !output.is_contiguous()
            || output.is_absent()
            || destination.is_null()
            || !destination.is_aligned()
        {
            return Err(invalid());
        }
        let mut error = [0; 1024];
        // SAFETY: all live source and destination buffers match their compiled shapes and dtypes.
        let status = unsafe {
            (self.graph.backend.run)(
                self.graph.handle.as_ptr(),
                sources.as_ptr(),
                [destination.cast()].as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(diagnostic("execute RotaryEmbedding", &error));
        }
        Ok(())
    }
}
