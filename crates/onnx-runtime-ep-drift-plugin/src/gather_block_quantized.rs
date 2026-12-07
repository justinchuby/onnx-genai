use std::{
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node};

use super::{Backend, DeviceGraph, checked_dims, diagnostic, matmul_nbits::packed_words};

const OP: &str = "GatherBlockQuantized";

pub(super) type Compile = unsafe extern "C" fn(*const i32, *mut c_char, usize) -> *mut c_void;

pub(super) struct Gather {
    dimensions: [i32; 9],
    shapes: Vec<Vec<usize>>,
    output: Vec<usize>,
    zeros: bool,
}

impl Gather {
    pub(super) fn parse(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        if node.domain != "com.microsoft"
            || node.op_type != OP
            || opset < 1
            || !matches!(node.outputs.as_slice(), [Some(_)])
            || !matches!(
                node.inputs.as_slice(),
                [Some(_), Some(_), Some(_)] | [Some(_), Some(_), Some(_), _]
            )
            || node.inputs.len() != shapes.len()
        {
            return None;
        }
        let [data, indices, scales, ..] = shapes else {
            return None;
        };
        let [rows, middle @ .., packed] = data.as_slice() else {
            return None;
        };
        let (mut gather_axis, mut quantize_axis, mut block, mut bits) = (0, 1, 128, 4);
        for (key, value) in &node.attributes {
            let v = value.as_int()?;
            match key.as_str() {
                "gather_axis" => gather_axis = v,
                "quantize_axis" => quantize_axis = v,
                "block_size" => block = v,
                "bits" => bits = v,
                _ => return None,
            }
        }
        let rank = i64::try_from(data.len()).ok()?;
        let normalize = |axis| if axis < 0 { axis + rank } else { axis };
        let block = i32::try_from(block).ok()?;
        if normalize(gather_axis) != 0
            || normalize(quantize_axis) != rank - 1
            || block < 16
            || (block & (block - 1)) != 0
            || !matches!(bits, 2 | 4 | 8)
        {
            return None;
        }
        let components = 8 / bits as usize;
        let width = packed.checked_mul(components)?;
        checked_dims(&[width])?;
        let groups = width.div_ceil(block as usize);
        let zero_bytes = groups.div_ceil(components);
        let mut expected_scales = data.clone();
        *expected_scales.last_mut()? = groups;
        if scales != &expected_scales {
            return None;
        }
        let zeros = node.inputs.get(3).is_some_and(Option::is_some);
        if zeros {
            *expected_scales.last_mut()? = zero_bytes;
            if shapes.get(3) != Some(&expected_scales) {
                return None;
            }
        }
        checked_dims(data)?;
        checked_dims(scales)?;
        let index_count = indices.iter().try_fold(1usize, |a, b| a.checked_mul(*b))?;
        let mut output = indices.clone();
        output.extend_from_slice(middle);
        output.push(width);
        if index_count != 0 {
            checked_dims(&output)?;
        }
        let middle_count = middle.iter().product::<usize>();
        let table_rows = rows * middle_count;
        let word_count = packed.div_ceil(4);
        let zero_words = zero_bytes.div_ceil(4);
        checked_dims(&[table_rows, word_count])?;
        if zeros {
            checked_dims(&[table_rows, zero_words])?;
        }
        Some(Self {
            dimensions: [
                *rows as i32,
                middle_count as i32,
                index_count as i32,
                width as i32,
                groups as i32,
                block,
                bits as i32,
                word_count as i32,
                if zeros { zero_words as i32 } else { 0 },
            ],
            shapes: shapes.to_vec(),
            output,
            zeros,
        })
    }

    pub(super) fn supports(&self, dtypes: &[DataType]) -> bool {
        matches!(
            dtypes,
            [
                DataType::Uint8,
                DataType::Int32 | DataType::Int64,
                DataType::Float32,
                ..
            ]
        ) && (!self.zeros || dtypes.get(3) == Some(&DataType::Uint8))
    }

    pub(super) fn compile(self, backend: &Arc<Backend>) -> Result<Box<dyn Kernel>> {
        let graph = if self.dimensions[2] == 0 {
            None
        } else {
            let mut error = [0; 1024];
            // SAFETY: the descriptor matches the nine documented ABI fields.
            let handle = unsafe {
                (backend.compile_gather_block_quantized)(
                    self.dimensions.as_ptr(),
                    error.as_mut_ptr(),
                    error.len(),
                )
            };
            Some(DeviceGraph {
                handle: NonNull::new(handle).ok_or_else(|| diagnostic(OP, &error))?,
                backend: Arc::clone(backend),
            })
        };
        Ok(Box::new(GatherKernel {
            spec: self,
            graph: Mutex::new(graph),
        }))
    }
}

struct GatherKernel {
    spec: Gather,
    graph: Mutex<Option<DeviceGraph>>,
}

impl Kernel for GatherKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let invalid = || {
            EpError::KernelFailed(format!(
                "ML Drift {OP} expected contiguous host UINT8 packed rows and zero points, INT32/INT64 indices and FP32 scales/output"
            ))
        };
        let [output] = outputs else {
            return Err(invalid());
        };
        let [data, indices, scales, ..] = inputs else {
            return Err(invalid());
        };
        if !matches!(data.dtype, DataType::Uint8)
            || scales.dtype != DataType::Float32
            || output.dtype != DataType::Float32
            || output.shape != self.spec.output
            || !output.is_contiguous()
            || !output.device.is_host_accessible()
            || output.is_absent()
            || inputs.len() != self.spec.shapes.len()
        {
            return Err(invalid());
        }
        for (i, (view, shape)) in inputs.iter().zip(&self.spec.shapes).enumerate() {
            if i == 3 && !self.spec.zeros {
                if !view.is_absent() {
                    return Err(invalid());
                }
                continue;
            }
            if view.shape != shape
                || !view.is_contiguous()
                || !view.device.is_host_accessible()
                || view.is_absent()
            {
                return Err(invalid());
            }
        }
        let count = self.spec.dimensions[2] as usize;
        if count == 0 {
            return Ok(());
        }
        let table_rows = i64::from(self.spec.dimensions[0]);
        let normalize = |raw: i64| {
            let row = if raw < 0 { raw + table_rows } else { raw };
            if (0..table_rows).contains(&row) {
                Ok(row as i32)
            } else {
                Err(EpError::KernelFailed(format!(
                    "ML Drift {OP} index {raw} is outside [{}, {table_rows})",
                    -table_rows
                )))
            }
        };
        let indices = match indices.dtype {
            DataType::Int32 => dense::<i32>(indices)
                .ok_or_else(invalid)?
                .iter()
                .map(|&idx| normalize(i64::from(idx)))
                .collect::<Result<Vec<_>>>()?,
            DataType::Int64 => dense::<i64>(indices)
                .ok_or_else(invalid)?
                .iter()
                .map(|&idx| normalize(idx))
                .collect::<Result<Vec<_>>>()?,
            _ => return Err(invalid()),
        };
        let pack = |view: &TensorView, dtype| {
            if view.dtype != dtype {
                return None;
            }
            let width = *view.shape.last()?;
            let values = dense::<u8>(view)?;
            Some(
                values
                    .chunks_exact(width)
                    .flat_map(packed_words)
                    .collect::<Vec<_>>(),
            )
        };
        let packed = pack(data, DataType::Uint8).ok_or_else(invalid)?;
        let scales = dense::<f32>(scales).ok_or_else(invalid)?;
        let mut sources = vec![
            packed.as_ptr().cast(),
            indices.as_ptr().cast(),
            scales.as_ptr().cast(),
        ];
        let zero_words;
        if self.spec.zeros {
            zero_words =
                pack(inputs.get(3).ok_or_else(invalid)?, DataType::Uint8).ok_or_else(invalid)?;
            sources.push(zero_words.as_ptr().cast());
        }
        let destination = output.data_ptr_mut::<f32>();
        if destination.is_null() || !destination.is_aligned() {
            return Err(invalid());
        }
        let graph = self.graph.lock().map_err(|_| {
            EpError::KernelFailed(format!("ML Drift {OP} compiled graph lock is poisoned"))
        })?;
        let graph = graph.as_ref().ok_or_else(invalid)?;
        let mut error = [0; 1024];
        // SAFETY: all live, dense buffers match the device graph's ports.
        let status = unsafe {
            (graph.backend.run)(
                graph.handle.as_ptr(),
                sources.as_ptr(),
                [destination.cast()].as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(diagnostic(OP, &error));
        }
        Ok(())
    }
}

fn dense<'a, T>(view: &'a TensorView) -> Option<&'a [T]> {
    let pointer = view.data_ptr::<T>();
    // SAFETY: callers check the element type, dense host layout and nonempty geometry.
    (!pointer.is_null() && pointer.is_aligned())
        .then(|| unsafe { std::slice::from_raw_parts(pointer, view.numel()) })
}
