use std::{
    ffi::c_void,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node};

use super::{
    Backend, DeviceGraph, checked_dims, diagnostic, matmul_nbits::packed_words,
    region::builder::Builder,
};

const OP: &str = "GatherBlockQuantized";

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
        Ok(Box::new(GatherKernel {
            spec: self,
            backend: Arc::clone(backend),
            constants: [false; 3],
            graph: Mutex::new(None),
        }))
    }
}

struct GatherKernel {
    spec: Gather,
    backend: Arc<Backend>,
    // Packed data, scales, zero points. Indices always remain a live port.
    constants: [bool; 3],
    graph: Mutex<Option<DeviceGraph>>,
}

impl Kernel for GatherKernel {
    fn set_constant_inputs(&mut self, constants: &[bool]) {
        self.constants = [
            constants.first() == Some(&true),
            constants.get(2) == Some(&true),
            self.spec.zeros && constants.get(3) == Some(&true),
        ];
    }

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
        let destination = output.data_ptr_mut::<f32>();
        if destination.is_null() || !destination.is_aligned() {
            return Err(invalid());
        }
        let mut compiled = self.graph.lock().map_err(|_| {
            EpError::KernelFailed(format!("ML Drift {OP} compiled graph lock is poisoned"))
        })?;
        let first_run = compiled.is_none();
        let [constant_data, constant_scales, constant_zeros] = self.constants;
        let packed = if first_run || !constant_data {
            Some(pack_rows(data).ok_or_else(invalid)?)
        } else {
            None
        };
        let scales = if first_run || !constant_scales {
            Some(dense::<f32>(scales).ok_or_else(invalid)?)
        } else {
            None
        };
        let zeros = if self.spec.zeros && (first_run || !constant_zeros) {
            Some(pack_rows(inputs.get(3).ok_or_else(invalid)?).ok_or_else(invalid)?)
        } else {
            None
        };
        let mut error = [0; 1024];
        let graph = if let Some(graph) = compiled.as_ref() {
            graph
        } else {
            let handle = self.compile_graph(
                if constant_data {
                    Some(packed.as_deref().ok_or_else(invalid)?)
                } else {
                    None
                },
                if constant_scales {
                    Some(scales.ok_or_else(invalid)?)
                } else {
                    None
                },
                if constant_zeros && self.spec.zeros {
                    Some(zeros.as_deref().ok_or_else(invalid)?)
                } else {
                    None
                },
            )?;
            super::region::record_resident_initializers(
                self.constants.iter().filter(|&&value| value).count(),
            );
            compiled.insert(DeviceGraph {
                handle,
                backend: Arc::clone(&self.backend),
            })
        };
        let mut sources = Vec::with_capacity(4);
        if !constant_data {
            sources.push(packed.as_ref().ok_or_else(invalid)?.as_ptr().cast());
        }
        sources.push(indices.as_ptr().cast());
        if !constant_scales {
            sources.push(scales.ok_or_else(invalid)?.as_ptr().cast());
        }
        if self.spec.zeros && !constant_zeros {
            sources.push(zeros.as_ref().ok_or_else(invalid)?.as_ptr().cast());
        }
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

fn pack_rows(view: &TensorView) -> Option<Vec<i32>> {
    if view.dtype != DataType::Uint8 {
        return None;
    }
    let width = *view.shape.last()?;
    Some(
        dense::<u8>(view)?
            .chunks_exact(width)
            .flat_map(packed_words)
            .collect(),
    )
}

impl GatherKernel {
    fn compile_graph(
        &self,
        packed: Option<&[i32]>,
        scales: Option<&[f32]>,
        zeros: Option<&[i32]>,
    ) -> Result<std::ptr::NonNull<c_void>> {
        let [
            rows,
            inner,
            count,
            width,
            groups,
            block,
            bits,
            words,
            zero_words,
        ] = self.spec.dimensions;
        let table_rows = rows * inner;
        let mut builder = Builder::new(&self.backend.builder_api)?;
        let data_shape = [1, table_rows, 1, words];
        let words = match packed {
            Some(data) => builder.word_constant(data_shape, data)?,
            None => builder.word_input(data_shape)?,
        };
        let indices = builder.word_input([1, 1, 1, count])?;
        let scale_shape = [1, table_rows, 1, groups];
        let scales = match scales {
            Some(data) => builder.float_constant(scale_shape, data)?,
            None => builder.float_input(scale_shape)?,
        };
        let mut inputs = vec![
            (c"words", words),
            (c"indices", indices),
            (c"scales", scales),
        ];
        let zero_source = if zero_words != 0 {
            let shape = [1, table_rows, 1, zero_words];
            let zeros = match zeros {
                Some(data) => builder.word_constant(shape, data)?,
                None => builder.word_input(shape)?,
            };
            inputs.push((c"zeros", zeros));
            EXPLICIT_ZERO
        } else {
            "    int zero = args.zero_point;\n"
        };
        let source = [
            ("args.inner", inner),
            ("args.block", block),
            ("args.bits", bits),
            ("args.per_word", 32 / bits),
            ("args.mask", (1 << bits) - 1),
            ("args.zero_point", 1 << (bits - 1)),
        ]
        .into_iter()
        .fold(
            [START, zero_source, END].concat(),
            |text, (token, value)| text.replace(token, &value.to_string()),
        );
        let result = builder.named_shader(&inputs, [1, count * inner, 1, width], &source)?;
        builder.finish(&[result])
    }
}

const START: &str = r#"
MAIN_FUNCTION($0) {
  int row = ucl::GetGlobalId<1>();
  int slice_id = ucl::GetGlobalId<2>();
  if (row >= args.output.Height() || slice_id >= args.output.Slices()) return;
  int index = row / args.inner;
  int4 indices = args.indices.Read(0, 0, index / 4, 0);
  int source_row = indices[index % 4] * args.inner + row % args.inner;
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int column = slice_id * 4 + lane;
    if (column >= args.output.Channels()) continue;
    int word = column / args.per_word;
    int4 packed_codes = args.words.Read(0, source_row, word / 4, 0);
    uint codes = ucl::Reinterpret<int, uint>(packed_codes[word % 4]);
    int shift = (column % args.per_word) * args.bits;
    int quant = ucl::Convert<int>((codes >> ucl::Convert<uint>(shift)) & ucl::Convert<uint>(args.mask));
    int group_id = column / args.block;
    float4 scales = args.scales.Read(0, source_row, group_id / 4, 0);
"#;

const EXPLICIT_ZERO: &str = r#"
    int zero_word = group_id / args.per_word;
    int4 packed_zero = args.zeros.Read(0, source_row, zero_word / 4, 0);
    uint zeros = ucl::Reinterpret<int, uint>(packed_zero[zero_word % 4]);
    int zero_shift = (group_id % args.per_word) * args.bits;
    int zero = ucl::Convert<int>((zeros >> ucl::Convert<uint>(zero_shift)) & ucl::Convert<uint>(args.mask));
"#;

const END: &str = r#"
    result[lane] = ucl::Convert<float>(quant - zero) * scales[group_id % 4];
  }
  args.output.Write(result, 0, row, slice_id, 0);
}
"#;
