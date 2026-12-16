use super::*;

pub(super) struct GatherShape {
    pub(super) outer: i32,
    pub(super) rows: i32,
    pub(super) columns: i32,
    pub(super) indices: i32,
    pub(super) output: Vec<usize>,
    pub(super) embedding: bool,
}

impl GatherShape {
    pub(crate) fn axis(node: &Node, opset: u64, rank: usize) -> Option<usize> {
        if node.op_type != "Gather"
            || !node.is_default_domain()
            || opset < 1
            || node.inputs().len() != 2
            || node.inputs().iter().any(Option::is_none)
            || node.outputs().len() != 1
            || node.attributes.keys().any(|name| name != "axis")
        {
            return None;
        }
        let axis = match node.attr("axis") {
            Some(value) => value.as_int()?,
            None => 0,
        };
        Some(onnx_runtime_ir::squeeze::normalize_axes(&[axis], rank).ok()?[0])
    }
    pub(super) fn admit(node: &Node, opset: u64, shapes: &[Shape], dtypes: &[DataType]) -> bool {
        matches!((shapes, dtypes), ([data, _], [dtype, DataType::Int32 | DataType::Int64])
            if Self::axis(node, opset, data.len()).is_some() && words_per_element(*dtype).is_some())
    }

    pub(super) fn parse(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        let [data, indices] = shapes else { return None };
        let axis = Self::axis(node, opset, data.len())?;
        let count = |dims: &[usize]| {
            let count = onnx_runtime_ir::checked_numel(dims)?;
            (count <= (i32::MAX - 3) as usize).then_some(count as i32)
        };
        let outer = count(&data[..axis])?;
        let rows = count(&data[axis..=axis])?;
        let columns = count(&data[axis + 1..])?;
        let index_count = count(indices)?;
        count(data)?;
        let mut output = data[..axis].to_vec();
        output.extend_from_slice(indices);
        output.extend_from_slice(&data[axis + 1..]);
        count(&output)?;
        Some(Self {
            outer,
            rows,
            columns,
            indices: index_count,
            output,
            embedding: data.len() == 2 && axis == 0,
        })
    }

    pub(super) fn geometry(&self, dtype: DataType) -> Option<[i32; 4]> {
        let columns = if cfg!(target_endian = "little") && matches!(dtype.bit_size(), 8 | 16) {
            self.columns
        } else {
            self.columns.checked_mul(words_per_element(dtype)?)?
        };
        let outer_columns = i64::from(self.outer) * i64::from(columns);
        let rows = i64::from(self.rows.max(self.indices));
        (outer_columns <= i64::from(i32::MAX - 3) / rows.max(1)).then_some([
            self.outer,
            self.rows,
            columns,
            self.indices,
        ])
    }

    pub(super) fn supports(&self, dtypes: &[DataType]) -> bool {
        matches!(dtypes, [dtype, DataType::Int32 | DataType::Int64] if self.geometry(*dtype).is_some())
    }
}

/// Lower row selection without materializing a broadcast index tensor.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_checked(
    builder: &mut crate::drift::builder::Builder,
    node: &Node,
    opset: u64,
    inputs: &[crate::drift::builder::Value],
    shapes: &[Vec<usize>],
    dtype: DataType,
    expected: &[usize],
    output: crate::drift::builder::Tensor,
) -> Result<(crate::drift::builder::Value, crate::drift::builder::Value)> {
    use crate::drift::builder::{Reduction, Scalar, Tensor};
    let invalid = || {
        EpError::KernelFailed(format!(
            "Drift graph Gather cannot select rows for dtype {dtype:?}, input shapes {shapes:?}, output {expected:?}, opset {opset}, and attributes {:?}; expected nonempty word-aligned FP32/FP16/BF16/INT64 data and INT64 indices with bounded geometry",
            node.attributes,
        ))
    };
    let [data, indices] = inputs else {
        return Err(invalid());
    };
    let shape = GatherShape::parse(node, opset, shapes)
        .filter(|shape| shape.output == expected)
        .ok_or_else(invalid)?;
    let (scalar, word_columns, vec_ty, zero_val) = match dtype {
        DataType::Float32 => (
            Scalar::F32,
            shape.columns,
            "float4",
            "ucl::Init<float4>(0.0f)",
        ),
        DataType::Float16 | DataType::BFloat16
            if cfg!(target_endian = "little") && shape.columns % 2 == 0 =>
        {
            (Scalar::I32, shape.columns / 2, "int4", "ucl::Init<int4>(0)")
        }
        DataType::Int64 if cfg!(target_endian = "little") => (
            Scalar::I32,
            shape.columns.checked_mul(2).ok_or_else(invalid)?,
            "int4",
            "ucl::Init<int4>(0)",
        ),
        _ => return Err(invalid()),
    };
    let (outer, rows, count) = (shape.outer, shape.rows, shape.indices);
    if [outer, rows, word_columns, count]
        .into_iter()
        .any(|n| n <= 0)
        || i64::from(outer) * i64::from(word_columns) * i64::from(rows.max(count))
            > i64::from(i32::MAX - 3)
    {
        return Err(invalid());
    }
    // Packed half-precision tables (e.g. BF16/FP16 embedding tables) already
    // arrive as flat `[1, 1, 1, total_words]` I32 buffers. When each row is a
    // whole number of 4-word slices, index them directly without emitting a
    // multi-GB `builder.reshape` copy over the entire table.
    let flat_half = matches!(dtype, DataType::Float16 | DataType::BFloat16)
        && word_columns % 4 == 0
        && data.shape() == [1, 1, 1, outer * rows * word_columns];
    let data = if flat_half {
        data.clone()
    } else {
        builder.reshape(data, [1, outer, rows, word_columns])?
    };
    let indices = builder.reshape(
        indices,
        [1, 1, 1, count.checked_mul(2).ok_or_else(invalid)?],
    )?;
    let selected = Tensor::new([1, outer, count, word_columns], scalar)?;
    let status = Tensor::new([1, 1, count, 1], Scalar::F32)?;
    let read_expr = if flat_half {
        let row_slices = word_columns / 4;
        format!("args.data.Read(0, 0, (outer * {rows} + index) * {row_slices} + slice)")
    } else {
        "args.data.Read(index, outer, slice)".to_string()
    };
    let source = format!(
        r#"
MAIN_FUNCTION($0) {{
  int row = ucl::GetGlobalId<0>();
  int outer = ucl::GetGlobalId<1>();
  int slice = ucl::GetGlobalId<2>();
  if (row >= {count} || outer >= {outer} || slice >= args.output.Slices()) return;
  int4 pair = args.indices.Read(0, 0, row / 2);
  int lane = (row % 2) * 2;
  int index = pair[lane];
  bool valid = pair[lane + 1] == (index < 0 ? -1 : 0) &&
      index >= -{rows} && index < {rows};
  {vec_ty} value = {zero_val};
  if (valid) {{
    if (index < 0) index += {rows};
    value = {read_expr};
  }}
  args.output.Write(value, row, outer, slice);
  if (outer == 0 && slice == 0) {{
    args.failed.Write(ucl::Init<float4>(valid ? 0.0f : 1.0f), row, 0, 0);
  }}
}}
"#
    );
    // SAFETY: the checked grid owns every output row, and the shader validates
    // both words of each index before reading the corresponding source row.
    let values = unsafe {
        builder.shader(
            &source,
            &[(c"data", &data), (c"indices", &indices)],
            &[(c"output", selected), (c"failed", status)],
            Some([
                count as u32,
                outer as u32,
                (word_columns as u32).div_ceil(4),
            ]),
            None,
        )
    }?;
    let gathered = builder.reshape(&values[0], output.shape())?;
    let failed = builder.reduce(Reduction::Max, &values[1], 1 << 2)?;
    Ok((gathered, failed))
}

pub(super) struct GatherNd {
    pub(super) axes: Vec<usize>,
    pub(super) opset: u64,
    pub(super) rows: i32,
    pub(super) columns: i32,
    pub(super) tuples: usize,
    pub(super) tuples_per_batch: usize,
    pub(super) rows_per_batch: usize,
    pub(super) output: Vec<usize>,
}

impl GatherNd {
    pub(crate) fn batch_dims(node: &Node, opset: u64) -> Option<usize> {
        if node.op_type != "GatherND"
            || !node.is_default_domain()
            || opset < 11
            || !matches!(node.inputs(), [Some(_), Some(_)])
            || node.outputs().len() != 1
            || node.attributes.keys().any(|key| key != "batch_dims")
        {
            return None;
        }
        match node.attr("batch_dims") {
            None => Some(0),
            Some(value) if opset >= 12 => usize::try_from(value.as_int()?).ok(),
            _ => None,
        }
    }
    pub(super) fn admit(node: &Node, opset: u64, shapes: &[Shape], dtypes: &[DataType]) -> bool {
        let ([data, indices], [dtype, index_dtype]) = (shapes, dtypes) else {
            return false;
        };
        let Some(batch) = Self::batch_dims(node, opset) else {
            return false;
        };
        let Some((tuple, prefix)) = indices.split_last() else {
            return false;
        };
        batch < data.len()
            && batch <= prefix.len()
            && tuple
                .as_static()
                .is_none_or(|tuple| tuple != 0 && tuple <= data.len() - batch)
            && data[..batch]
                .iter()
                .zip(&prefix[..batch])
                .all(|(a, b)| a.as_static().zip(b.as_static()).is_none_or(|(a, b)| a == b))
            && words_per_element(*dtype).is_some()
            && onnx_runtime_ir::scatter::validate_nd_index_type("GatherND", opset, *index_dtype)
                .is_ok()
    }

    pub(super) fn new(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        let batch_dims = Self::batch_dims(node, opset)?;
        let [data, indices] = shapes else { return None };
        let (&tuple_width, index_prefix) = indices.split_last()?;
        let end = batch_dims.checked_add(tuple_width)?;
        if tuple_width == 0
            || batch_dims > index_prefix.len()
            || end > data.len()
            || data[..batch_dims] != index_prefix[..batch_dims]
        {
            return None;
        }
        let bounded = |shape| {
            onnx_runtime_ir::checked_numel(shape).filter(|&count| count <= (i32::MAX - 3) as usize)
        };
        bounded(data)?;
        bounded(indices)?;
        let axes = data[batch_dims..end].to_vec();
        let tuples = index_prefix.iter().product::<usize>();
        let mut output = index_prefix.to_vec();
        output.extend_from_slice(&data[end..]);
        bounded(&output)?;
        Some(Self {
            opset,
            rows: data[..end].iter().product::<usize>() as i32,
            columns: data[end..].iter().product::<usize>() as i32,
            tuples,
            tuples_per_batch: index_prefix[batch_dims..].iter().product(),
            rows_per_batch: axes.iter().product(),
            axes,
            output,
        })
    }

    pub(super) fn copy_columns(&self, dtype: DataType) -> Option<i32> {
        let columns = if cfg!(target_endian = "little") && matches!(dtype.bit_size(), 8 | 16) {
            self.columns
        } else {
            self.columns.checked_mul(words_per_element(dtype)?)?
        };
        let rows = i64::from(self.rows).max(self.tuples as i64);
        (rows * i64::from(columns) <= i64::from(i32::MAX - 3)).then_some(columns)
    }

    pub(super) fn supports(&self, dtypes: &[DataType]) -> bool {
        matches!(dtypes, [data, indices] if self.copy_columns(*data).is_some()
            && onnx_runtime_ir::scatter::validate_nd_index_type("GatherND", self.opset, *indices).is_ok())
    }

    pub(super) fn compile(
        self,
        backend: &Arc<Backend>,
        shapes: &[Vec<usize>],
    ) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(GatherNdKernel {
            backend: Arc::clone(backend),
            graph: Mutex::new(None),
            spec: self,
            shapes: shapes.to_vec(),
        }))
    }
}

pub(super) struct GatherNdKernel {
    pub(super) backend: Arc<Backend>,
    pub(super) graph: Mutex<Option<((i32, usize), DeviceGraph)>>,
    pub(super) spec: GatherNd,
    pub(super) shapes: Vec<Vec<usize>>,
}

impl Kernel for GatherNdKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([data, indices], [output]) = (inputs, outputs) else {
            return Err(EpError::KernelFailed(
                "ML Drift GatherND requires data, indices and one output".into(),
            ));
        };
        let valid = |input: &TensorView| {
            input.device.device_type.is_host_accessible()
                && input.is_contiguous()
                && !input.is_absent()
        };
        if !valid(data)
            || !valid(indices)
            || data.shape != self.shapes[0]
            || indices.shape != self.shapes[1]
            || !self.spec.supports(&[data.dtype, indices.dtype])
            || output.shape != self.spec.output
            || output.dtype != data.dtype
            || !output.device.device_type.is_host_accessible()
            || !output.is_contiguous()
            || output.is_absent()
        {
            return Err(EpError::KernelFailed(
                "ML Drift GatherND requires dense data and supported integer tuple indices".into(),
            ));
        }
        data.validate()?;
        indices.validate()?;
        output.validate()?;
        if output.shape.contains(&0) {
            return Ok(());
        }
        let bits = data.dtype.bit_size();
        let packed = matches!(bits, 8 | 16);
        let source = data.data_ptr::<u8>();
        let destination = output.data_ptr_mut::<u8>();
        if source.is_null()
            || destination.is_null()
            || (!packed
                && (!source.cast::<u32>().is_aligned() || !destination.cast::<u32>().is_aligned()))
        {
            return Err(EpError::KernelFailed(
                "ML Drift GatherND received a null or unaligned tensor buffer".into(),
            ));
        }
        let k = self.spec.axes.len();
        let mut rows = Vec::with_capacity(self.spec.tuples);
        for tuple in 0..self.spec.tuples {
            let mut row = 0;
            for (axis, &extent) in self.spec.axes.iter().enumerate() {
                let slot = tuple * k + axis;
                // SAFETY: indices is a validated contiguous integer tensor and slot lies within its shape.
                let coord = unsafe {
                    if indices.dtype == DataType::Int64 {
                        indices.data_ptr::<i64>().add(slot).read_unaligned()
                    } else {
                        i64::from(indices.data_ptr::<i32>().add(slot).read_unaligned())
                    }
                };
                let end = extent as i64;
                if coord < -end || coord >= end {
                    return Err(EpError::KernelFailed(format!(
                        "ML Drift GatherND tuple {tuple} coordinate {axis} value {coord} is outside [{}, {end})",
                        -end
                    )));
                }
                let index = if coord < 0 { coord + end } else { coord };
                row = row * extent + index as usize;
            }
            let batch = tuple / self.spec.tuples_per_batch;
            rows.push((batch * self.spec.rows_per_batch + row) as i32);
        }
        let columns = self.spec.copy_columns(data.dtype).ok_or_else(|| {
            EpError::KernelFailed("ML Drift GatherND exceeds backend word capacity".into())
        })?;
        let key = (columns, bits);
        let mut cache = self.graph.lock().map_err(|_| {
            EpError::KernelFailed("ML Drift GatherND graph cache lock is poisoned".into())
        })?;
        let mut error = [0; 1024];
        let graph = match cache.as_ref() {
            Some((cached, graph)) if *cached == key => graph,
            _ => {
                let geometry = [1, self.spec.rows, columns, self.spec.tuples as i32];
                let handle = if packed {
                    compile_packed_copy(&self.backend.builder_api, geometry, bits)?
                } else {
                    compress::compile_indexed_copy(&self.backend.builder_api, geometry)?
                };
                &cache
                    .insert((
                        key,
                        DeviceGraph {
                            handle,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        let mut execute = |src: *const u8, dst: *mut u8| {
            // SAFETY: the live aligned buffers and resolved indices match the compiled matrices.
            let status = unsafe {
                graph.handle.run(
                    &[src.cast(), rows.as_ptr().cast()],
                    &[dst.cast()],
                    &mut error,
                )
            };
            if status != 0 {
                return Err(diagnostic("execute GatherND", &error));
            }
            Ok(())
        };
        if packed {
            let input_bytes = data.byte_size();
            let output_bytes = output.byte_size();
            validate_disjoint_buffers("GatherND", source, input_bytes, destination, output_bytes)?;
            // SAFETY: the validated disjoint buffers are live and partial words
            // are staged for the synchronous copy.
            unsafe {
                let input = std::slice::from_raw_parts(source, input_bytes);
                word_buffer::with_word_buffers(input, destination, output_bytes, |src, dst| {
                    execute(src.cast(), dst.cast())
                })
            }
        } else {
            execute(source, destination)
        }
    }
}

pub(super) fn normalize_indices(input: &TensorView, bound: i32) -> Result<Vec<i32>> {
    let count = input.shape.iter().product();
    let convert = |index: i64| -> Result<i32> {
        let bound = i64::from(bound);
        if index < -bound || index >= bound {
            return Err(EpError::KernelFailed(format!(
                "ML Drift Gather index {index} is outside [{}, {bound}); provide an index within the table",
                -bound
            )));
        }
        Ok(if index < 0 {
            (index + bound) as i32
        } else {
            index as i32
        })
    };
    if input.dtype == DataType::Int64 {
        let data = input.data_ptr::<i64>();
        if !data.is_null() && data.is_aligned() {
            // SAFETY: runtime validated the dense host view against the compiled shape.
            return unsafe { std::slice::from_raw_parts(data, count) }
                .iter()
                .copied()
                .map(convert)
                .collect();
        }
    } else {
        let data = input.data_ptr::<i32>();
        if !data.is_null() && data.is_aligned() {
            // SAFETY: runtime validated the dense host view against the compiled shape.
            return unsafe { std::slice::from_raw_parts(data, count) }
                .iter()
                .map(|&index| convert(i64::from(index)))
                .collect();
        }
    }
    Err(EpError::KernelFailed(
        "ML Drift Gather index tensor is null or unaligned".into(),
    ))
}

fn compile_packed_copy(
    api: &region::builder::Api,
    [outer, rows, inner, selected]: [i32; 4],
    bits: usize,
) -> Result<crate::drift::HostExecutable> {
    let per_word = 32 / bits as i32;
    let input_words = (outer * rows * inner + per_word - 1) / per_word;
    let elements = outer * selected * inner;
    let output_words = (elements + per_word - 1) / per_word;
    let mask = (1u32 << bits) - 1;
    let source = format!(
        r#"
MAIN_FUNCTION($0) {{
  int slice = ucl::GetGlobalId<2>();
  if (slice >= args.output.Slices()) return;
  int4 result = args.output::zero_value;
  for (int lane = 0; lane < 4; ++lane) {{
    int word = slice * 4 + lane;
    if (word >= {output_words}) continue;
    uint packed_word = 0u;
    for (int part = 0; part < {per_word}; ++part) {{
      int i = word * {per_word} + part;
      if (i >= {elements}) break;
      int index = i / {inner} % {selected};
      int outer = i / ({inner} * {selected});
      int row = args.indices.Read(index, 0, 0).x;
      int src = (outer * {rows} + row) * {inner} + i % {inner};
      int src_word = src / {per_word};
      uint source_word = ucl::Reinterpret<int, uint>(args.input.Read(0, 0, src_word / 4)[src_word % 4]);
      uint value = (source_word >> (src % {per_word} * {bits})) & {mask}u;
      packed_word |= value << (part * {bits});
    }}
    result[lane] = ucl::Reinterpret<uint, int>(packed_word);
  }}
  args.output.Write(result, 0, 0, slice);
}}
"#
    );
    region::builder::word_shader(
        api,
        [
            (c"input", [1, 1, 1, input_words]),
            (c"indices", [1, 1, selected, 1]),
        ],
        [1, 1, 1, output_words],
        &source,
    )
}

type CompiledGather = ((bool, bool, i32, usize), DeviceGraph);

pub(super) struct GatherKernel {
    pub(super) backend: Arc<Backend>,
    pub(super) compiled: Mutex<Option<CompiledGather>>,
    pub(super) shape: GatherShape,
    pub(super) input_shapes: Vec<Vec<usize>>,
    pub(super) immutable_table: bool,
    pub(super) host_lookup: Option<Box<dyn Kernel>>,
}

impl Kernel for GatherKernel {
    fn set_constant_inputs(&mut self, constants: &[bool]) {
        self.immutable_table = constants.first() == Some(&true);
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([table, indices], [output]) = (inputs, outputs) else {
            return Err(EpError::KernelFailed(
                "ML Drift Gather requires two inputs and one output".into(),
            ));
        };
        if !self.shape.supports(&[table.dtype, indices.dtype])
            || inputs.iter().zip(&self.input_shapes).any(|(input, shape)| {
                input.shape != shape
                    || !input.device.device_type.is_host_accessible()
                    || !input.is_contiguous()
                    || input.is_absent()
            })
            || output.dtype != table.dtype
            || output.shape != self.shape.output
            || !output.device.device_type.is_host_accessible()
            || !output.is_contiguous()
            || output.is_absent()
        {
            return Err(EpError::KernelFailed(format!(
                "ML Drift Gather requires dense host inputs {:?} and same-type output {:?}",
                self.input_shapes, self.shape.output
            )));
        }
        table.validate()?;
        indices.validate()?;
        output.validate()?;
        if let Some(lookup) = &self.host_lookup
            && matches!(table.dtype, DataType::Int32 | DataType::Int64)
        {
            return lookup.execute(inputs, std::slice::from_mut(output));
        }
        let normalized = if self.shape.indices == 0 {
            Vec::new()
        } else {
            normalize_indices(indices, self.shape.rows)?
        };
        if self.shape.output.contains(&0) {
            return Ok(());
        }
        let geometry = self.shape.geometry(table.dtype).ok_or_else(|| {
            EpError::KernelFailed("ML Drift Gather exceeds GPU word capacity".into())
        })?;
        let embedding = self.shape.embedding && table.dtype == DataType::Float32;
        let immutable = embedding && self.immutable_table;
        let bits = table.dtype.bit_size();
        let packed = matches!(bits, 8 | 16);
        let key = (embedding, immutable, geometry[2], bits);
        let source = table.data_ptr::<u8>();
        let dest = output.data_ptr_mut::<u8>();
        if source.is_null()
            || dest.is_null()
            || (!packed && (!source.cast::<u32>().is_aligned() || !dest.cast::<u32>().is_aligned()))
        {
            return Err(EpError::KernelFailed(
                "ML Drift Gather table or output is null or unaligned".into(),
            ));
        }
        let mut compiled = self
            .compiled
            .lock()
            .map_err(|_| EpError::KernelFailed("ML Drift Gather graph lock was poisoned".into()))?;
        let mut error = [0; 1024];
        let graph = match compiled.as_ref() {
            Some((cached_key, graph)) if *cached_key == key => graph,
            _ => {
                let handle = if embedding {
                    let constant = if immutable {
                        let count = self.shape.rows as usize * self.shape.columns as usize;
                        // SAFETY: the validated, aligned and contiguous FP32 table covers these elements.
                        Some(unsafe { std::slice::from_raw_parts(source.cast::<f32>(), count) })
                    } else {
                        None
                    };
                    gather_rows::compile(
                        &self.backend.builder_api,
                        self.shape.rows,
                        self.shape.columns,
                        self.shape.indices,
                        constant,
                    )?
                } else if packed {
                    compile_packed_copy(&self.backend.builder_api, geometry, bits)?
                } else {
                    compress::compile_indexed_copy(&self.backend.builder_api, geometry)?
                };
                &compiled
                    .insert((
                        key,
                        DeviceGraph {
                            handle,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        let mut execute = |src: *const u8, dst: *mut u8| {
            let sources = [src.cast::<c_void>(), normalized.as_ptr().cast::<c_void>()];
            let inputs = if immutable {
                &sources[1..]
            } else {
                &sources[..]
            };
            // SAFETY: the live aligned buffers match the graph's compiled signature.
            let status = unsafe {
                graph
                    .handle
                    .run(inputs, &[dst.cast::<c_void>()], &mut error)
            };
            if status != 0 {
                return Err(diagnostic("execute Gather", &error));
            }
            Ok(())
        };
        if packed {
            let input_bytes = table.byte_size();
            let output_bytes = output.byte_size();
            validate_disjoint_buffers("Gather", source, input_bytes, dest, output_bytes)?;
            // SAFETY: the logical host buffers are validated and disjoint. Word
            // staging covers the final partial word and dispatch is synchronous.
            unsafe {
                let source = std::slice::from_raw_parts(source, input_bytes);
                word_buffer::with_word_buffers(source, dest, output_bytes, |src, dst| {
                    execute(src.cast(), dst.cast())
                })
            }
        } else {
            execute(source, dest)
        }
    }
}
