use super::*;

pub(crate) fn is_cast_like(node: &Node, opset: u64) -> bool {
    node.is_default_domain()
        && node.op_type == "CastLike"
        && opset >= 15
        && matches!(node.inputs(), [Some(_), Some(_)])
        && matches!(node.outputs(), [Some(_)])
        && node.attributes.iter().all(|(name, attr)| {
            opset >= 19 && name == "saturate" && matches!(attr.as_int(), Some(0 | 1))
        })
}

pub(super) struct CastLikeKernel {
    pub(super) copy: WordLayoutKernel,
    pub(super) input_shape: Vec<usize>,
    pub(super) convert: Mutex<Option<Box<dyn Kernel>>>,
}

impl Kernel for CastLikeKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([source, target], [output]) = (inputs, &*outputs) else {
            return Err(EpError::KernelFailed(
                "ML Drift CastLike needs data, a type template, and one output".into(),
            ));
        };
        if target.is_absent() || target.dtype != output.dtype {
            return Err(EpError::KernelFailed(format!(
                "ML Drift CastLike output dtype {:?} must match its type template {:?}",
                output.dtype, target.dtype
            )));
        }
        let input = std::slice::from_ref(source);
        if source.dtype == target.dtype {
            return self.copy.execute(input, outputs);
        }
        if !cfg!(target_endian = "little")
            || !matches!(
                (source.dtype, target.dtype),
                (DataType::Int64 | DataType::Bool, DataType::Float32)
            )
        {
            return Err(EpError::KernelFailed(format!(
                "ML Drift CastLike does not support converting {:?} to {:?}",
                source.dtype, target.dtype
            )));
        }
        let mut cached = self.convert.lock().map_err(|_| {
            EpError::KernelFailed("ML Drift CastLike conversion cache lock is poisoned".into())
        })?;
        let shape = &self.input_shape;
        let kernel = match cached.as_ref() {
            Some(kernel) => kernel,
            None => cached.insert(CastF32Kernel::compile(
                &self.copy.backend,
                std::slice::from_ref(shape),
                shape.clone(),
            )?),
        };
        kernel.execute(input, outputs)
    }
}

pub(super) fn cast_target(node: &Node, opset: u64) -> Option<DataType> {
    if !cfg!(target_endian = "little")
        || !node.is_default_domain()
        || node.op_type != "Cast"
        || opset < 6
        || !matches!(node.inputs(), [Some(_)])
        || node.outputs().len() != 1
        || !node.attributes.iter().all(|(name, attr)| {
            name == "to"
                || (opset >= 19 && name == "saturate" && matches!(attr.as_int(), Some(0 | 1)))
        })
    {
        return None;
    }
    let target = i32::try_from(node.attr("to")?.as_int()?).ok()?;
    DataType::from_onnx(target)
}

pub(super) fn is_f32_cast(node: &Node, opset: u64) -> bool {
    cast_target(node, opset) == Some(DataType::Float32)
}

pub(super) fn cast_supported(source: DataType, target: DataType) -> bool {
    matches!(
        (source, target),
        (
            DataType::Float32
                | DataType::Int64
                | DataType::Int32
                | DataType::Bool
                | DataType::Float16
                | DataType::BFloat16
                | DataType::Float8E4M3FN,
            DataType::Float32
        ) | (
            DataType::Float32,
            DataType::Float16 | DataType::BFloat16 | DataType::Float8E4M3FN
        ) | (DataType::Bool | DataType::Int32, DataType::Int64)
    )
}

pub(super) fn cast_elements(shapes: &[Vec<usize>]) -> Option<i32> {
    let [shape] = shapes else { return None };
    let size = shape
        .iter()
        .try_fold(1usize, |count, &dim| count.checked_mul(dim))?;
    (size > 0 && size <= ((i32::MAX - 3) / 4) as usize).then_some(size as i32)
}

pub(super) fn cast_elements_or_empty(shapes: &[Vec<usize>]) -> Option<i32> {
    let [shape] = shapes else { return None };
    if shape.contains(&0) {
        Some(0)
    } else {
        cast_elements(shapes)
    }
}

pub(super) fn prepare_conversion(
    backend: Arc<Backend>,
    target: DataType,
    shapes: &[Vec<usize>],
) -> Result<Box<dyn Kernel>> {
    let [shape] = shapes else {
        return Err(EpError::KernelFailed(
            "ML Drift Cast requires one input shape".into(),
        ));
    };
    Ok(Box::new(CastKernel {
        backend,
        shape: shape.clone(),
        target,
        compiled: Mutex::new(None),
    }))
}

pub(super) struct CastKernel {
    pub(super) backend: Arc<Backend>,
    pub(super) shape: Vec<usize>,
    pub(super) target: DataType,
    pub(super) compiled: Mutex<Option<(DataType, Box<dyn Kernel>)>>,
}

impl Kernel for CastKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([input], [output]) = (inputs, &*outputs) else {
            return Err(EpError::KernelFailed(
                "ML Drift Cast requires one input and one output".into(),
            ));
        };
        if !cast_supported(input.dtype, self.target)
            || output.dtype != self.target
            || input.shape != self.shape
            || output.shape != self.shape
            || !input.device.device_type.is_host_accessible()
            || !output.device.device_type.is_host_accessible()
            || !input.is_contiguous()
            || !output.is_contiguous()
            || input.is_absent()
            || output.is_absent()
        {
            return Err(EpError::KernelFailed(format!(
                "ML Drift Cast requires dense host input {:?} and output {:?} with shape {:?}; \
                 select a supported conversion or enable CPU fallback",
                input.dtype, self.target, self.shape
            )));
        }
        input.validate()?;
        output.validate()?;
        let count = cast_elements_or_empty(std::slice::from_ref(&self.shape)).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "ML Drift Cast shape {:?} exceeds GPU limits; reduce the tensor size or enable CPU fallback",
                self.shape
            ))
        })?;
        if count == 0 {
            return Ok(());
        }
        if input.dtype == self.target {
            // SAFETY: validation established the equal dense spans. CAST preserves
            // the exact bytes when the source and target dtypes are identical.
            unsafe {
                std::ptr::copy(
                    input.data_ptr::<u8>(),
                    outputs[0].data_ptr_mut::<u8>(),
                    input.byte_size(),
                );
            }
            return Ok(());
        }
        let mut compiled = self.compiled.lock().map_err(|_| {
            EpError::KernelFailed(
                "ML Drift Cast cache lock is poisoned; rebuild the Session and retry".into(),
            )
        })?;
        if compiled
            .as_ref()
            .is_none_or(|(dtype, _)| *dtype != input.dtype)
        {
            let kernel = if self.target == DataType::Float32
                && matches!(input.dtype, DataType::Int64 | DataType::Bool)
            {
                CastF32Kernel::compile(
                    &self.backend,
                    std::slice::from_ref(&self.shape),
                    self.shape.clone(),
                )?
            } else {
                NumericCastKernel::compile(
                    &self.backend,
                    count,
                    self.shape.clone(),
                    input.dtype,
                    self.target,
                )?
            };
            *compiled = Some((input.dtype, kernel));
        }
        compiled
            .as_ref()
            .expect("Cast was compiled")
            .1
            .execute(inputs, outputs)
    }
}

pub(super) struct NumericCastKernel {
    pub(super) graph: DeviceGraph,
    pub(super) shape: Vec<usize>,
    pub(super) source: DataType,
    pub(super) target: DataType,
}

pub(super) fn validate_disjoint_buffers(
    op: &str,
    source: *const u8,
    source_bytes: usize,
    destination: *mut u8,
    destination_bytes: usize,
) -> Result<()> {
    let start = source as usize;
    let output_start = destination as usize;
    let end = start.checked_add(source_bytes);
    let output_end = output_start.checked_add(destination_bytes);
    match (end, output_end) {
        (Some(end), Some(output_end))
            if source_bytes == 0
                || destination_bytes == 0
                || end <= output_start
                || output_end <= start =>
        {
            Ok(())
        }
        _ => Err(EpError::KernelFailed(format!(
            "ML Drift {op} input and output buffers overlap or overflow; use separate valid buffers"
        ))),
    }
}

impl NumericCastKernel {
    pub(super) fn compile(
        backend: &Arc<Backend>,
        count: i32,
        shape: Vec<usize>,
        source: DataType,
        target: DataType,
    ) -> Result<Box<dyn Kernel>> {
        if target == DataType::Int64 && matches!(source, DataType::Bool | DataType::Int32) {
            let words = count * 2;
            let grid = region::builder::word_grid(words as usize);
            let (source_words, read) = if source == DataType::Int32 {
                (
                    count,
                    "int low = args.src.Read(0, 0, element / 4)[element % 4];",
                )
            } else {
                (
                    (count + 3) / 4,
                    "int word = element / 4;\n    uint packed_word = ucl::Reinterpret<int, uint>(args.src.Read(0, 0, word / 4)[word % 4]);\n    int low = ((packed_word >> (8 * (element % 4))) & 255u) != 0u ? 1 : 0;",
                )
            };
            let shader = format!(
                r#"
MAIN_FUNCTION($0) {{
  int slice = ucl::GetGlobalId<0>() + {gx} *
      (ucl::GetGlobalId<1>() + {gy} * ucl::GetGlobalId<2>());
  if (slice >= args.output.Slices()) return;
  int4 result = ucl::Init<int4>(0);
  for (int pair = 0; pair < 2; ++pair) {{
    int element = slice * 2 + pair;
    if (element >= {count}) break;
    {read}
    result[2 * pair] = low;
    result[2 * pair + 1] = low < 0 ? -1 : 0;
  }}
  args.output.Write(result, 0, 0, slice);
}}
"#,
                gx = grid[0],
                gy = grid[1]
            );
            let handle = region::builder::word_shader_grid(
                &backend.builder_api,
                [(c"src", [1, 1, 1, source_words])],
                [1, 1, 1, words],
                Some(grid),
                &shader,
            )?;
            return Ok(Box::new(Self {
                graph: DeviceGraph {
                    handle,
                    backend: Arc::clone(backend),
                },
                shape,
                source,
                target,
            }));
        }
        let mut builder = region::builder::Builder::new(&backend.builder_api)?;
        let packed = |dtype| match dtype {
            DataType::Float16 => Some(region::builder::WordFormat::Float16),
            DataType::BFloat16 => Some(region::builder::WordFormat::BFloat16),
            _ => None,
        };
        let result = if source == DataType::Int32 {
            let shape = [1, 1, 1, count];
            let input = builder.word_input(shape)?;
            builder.named_shader(
                [(c"input", input)],
                shape,
                r#"
MAIN_FUNCTION($0) {
  int slice = ucl::GetGlobalId<2>();
  if (slice >= args.output.Slices()) return;
  int4 value = args.input.Read(0, 0, slice);
  float4 converted;
  for (int lane = 0; lane < 4; ++lane) {
    converted[lane] = ucl::Convert<float>(value[lane]);
  }
  args.output.Write(converted, 0, 0, slice);
}
"#,
            )?
        } else {
            builder.flat_float_input(count, packed(source))?
        };
        let handle = builder.finish_flat_float(result, count, packed(target))?;
        Ok(Box::new(Self {
            graph: DeviceGraph {
                handle,
                backend: Arc::clone(backend),
            },
            shape,
            source,
            target,
        }))
    }
}

impl Kernel for NumericCastKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([input], [output]) = (inputs, outputs) else {
            return Err(EpError::KernelFailed(
                "ML Drift Cast requires one input and one output".into(),
            ));
        };
        if input.dtype != self.source
            || output.dtype != self.target
            || input.shape != self.shape
            || output.shape != self.shape
        {
            return Err(EpError::KernelFailed(
                "ML Drift Cast input or output differs from the compiled conversion".into(),
            ));
        }
        let source_ptr = input.data_ptr::<u8>();
        let source_bytes = input.byte_size();
        let output_bytes = output.byte_size();
        let output_ptr = output.data_ptr_mut::<u8>();
        validate_disjoint_buffers("Cast", source_ptr, source_bytes, output_ptr, output_bytes)?;
        // SAFETY: the enclosing Cast validated the nonempty dense host input.
        let source = unsafe { std::slice::from_raw_parts(source_ptr, source_bytes) };
        let mut error = [0; 1024];
        // SAFETY: the output is writable, disjoint and lives through the synchronous run.
        unsafe {
            word_buffer::with_word_buffers(source, output_ptr, output_bytes, |src, dst| {
                let status = self.graph.handle.run(
                    &[src.cast::<c_void>()],
                    &[dst.cast::<c_void>()],
                    &mut error,
                );
                if status != 0 {
                    return Err(diagnostic("execute Cast", &error));
                }
                Ok(())
            })
        }
    }
}

pub(super) struct CastF32Kernel {
    pub(super) graph: DeviceGraph,
    pub(super) shape: Vec<usize>,
    pub(super) output_shape: Vec<usize>,
}

impl CastF32Kernel {
    pub(super) fn compile(
        backend: &Arc<Backend>,
        shapes: &[Vec<usize>],
        output_shape: Vec<usize>,
    ) -> Result<Box<dyn Kernel>> {
        let count = cast_elements(shapes).ok_or_else(|| {
            EpError::KernelFailed(format!("ML Drift cannot cast input shapes {shapes:?}"))
        })?;
        if output_shape
            .iter()
            .try_fold(1usize, |count, &dim| count.checked_mul(dim))
            != Some(count as usize)
        {
            return Err(EpError::KernelFailed(format!(
                "ML Drift cast output {output_shape:?} does not match the input element count"
            )));
        }
        let mut builder = region::builder::Builder::new(&backend.builder_api)?;
        let cast = builder.i64_import([1, 1, count, 1])?;
        let handle = builder.finish(&[cast])?;
        Ok(Box::new(Self {
            graph: DeviceGraph {
                handle,
                backend: Arc::clone(backend),
            },
            shape: shapes[0].clone(),
            output_shape,
        }))
    }
}

impl Kernel for CastF32Kernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([input], [output]) = (inputs, outputs) else {
            return Err(EpError::KernelFailed(
                "ML Drift Cast requires one input and one output".into(),
            ));
        };
        let source = input.data_ptr::<u8>();
        let destination = output.data_ptr_mut::<f32>();
        if !matches!(input.dtype, DataType::Int64 | DataType::Bool)
            || output.dtype != DataType::Float32
            || input.shape != self.shape
            || output.shape != self.output_shape
            || !input.device.device_type.is_host_accessible()
            || !output.device.device_type.is_host_accessible()
            || !input.is_contiguous()
            || !output.is_contiguous()
            || input.is_absent()
            || output.is_absent()
            || source.is_null()
            || destination.is_null()
            || (input.dtype == DataType::Int64 && !source.cast::<i64>().is_aligned())
            || !destination.is_aligned()
        {
            return Err(EpError::KernelFailed(
                "ML Drift Cast requires dense INT64 or BOOL input and FP32 output".into(),
            ));
        }
        let bool_words = if input.dtype == DataType::Bool {
            // SAFETY: a validated dense BOOL view provides one byte per element.
            let bytes = unsafe { std::slice::from_raw_parts(source, self.shape.iter().product()) };
            // Pack the predicates as canonical integer words for the GPU cast.
            bytes.iter().map(|&value| i64::from(value != 0)).collect()
        } else {
            Vec::new()
        };
        let source = if input.dtype == DataType::Bool {
            bool_words.as_ptr().cast::<c_void>()
        } else {
            source.cast::<c_void>()
        };
        let mut error = [0; 1024];
        // SAFETY: each little-endian INT64 provides two 32-bit words in the input.
        // Both views span all compiled elements and outlive the synchronous call.
        let status = unsafe {
            self.graph
                .handle
                .run(&[source], &[destination.cast::<c_void>()], &mut error)
        };
        if status != 0 {
            return Err(diagnostic("execute Cast", &error));
        }
        Ok(())
    }
}

/// Convert internal masks carried as one I32 word per boolean.
pub(crate) fn emit_graph_bool(
    builder: &mut crate::drift::builder::Builder,
    input: &crate::drift::builder::Value,
    target: DataType,
    output: crate::drift::builder::Tensor,
    count: usize,
) -> Result<crate::drift::builder::Value> {
    use crate::drift::builder::{Scalar, Tensor};
    let count = i32::try_from(count)
        .ok()
        .filter(|&n| n > 0 && n <= (i32::MAX - 3) / 2)
        .ok_or_else(|| EpError::KernelFailed("Drift BOOL Cast exceeds word capacity".into()))?;
    let (words, scalar, wire_type) = match target {
        DataType::Int64 => (count * 2, Scalar::I32, "int4"),
        DataType::Float32 => (count, Scalar::F32, "float4"),
        _ => {
            return Err(EpError::KernelFailed(
                "Drift graph BOOL Cast supports INT64 or FP32".into(),
            ));
        }
    };
    let input = builder.reshape(input, [1, 1, 1, count])?;
    let grid = region::builder::word_grid(words as usize);
    let [gx, gy, _] = grid;
    let width = if target == DataType::Int64 { 2 } else { 1 };
    let source = format!(
        r#"
MAIN_FUNCTION($0) {{
  int slice = ucl::GetGlobalId<0>() + {gx} *
      (ucl::GetGlobalId<1>() + {gy} * ucl::GetGlobalId<2>());
  if (slice >= args.output.Slices()) return;
  {wire_type} result = ucl::Init<{wire_type}>(0);
  for (int lane = 0; lane < 4; lane += {width}) {{
    int element = (slice * 4 + lane) / {width};
    if (element >= {count}) break;
    result[lane] = args.src.Read(0, 0, element / 4)[element % 4] != 0 ? 1 : 0;
  }}
  args.output.Write(result, 0, 0, slice);
}}
"#
    );
    // SAFETY: source and destination word counts are checked, all indexed lanes
    // are guarded, and the high INT64 words remain initialized to zero.
    let result = unsafe {
        builder.shader(
            &source,
            &[(c"src", &input)],
            &[(c"output", Tensor::new([1, 1, 1, words], scalar)?)],
            Some(grid.map(|n| n as u32)),
            None,
        )
    }?;
    builder.reshape(&result[0], output.shape())
}

/// Convert paired INT64 words without rounding the high and low parts separately.
pub(crate) fn emit_graph_int64(
    builder: &mut crate::drift::builder::Builder,
    target: DataType,
    input: &crate::drift::builder::Value,
    output: crate::drift::builder::Tensor,
    count: usize,
) -> Result<crate::drift::builder::Value> {
    use crate::drift::builder::{Scalar, Tensor};

    let count = i32::try_from(count)
        .ok()
        .filter(|&n| n > 0 && n <= (i32::MAX - 3) / 2)
        .ok_or_else(|| EpError::KernelFailed("Drift INT64 Cast exceeds word capacity".into()))?;
    let input = builder.reshape(input, [1, 1, 1, 2 * count])?;
    let grid = region::builder::word_grid(count as usize);
    let (shader, scalar) = match target {
        DataType::Float32 => (INT64_FLOAT_SHADER, Scalar::F32),
        DataType::Bool => (INT64_BOOL_SHADER, Scalar::I32),
        _ => {
            return Err(EpError::KernelFailed(format!(
                "Drift INT64 Cast cannot emit {target:?}; select BOOL or FLOAT"
            )));
        }
    };
    let source = crate::packed_codecs::flat_program(
        grid,
        &[&shader.replace("ELEMENT_COUNT", &count.to_string())],
    );
    // SAFETY: each iteration bounds-checks the element before reading its two
    // words, and each thread writes one validated flat output slice.
    let result = unsafe {
        builder.shader(
            &source,
            &[(c"src", &input)],
            &[(c"output", Tensor::new([1, 1, 1, count], scalar)?)],
            Some(grid.map(|n| n as u32)),
            None,
        )
    }?;
    builder.reshape(&result[0], output.shape())
}

// Each logical INT64 occupies two adjacent words, including for negative
// values and nonzero multiples of 2^32. BOOL uses one canonical 0/1 word.
const INT64_BOOL_SHADER: &str = r#"
  int4 result = ucl::Init<int4>(0);
  for (int lane = 0; lane < 4; ++lane) {
    int element = slice * 4 + lane;
    if (element >= ELEMENT_COUNT) break;
    int4 packed_word = args.src.Read(0, 0, element / 2);
    int word = 2 * (element % 2);
    result[lane] = (packed_word[word] | packed_word[word + 1]) != 0 ? 1 : 0;
  }
  args.output.Write(result, 0, 0, slice);
}
"#;

const INT64_FLOAT_SHADER: &str = r#"
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int element = slice * 4 + lane;
    if (element >= ELEMENT_COUNT) break;
    int4 packed_word = args.src.Read(0, 0, element / 2);
    int word = 2 * (element % 2);
    int lo_signed = packed_word[word];
    int hi_signed = packed_word[word + 1];
    if (hi_signed == (lo_signed < 0 ? -1 : 0)) {
      result[lane] = ucl::Convert<float>(lo_signed);
      continue;
    }

    uint lo = ucl::Reinterpret<int, uint>(lo_signed);
    uint hi = ucl::Reinterpret<int, uint>(hi_signed);
    bool negative = hi_signed < 0;
    if (negative) {
      lo = 0u - lo;
      hi = ~hi + (lo == 0u ? 1u : 0u);
    }

    // Keep 24 significant bits plus a guard bit and the OR of earlier drops.
    uint shift = 0u;
    uint guard = 0u;
    uint sticky = 0u;
    while (hi != 0u || lo >= 0x1000000u) {
      sticky |= guard;
      guard = lo & 1u;
      lo = (lo >> 1u) | (hi << 31u);
      hi >>= 1u;
      ++shift;
    }
    lo += guard & (sticky | (lo & 1u));
    float factor = ucl::Reinterpret<uint, float>((127u + shift) << 23u);
    float exact = ucl::Convert<float>(lo) * factor;
    result[lane] = negative ? -exact : exact;
  }
  args.output.Write(result, 0, 0, slice);
}
"#;

pub(crate) fn emit_graph_packed_float(
    builder: &mut crate::drift::builder::Builder,
    input: &crate::drift::builder::Value,
    dtype: DataType,
    output: crate::drift::builder::Tensor,
    count: usize,
    unpack: bool,
) -> Result<crate::drift::builder::Value> {
    use crate::drift::builder::{Scalar, Tensor};
    use crate::region::builder::WordFormat;

    let (format, elems_per_word) = match dtype {
        DataType::Float16 => (WordFormat::Float16, 2i32),
        DataType::BFloat16 => (WordFormat::BFloat16, 2i32),
        DataType::Float8E4M3FN => (WordFormat::Float8E4M3Fn, 4i32),
        _ => {
            return Err(EpError::KernelFailed(
                "packed Cast requires an FP16, BF16, or Float8E4M3FN endpoint".into(),
            ));
        }
    };
    let count = i32::try_from(count)
        .ok()
        .filter(|&n| {
            n > 0
                && n <= i32::MAX - 3
                && (elems_per_word == 2 || n % elems_per_word == 0)
        })
        .ok_or_else(|| {
            EpError::KernelFailed(
                "packed float Cast requires a word-aligned tensor within signed GPU indexing limits".into(),
            )
        })?;
    let words = (count + elems_per_word - 1) / elems_per_word;
    let (source_width, width, scalar) = if unpack {
        (words, count, Scalar::F32)
    } else {
        (count, words, Scalar::I32)
    };
    let input = builder.reshape(input, [1, 1, 1, source_width])?;
    let (grid, source) = if unpack
        && cfg!(all(target_os = "macos", target_arch = "aarch64"))
        && matches!(
            dtype,
            DataType::BFloat16 | DataType::Float16 | DataType::Float8E4M3FN
        ) {
        // Use 1/2-byte-aligned scalar `GetHandle()` loads on Apple Silicon Metal
        // so 8-byte-aligned safetensors BF16/FP16/FP8 weights bind zero-copy
        // without violating 16-byte `int4*` vector alignment.
        let grid = crate::region::builder::word_grid(width as usize);
        let [gx, gy, _] = grid;
        let shader = if dtype == DataType::Float8E4M3FN {
            format!(
                r#"
MAIN_FUNCTION($0) {{
  int x = ucl::GetGlobalId<0>();
  int y = ucl::GetGlobalId<1>();
  if (x >= {gx} || y >= {gy}) return;
  int slice = (ucl::GetGlobalId<2>() * {gy} + y) * {gx} + x;
  if (slice >= args.output.Slices()) return;
  device const uchar* src_ptr =
      reinterpret_cast<device const uchar*>(args.src.GetHandle());
  float4 result = float4(0.0f);
  for (int lane = 0; lane < 4; ++lane) {{
    int i = slice * 4 + lane;
    if (i >= {width}) continue;
    uint bits = uint(src_ptr[i]);
    uint sign = (bits & 0x80u) << 24u;
    uint exp4 = (bits >> 3u) & 0x0fu;
    uint mant = bits & 0x07u;
    uint widened = sign;
    if (exp4 == 15u && mant == 7u) {{
      widened = sign | 0x7fc00000u;
    }} else if (exp4 != 0u) {{
      widened = sign | ((exp4 + 120u) << 23u) | (mant << 20u);
    }} else if (mant != 0u) {{
      uint power = 121u;
      while (mant < 8u) {{
        mant <<= 1u;
        power -= 1u;
      }}
      widened = sign | (power << 23u) | ((mant & 7u) << 20u);
    }}
    result[lane] = as_type<float>(widened);
  }}
  args.output.Write(result, 0, 0, slice);
}}
"#
            )
        } else {
            let widen = if dtype == DataType::BFloat16 {
                "as_type<float>(uint(src_ptr[i]) << 16u)"
            } else {
                "float(as_type<half>(src_ptr[i]))"
            };
            format!(
                r#"
MAIN_FUNCTION($0) {{
  int x = ucl::GetGlobalId<0>();
  int y = ucl::GetGlobalId<1>();
  if (x >= {gx} || y >= {gy}) return;
  int slice = (ucl::GetGlobalId<2>() * {gy} + y) * {gx} + x;
  if (slice >= args.output.Slices()) return;
  device const ushort* src_ptr =
      reinterpret_cast<device const ushort*>(args.src.GetHandle());
  float4 result = float4(0.0f);
  for (int lane = 0; lane < 4; ++lane) {{
    int i = slice * 4 + lane;
    if (i < {width}) result[lane] = {widen};
  }}
  args.output.Write(result, 0, 0, slice);
}}
"#
            )
        };
        (grid, shader)
    } else {
        crate::region::word_cast_shader::packed(width, format, unpack)
    };
    // SAFETY: the shared conversion shader bounds each access against the
    // flat descriptors. Packing uses one 32-bit word for every pair.
    let result = unsafe {
        builder.shader(
            &source,
            &[(c"src", &input)],
            &[(c"output", Tensor::new([1, 1, 1, width], scalar)?)],
            Some(grid.map(|n| n as u32)),
            None,
        )
    }?;
    builder.reshape(&result[0], output.shape())
}
