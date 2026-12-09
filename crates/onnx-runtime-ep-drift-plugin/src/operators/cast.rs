use super::*;

pub(super) fn is_cast_like(node: &Node, opset: u64) -> bool {
    node.is_default_domain()
        && node.op_type == "CastLike"
        && opset >= 15
        && matches!(node.inputs.as_slice(), [Some(_), Some(_)])
        && matches!(node.outputs.as_slice(), [Some(_)])
        && node.attributes.iter().all(|(name, attr)| {
            opset >= 19 && name == "saturate" && matches!(attr.as_int(), Some(0 | 1))
        })
}

pub(super) struct CastLikeKernel {
    pub(super) copy: WordLayoutKernel,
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
        let shape = &self.copy.input_shape;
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
        || !matches!(node.inputs.as_slice(), [Some(_)])
        || node.outputs.len() != 1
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
            DataType::Int64
                | DataType::Int32
                | DataType::Bool
                | DataType::Float16
                | DataType::BFloat16,
            DataType::Float32
        ) | (DataType::Float32, DataType::Float16 | DataType::BFloat16)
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
        let mut compiled = self.compiled.lock().map_err(|_| {
            EpError::KernelFailed(
                "ML Drift Cast cache lock is poisoned; rebuild the Session and retry".into(),
            )
        })?;
        if compiled
            .as_ref()
            .is_none_or(|(dtype, _)| *dtype != input.dtype)
        {
            let kernel = if matches!(input.dtype, DataType::Int64 | DataType::Bool) {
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
