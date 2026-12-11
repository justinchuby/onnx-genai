use super::*;

pub(super) enum Fill {
    Float(f32),
    Int64(i64),
}

impl Fill {
    fn dtype(&self) -> DataType {
        match self {
            Self::Float(_) => DataType::Float32,
            Self::Int64(_) => DataType::Int64,
        }
    }
}

pub(super) fn constant_fill(node: &Node, opset: u64) -> Option<Fill> {
    if !node.is_default_domain()
        || node.op_type != "ConstantOfShape"
        || opset < 9
        || !matches!(node.inputs.as_slice(), [Some(_)])
        || node.outputs.len() != 1
        || node.attributes.len() > 1
    {
        return None;
    }
    if node.attributes.is_empty() {
        return Some(Fill::Float(0.0));
    }
    let onnx_runtime_ir::Attribute::Tensor(value) = node.attr("value")? else {
        return None;
    };
    if value.dims != [1] {
        return None;
    }
    match value.dtype {
        DataType::Float32 => Some(Fill::Float(f32::from_le_bytes(
            value.data[..].try_into().ok()?,
        ))),
        DataType::Int64 if cfg!(target_endian = "little") => Some(Fill::Int64(i64::from_le_bytes(
            value.data[..].try_into().ok()?,
        ))),
        _ => None,
    }
}

pub(super) struct FillKernel {
    pub(super) backend: Arc<Backend>,
    pub(super) value: Fill,
    pub(super) compiled: Mutex<Option<(Vec<usize>, DeviceGraph)>>,
}

// These bounded tensor movements already read and write host-accessible
// buffers. Synchronously staging them on Metal costs more than a host pass.

impl Kernel for FillKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([shape], [output]) = (inputs, outputs) else {
            return Err(EpError::KernelFailed(
                "ML Drift ConstantOfShape requires one shape and one output".into(),
            ));
        };
        let &[rank] = shape.shape else {
            return Err(EpError::KernelFailed(
                "ML Drift ConstantOfShape shape must be rank one".into(),
            ));
        };
        let source = shape.data_ptr::<i64>();
        if shape.dtype != DataType::Int64
            || rank > 4
            || !shape.device.device_type.is_host_accessible()
            || !shape.is_contiguous()
            || shape.is_absent()
            || (rank > 0 && (source.is_null() || !source.is_aligned()))
            || output.shape.len() != rank
            || output.dtype != self.value.dtype()
            || !output.device.device_type.is_host_accessible()
            || !output.is_contiguous()
            || output.is_absent()
        {
            return Err(EpError::KernelFailed(
                "ML Drift ConstantOfShape requires dense INT64 shape and matching fill output"
                    .into(),
            ));
        }
        let values = if rank == 0 {
            &[]
        } else {
            // SAFETY: the validated shape view spans the compiled number of INT64 values.
            unsafe { std::slice::from_raw_parts(source, rank) }
        };
        if !values
            .iter()
            .zip(output.shape)
            .all(|(&requested, &actual)| usize::try_from(requested) == Ok(actual))
        {
            return Err(EpError::KernelFailed(
                "ML Drift ConstantOfShape output does not match requested dimensions".into(),
            ));
        }
        if output.shape.contains(&0) {
            return Ok(());
        }
        let destination = output.data_ptr_mut::<u32>();
        if destination.is_null() || !destination.is_aligned() {
            return Err(EpError::KernelFailed(
                "ML Drift ConstantOfShape requires aligned output".into(),
            ));
        }
        output.validate()?;
        let (value, width) = match &self.value {
            Fill::Float(value) => (std::ptr::from_ref(value).cast::<u8>(), 4),
            Fill::Int64(value) => (std::ptr::from_ref(value).cast::<u8>(), 8),
        };
        let bytes = output.byte_size();
        if bytes <= MAX_HOST_LAYOUT_BYTES {
            // SAFETY: the scalar and dense output are live and disjoint.
            let scalar = unsafe { std::slice::from_raw_parts(value, width) };
            let destination =
                unsafe { std::slice::from_raw_parts_mut(destination.cast::<u8>(), bytes) };
            for word in destination.chunks_exact_mut(width) {
                word.copy_from_slice(scalar);
            }
            return Ok(());
        }
        let mut cache = self.compiled.lock().map_err(|_| {
            EpError::KernelFailed("ML Drift ConstantOfShape graph lock was poisoned".into())
        })?;
        let mut error = [0; 1024];
        let graph = match cache.as_ref() {
            Some((shape, graph)) if shape == output.shape => graph,
            _ => {
                let handle =
                    super::repeat::compile(&self.backend, &[], output.shape, self.value.dtype())?;
                &cache
                    .insert((
                        output.shape.to_vec(),
                        DeviceGraph {
                            handle,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        // SAFETY: the fill scalar and the validated output view remain live throughout the call.
        let status = unsafe {
            graph.handle.run(
                &[value.cast::<c_void>()],
                &[destination.cast::<c_void>()],
                &mut error,
            )
        };
        if status != 0 {
            return Err(diagnostic("execute ConstantOfShape", &error));
        }
        Ok(())
    }
}
