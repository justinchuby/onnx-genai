use super::*;

pub(super) fn constant_fill(node: &Node, opset: u64) -> Option<f32> {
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
        return Some(0.0);
    }
    let onnx_runtime_ir::Attribute::Tensor(value) = node.attr("value")? else {
        return None;
    };
    if value.dtype != DataType::Float32 || value.dims != [1] {
        return None;
    }
    Some(f32::from_le_bytes((&value.data[..]).try_into().ok()?))
}

pub(super) fn fill_rank(shapes: &[Vec<usize>]) -> Option<usize> {
    let [shape] = shapes else { return None };
    let [rank] = shape.as_slice() else {
        return None;
    };
    (*rank <= 4).then_some(*rank)
}

pub(super) struct FillKernel {
    pub(super) backend: Arc<Backend>,
    pub(super) rank: usize,
    pub(super) value: f32,
    pub(super) compiled: Mutex<Option<([i32; 4], DeviceGraph)>>,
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
        let source = shape.data_ptr::<i64>();
        if shape.dtype != DataType::Int64
            || shape.shape != [self.rank]
            || !shape.device.device_type.is_host_accessible()
            || !shape.is_contiguous()
            || shape.is_absent()
            || (self.rank > 0 && (source.is_null() || !source.is_aligned()))
            || output.shape.len() != self.rank
            || output.dtype != DataType::Float32
            || !output.device.device_type.is_host_accessible()
            || !output.is_contiguous()
            || output.is_absent()
        {
            return Err(EpError::KernelFailed(
                "ML Drift ConstantOfShape requires dense INT64 shape and FP32 output".into(),
            ));
        }
        let values = if self.rank == 0 {
            &[]
        } else {
            // SAFETY: the validated shape view spans the compiled number of INT64 values.
            unsafe { std::slice::from_raw_parts(source, self.rank) }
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
        let dims = bhwc(output.shape).ok_or_else(|| {
            EpError::KernelFailed(format!("ML Drift cannot fill output {:?}", output.shape))
        })?;
        let destination = output.data_ptr_mut::<f32>();
        if destination.is_null() || !destination.is_aligned() {
            return Err(EpError::KernelFailed(
                "ML Drift ConstantOfShape output is null or unaligned".into(),
            ));
        }
        let count = output.validate()?;
        if count <= MAX_HOST_LAYOUT_BYTES / size_of::<f32>() {
            // SAFETY: the validated dense FP32 output is exclusively borrowed.
            unsafe { std::slice::from_raw_parts_mut(destination, count) }.fill(self.value);
            return Ok(());
        }
        let mut cache = self.compiled.lock().map_err(|_| {
            EpError::KernelFailed("ML Drift ConstantOfShape graph lock was poisoned".into())
        })?;
        let mut error = [0; 1024];
        let graph = match cache.as_ref() {
            Some((shape, graph)) if *shape == dims => graph,
            _ => {
                let handle = region::builder::expand(&self.backend.builder_api, [1; 4], dims)?;
                &cache
                    .insert((
                        dims,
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
                &[std::ptr::from_ref(&self.value).cast::<c_void>()],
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
