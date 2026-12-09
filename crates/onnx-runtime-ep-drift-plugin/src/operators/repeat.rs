use super::*;

pub(super) fn is_expand(node: &Node, opset: u64) -> bool {
    node.is_default_domain()
        && node.op_type == "Expand"
        && opset >= 8
        && matches!(node.inputs.as_slice(), [Some(_), Some(_)])
        && node.outputs.len() == 1
        && node.attributes.is_empty()
}

pub(super) fn is_tile(node: &Node, opset: u64) -> bool {
    node.is_default_domain()
        && node.op_type == "Tile"
        && opset >= 6
        && matches!(node.inputs.as_slice(), [Some(_), Some(_)])
        && node.outputs.len() == 1
        && node.attributes.is_empty()
}

pub(super) fn expand_input_shape(shapes: &[Vec<usize>]) -> Option<[i32; 4]> {
    let [input, target] = shapes else { return None };
    let [rank] = target.as_slice() else {
        return None;
    };
    if *rank > 5 {
        return None;
    }
    expand_bhwc(input)
}

pub(super) fn expand_bhwc(shape: &[usize]) -> Option<[i32; 4]> {
    match shape {
        [1, rest @ ..] if rest.len() == 4 => bhwc(rest),
        _ => bhwc(shape),
    }
}

pub(super) struct RepeatKernel {
    pub(super) tile: bool,
    pub(super) backend: Arc<Backend>,
    pub(super) host: Box<dyn Kernel>,
    pub(super) input_shape: Vec<usize>,
    pub(super) input_dims: [i32; 4],
    pub(super) rank: usize,
    pub(super) compiled: Mutex<Option<DriftKernel>>,
}

impl Kernel for RepeatKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let operator = if self.tile { "Tile" } else { "Expand" };
        let [input, target] = inputs else {
            return Err(EpError::KernelFailed(format!(
                "ML Drift {operator} requires data and an INT64 shape parameter"
            )));
        };
        let data = target.data_ptr::<i64>();
        if target.dtype != DataType::Int64
            || target.shape != [self.rank]
            || !target.device.device_type.is_host_accessible()
            || !target.is_contiguous()
            || target.is_absent()
            || (self.rank > 0 && (data.is_null() || !data.is_aligned()))
        {
            return Err(EpError::KernelFailed(format!(
                "ML Drift {operator} requires a dense rank-one INT64 parameter"
            )));
        }
        let values = if self.rank == 0 {
            &[]
        } else {
            // SAFETY: the validated dense INT64 view provides exactly rank elements.
            unsafe { std::slice::from_raw_parts(data, self.rank) }
        };
        let target_shape = values
            .iter()
            .map(|&dim| {
                usize::try_from(dim).map_err(|_| {
                    EpError::KernelFailed(format!(
                        "ML Drift {operator} parameter {dim} is out of range"
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let output_shape = if self.tile {
            if target_shape.len() != self.input_shape.len() {
                return Err(EpError::KernelFailed(
                    "ML Drift Tile repeat count must match the input rank".into(),
                ));
            }
            self.input_shape.iter().zip(&target_shape).map(|(&extent, &repeat)| {
                extent.checked_mul(repeat).filter(|&value| value > 0).ok_or_else(|| {
                    EpError::KernelFailed(format!("ML Drift Tile cannot repeat extent {extent} by {repeat} on this GPU"))
                })
            }).collect::<Result<Vec<_>>>()?
        } else {
            onnx_runtime_ir::broadcast_shapes(&self.input_shape, &target_shape)
                .map_err(|error| EpError::KernelFailed(error.to_string()))?
        };
        let output_dims = expand_bhwc(&output_shape).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "ML Drift {operator} needs positive dimensions and a leading singleton for rank five: {output_shape:?}"
            ))
        })?;
        if let [output] = &*outputs
            && input.shape == self.input_shape
            && input.dtype == DataType::Float32
            && output.dtype == input.dtype
            && output.shape == output_shape
            && input.device.is_host_accessible()
            && output.device.is_host_accessible()
            && input.is_contiguous()
            && output.is_contiguous()
            && !input.is_absent()
            && !output.is_absent()
            && output
                .checked_byte_size()
                .is_some_and(|bytes| bytes <= MAX_HOST_LAYOUT_BYTES)
        {
            return self.host.execute(inputs, outputs);
        }
        let mut cache = self
            .compiled
            .lock()
            .map_err(|_| EpError::KernelFailed("ML Drift Expand graph lock was poisoned".into()))?;
        if let Some(kernel) = cache.as_ref().filter(|kernel| {
            kernel.output_shapes.first().and_then(Option::as_ref) == Some(&output_shape)
        }) {
            return kernel.execute(&inputs[..1], outputs);
        }
        let handle = if self.tile {
            region::builder::layout(
                &self.backend.builder_api,
                self.input_dims,
                region::builder::LayoutPrimitive::Tile(output_dims),
            )?
        } else {
            region::builder::expand(&self.backend.builder_api, self.input_dims, output_dims)?
        };
        let kernel = cache.insert(DriftKernel {
            handle,
            output_shapes: vec![Some(output_shape)],
            input_shapes: vec![self.input_shape.clone()],
        });
        kernel.execute(&inputs[..1], outputs)
    }
}
