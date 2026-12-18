use super::*;

pub(super) fn contiguous_matmul() -> KernelMatch {
    KernelMatch::Supported {
        workspace_planning: WorkspacePlanning::Metadata,
        cost: nxrt_ep_api::Cost::ZERO,
        required_input_layouts: Some(vec![TensorLayout::contiguous(); 2]),
        output_layouts: vec![TensorLayout::contiguous()],
    }
}

fn empty_output_shape(left: &[usize], right: &[usize]) -> Option<Vec<usize>> {
    if !left.contains(&0) && !right.contains(&0) {
        return None;
    }
    let geometry = nxrt_ir::matmul::Geometry::new(left, right).ok()?;
    let output = geometry.output_shape();
    output.contains(&0).then_some(output)
}

fn matching_float_storage(left: DataType, right: DataType) -> bool {
    left == right
        && matches!(
            left,
            DataType::Float32 | DataType::Float16 | DataType::BFloat16
        )
}

pub(super) fn admits_empty_output(shapes: &[Vec<usize>], dtypes: &[DataType]) -> bool {
    matches!(
        (shapes, dtypes),
        ([left, right], [a, b])
            if matching_float_storage(*a, *b)
                && empty_output_shape(left, right).is_some()
    )
}

pub(super) fn compile_matmul(backend: &Arc<Backend>, shapes: &[Vec<usize>]) -> Result<DriftKernel> {
    let shape = matmul_shape(shapes).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "ML Drift does not support MatMul input shapes {shapes:?}"
        ))
    })?;
    let handle = region::builder::matrix_product(
        &backend.builder_api,
        [
            shape.batch,
            shape.right_batch,
            shape.rows,
            shape.inner,
            shape.columns,
        ],
    )?;
    Ok(DriftKernel {
        handle,
        output_shapes: vec![Some(shape.output)],
        input_shapes: shapes.to_vec(),
    })
}

pub(super) struct DynamicMatMul {
    pub(super) backend: Arc<Backend>,
    pub(super) compiled: std::sync::Mutex<Option<DriftKernel>>,
}

impl Kernel for DynamicMatMul {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let [left, right] = inputs else {
            return Err(EpError::KernelFailed(
                "ML Drift MatMul requires two inputs".into(),
            ));
        };
        let [output] = outputs else {
            return Err(EpError::KernelFailed(
                "ML Drift MatMul requires one output".into(),
            ));
        };
        if output.shape.contains(&0) {
            if !matching_float_storage(left.dtype, right.dtype)
                || left.dtype != output.dtype
                || empty_output_shape(left.shape, right.shape).as_deref() != Some(output.shape)
            {
                return Err(EpError::KernelFailed(format!(
                    "ML Drift MatMul inputs {:?} {:?} and {:?} {:?} cannot produce empty output {:?} {:?}; supply matching floating-point operands and their ONNX MatMul output shape",
                    left.dtype, left.shape, right.dtype, right.shape, output.dtype, output.shape
                )));
            }
            return Ok(());
        }
        let mut cache = self.compiled.lock().map_err(|_| {
            EpError::KernelFailed(
                "ML Drift MatMul shape cache poisoned; recreate the session".into(),
            )
        })?;
        if let Some(kernel) = cache.as_ref()
            && kernel.input_shapes[0] == left.shape
            && kernel.input_shapes[1] == right.shape
        {
            return kernel.execute(inputs, outputs);
        }

        cache
            .insert(compile_matmul(
                &self.backend,
                &[left.shape.to_vec(), right.shape.to_vec()],
            )?)
            .execute(inputs, outputs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_matmul_admits_no_dispatch_only_for_compatible_geometry_and_dtype() {
        let empty = [vec![0, 2], vec![2, 3]];
        assert!(admits_empty_output(&empty, &[DataType::Float32; 2]));
        assert!(admits_empty_output(&empty, &[DataType::BFloat16; 2]));
        assert!(!admits_empty_output(
            &empty,
            &[DataType::Float32, DataType::BFloat16]
        ));
        assert!(!admits_empty_output(
            &[vec![0, 2], vec![3, 3]],
            &[DataType::Float32; 2]
        ));
        assert!(!admits_empty_output(
            &[vec![2, 0], vec![0, 3]],
            &[DataType::Float32; 2]
        ));
    }
}
