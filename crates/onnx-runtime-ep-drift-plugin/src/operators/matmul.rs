use super::*;

pub(super) fn contiguous_matmul() -> KernelMatch {
    KernelMatch::Supported {
        workspace_planning: WorkspacePlanning::Metadata,
        cost: onnx_runtime_ep_api::Cost::ZERO,
        required_input_layouts: Some(vec![TensorLayout::contiguous(); 2]),
        output_layouts: vec![TensorLayout::contiguous()],
    }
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
