//! Structural control-flow conformance kernel. Production providers supply
//! their own graph compiler; this test provider proves transport and dispatch.
use onnx_runtime_ep_api::{
    EpError, GraphKernelRequest, Kernel, KernelSizedOutput, Result, TensorMetadata, TensorMut,
    TensorView, WorkspaceLayout, WorkspaceRequirement,
};
use onnx_runtime_ir::{
    DataType, Graph, NodeId,
    pattern::{MatchBudgetScope, MatchOptions, MatchSession, Pattern},
};

pub(super) static EXECUTIONS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

pub(super) static WORKSPACE_EXECUTIONS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

fn pattern(axis: i64) -> Pattern {
    let mut then = Pattern::builder();
    let x = then.input("x");
    let y = then.op("Identity", [x]);
    let then = then.finish_body([y]).unwrap();
    let mut otherwise = Pattern::builder();
    let x = otherwise.input("x");
    let y = otherwise.node("Concat", [x, x]).attr("axis", axis).output();
    let otherwise = otherwise.finish_body([y]).unwrap();
    let mut root = Pattern::builder();
    let cond = root.input("condition");
    let y = root
        .node("If", [cond])
        .attr("then_branch", then)
        .attr("else_branch", otherwise)
        .output();
    root.capture("out", y);
    root.finish(y).unwrap()
}

pub(super) fn claim(graph: &Graph) -> Result<Vec<NodeId>> {
    let session =
        MatchSession::new(graph).map_err(|error| EpError::KernelFailed(error.to_string()))?;
    let mut claims = Vec::new();
    for axis in [0, -1] {
        let matches = session
            .find_matches(
                &pattern(axis),
                MatchOptions {
                    budget_scope: MatchBudgetScope::Root,
                    ..Default::default()
                },
            )
            .map_err(|error| EpError::KernelFailed(error.to_string()))?;
        for matched in matches {
            let then = matched
                .instance("out.then_branch")
                .map_err(|error| EpError::KernelFailed(error.to_string()))?;
            let otherwise = matched
                .instance("out.else_branch")
                .map_err(|error| EpError::KernelFailed(error.to_string()))?;
            // Child headers are independent scoped parameters. This compiler
            // implements one shared lexical capture, not arbitrary local inputs.
            let (Ok(then), Ok(otherwise)) = (
                then.resolve_input("x", graph),
                otherwise.resolve_input("x", graph),
            ) else {
                continue;
            };
            if then.id() != otherwise.id() {
                continue;
            }
            claims.push(
                matched
                    .value("out")
                    .unwrap()
                    .unwrap()
                    .value()
                    .producer()
                    .unwrap(),
            );
        }
    }
    Ok(claims)
}

pub(super) fn compile(request: GraphKernelRequest<'_>) -> Result<Box<dyn Kernel>> {
    if !claim(request.graph)?.contains(&request.node.id()) {
        return Err(EpError::KernelFailed(
            "shared mock control-flow compiler received an unclaimed graph node".into(),
        ));
    }
    if request.inputs.len() != 2 {
        return Err(EpError::KernelFailed(format!(
            "shared mock If pattern requires condition and one lexical capture, got {} inputs",
            request.inputs.len()
        )));
    }
    Ok(Box::new(IfKernel))
}
struct IfKernel;
impl Kernel for IfKernel {
    fn execute(&self, _: &[TensorView], _: &mut [TensorMut]) -> Result<()> {
        Err(EpError::KernelFailed(
            "shared mock If requires Compute-time output allocation".into(),
        ))
    }
    fn has_kernel_sized_outputs(&self) -> bool {
        true
    }
    fn supports_strided_input(&self, _: usize) -> bool {
        false
    }
    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        _outputs: &[onnx_runtime_ep_api::OutputMetadata<'_>],
    ) -> Result<onnx_runtime_ep_api::WorkspacePreparation> {
        let Some(captured) = inputs.get(1).filter(|input| {
            input.present && input.dtype == DataType::Float32 && input.shape.len() == 1
        }) else {
            return Err(EpError::KernelFailed("shared mock If workspace requires a present rank-one float32 capture in input slot 1; provide complete boundary metadata".into()));
        };
        let layout = std::alloc::Layout::array::<f32>(captured.shape[0]).map_err(|_| EpError::KernelFailed("shared mock If captured input exceeds addressable workspace capacity; reduce the input extent".into()))?;
        Ok(onnx_runtime_ep_api::WorkspacePreparation::Ready(
            WorkspaceRequirement {
                capacity: onnx_runtime_ep_api::CapacityRange::exact(layout.size() as u64),
                alignment: layout.align(),
                ..WorkspaceRequirement::NONE
            },
        ))
    }
    fn execute_kernel_sized(
        &self,
        inputs: &[TensorView],
        requested: &[bool],

        kernel_execution_context: onnx_runtime_ep_api::resources::KernelExecutionContext<'_>,
    ) -> Result<Vec<Option<KernelSizedOutput>>> {
        let workspace = kernel_execution_context.workspace();

        if inputs.len() != 2 || requested != [true] {
            return Err(EpError::KernelFailed(
                "shared mock If has invalid boundary arity".into(),
            ));
        }
        for input in inputs {
            input.validate()?;
            if !input.device.is_host_accessible() || !input.is_contiguous() {
                return Err(EpError::KernelFailed(
                    "shared mock If requires contiguous host inputs".into(),
                ));
            }
        }
        if inputs[0].dtype != DataType::Bool
            || !inputs[0].shape.is_empty()
            || inputs[1].dtype != DataType::Float32
            || inputs[1].shape.len() != 1
        {
            return Err(EpError::KernelFailed(
                "shared mock If requires a scalar bool and a rank-one float32 capture".into(),
            ));
        }
        let condition = unsafe { *inputs[0].data_ptr::<u8>() } != 0;
        let bytes = if inputs[1].numel() == 0 {
            &[][..]
        } else {
            unsafe { std::slice::from_raw_parts(inputs[1].data_ptr::<u8>(), inputs[1].byte_size()) }
        };
        let [region] = WorkspaceLayout::new([std::alloc::Layout::array::<f32>(inputs[1].numel())
            .map_err(|_| {
                EpError::KernelFailed(
                    "shared mock If capture scratch overflows; reduce the capture extent".into(),
                )
            })?])?
        .bind(workspace)?;
        let bytes = if bytes.is_empty() {
            bytes
        } else {
            // SAFETY: the adapter lends checked exclusive Host backing through
            // Compute. Initialize scratch before reading; returned Vec below
            // independently owns its payload after the loan is reclaimed.
            unsafe {
                let ptr = region.ptr().as_ptr::<u8>();
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len());
                WORKSPACE_EXECUTIONS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                std::slice::from_raw_parts(ptr, bytes.len())
            }
        };
        let mut result = bytes.to_vec();
        if !condition {
            result.extend_from_slice(bytes);
        }
        EXECUTIONS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok(vec![Some(KernelSizedOutput {
            shape: vec![inputs[1].numel() * if condition { 1 } else { 2 }],
            dtype: DataType::Float32,
            bytes: result.into(),
        })])
    }
}
