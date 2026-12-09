//! Independently placed expert projections over the source's original route IDs.
//! Gate, activation and down-projection ordering stays in the enclosing graph.
use super::RouteSource;
use crate::kernels::{
    host_rows::Rows,
    routed_moe::{cache::ExpertCache, dispatch::ScratchPlans},
};
use onnx_runtime_ep_api::{
    DevicePtr, DevicePtrMut, EpError, ExecutionProvider, ExpertPlacementPolicy,
    ExpertProgramBuilder, ExpertProgramContext, Kernel, OutputMetadata, Result, TensorMetadata,
    TensorMut, TensorView, WorkspaceAdmissionRequest, WorkspaceContextReader,
    WorkspaceExecutionPreparation, WorkspaceLayout, WorkspacePreparation, WorkspaceRequirement,
    WorkspaceTightFloor, WorkspaceView,
    packed_routed::{GroupLayout, packed_group_layout, packed_group_metadata_layout},
    resources::KernelExecutionContext,
    routed_experts::{ExpertRoutes, RouteDecision},
};
use onnx_runtime_ir::{
    DataType, DeviceId, Graph, Node, TensorBytes, WeightRef, dequantize_packed::Metadata,
    packed_routed::Op, routed_moe::expert_body::ExpertTensorProgram,
};
use std::{alloc::Layout, cell::RefCell, mem::MaybeUninit, num::NonZeroUsize, sync::Arc};
const OP: &str = "grouped expert projection";
fn error(detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("{OP}: {detail}"))
}

enum Projection {
    Packed(Metadata),
    Affine(onnx_runtime_ep_api::packed_routed::AffineGrouped),
    Dense(Op),
}
impl Projection {
    fn layout(&self, inputs: &[TensorView], outputs: &[TensorMut]) -> Result<GroupLayout> {
        match self {
            Self::Packed(metadata) => packed_group_layout(metadata, inputs, outputs),
            Self::Affine(config) => config.layout(inputs, outputs),
            Self::Dense(op) => {
                onnx_runtime_ep_api::packed_routed::validate(*op, inputs, outputs)?;
                onnx_runtime_ep_api::packed_routed::group_layout(*op, inputs, &outputs[0])
            }
        }
    }
    fn metadata_layout(
        &self,
        inputs: &[TensorMetadata<'_>],
        outputs: &[OutputMetadata<'_>],
    ) -> Result<GroupLayout> {
        match self {
            Self::Packed(metadata) => packed_group_metadata_layout(metadata, inputs, outputs),
            Self::Affine(config) => config.metadata_layout(inputs, outputs),
            Self::Dense(op) => {
                onnx_runtime_ep_api::packed_routed::group_metadata_layout(*op, inputs, outputs)
            }
        }
    }
    fn prepare<'a>(
        &'a self,
        inputs: &'a [TensorView<'a>],
        l: GroupLayout,
    ) -> Result<PreparedBank<'a>> {
        match self {
            Self::Packed(metadata) => crate::kernels::packed_bank::Prepared::new(
                OP,
                "packed weights",
                &inputs[1],
                metadata,
            )
            .map(PreparedBank::Packed),
            Self::Affine(config) => crate::kernels::affine_bank::AffineBank::prepare(
                &inputs[1],
                &inputs[3],
                inputs.get(4),
                [l.groups, l.n, l.k],
                config.block,
                config.zero,
            )
            .map(PreparedBank::Affine),
            Self::Dense(_) => DenseBank::new(inputs, l).map(PreparedBank::Dense),
        }
    }
}
enum PreparedBank<'a> {
    Packed(crate::kernels::packed_bank::Prepared<'a>),
    Affine(crate::kernels::affine_bank::PreparedAffineBank<'a>),
    Dense(DenseBank<'a>),
}
enum Bank<'a> {
    Packed(crate::kernels::packed_bank::Bank<'a>),
    Affine(crate::kernels::affine_bank::AffineBank<'a>),
    Dense(DenseBank<'a>),
}
impl<'a> PreparedBank<'a> {
    fn read(self) -> Result<Bank<'a>> {
        match self {
            Self::Packed(bank) => Ok(Bank::Packed(bank.read())),
            Self::Affine(bank) => bank.validate().map(Bank::Affine),
            Self::Dense(bank) => Ok(Bank::Dense(bank)),
        }
    }
}
impl Bank<'_> {
    fn project(&self, first: usize, input: &[f32], output: &mut [f32]) {
        match self {
            Self::Packed(bank) => bank.project(first, input, output),
            Self::Dense(bank) => bank.project(first / bank.layout.n, input, output),
            Self::Affine(bank) => {
                for (column, value) in output.iter_mut().enumerate() {
                    *value = bank.dot(first + column, input);
                }
            }
        }
    }
}

/// Read-only original dense bank; construction proves Host spans and the
/// enclosing dispatcher proves contiguous exact source operands before reads.
struct DenseBank<'a> {
    weights: crate::strided::HostRead<'a, f32>,
    bias: Option<crate::strided::HostRead<'a, f32>>,
    layout: GroupLayout,
}
impl<'a> DenseBank<'a> {
    fn new(inputs: &'a [TensorView<'a>], layout: GroupLayout) -> Result<Self> {
        let weights = crate::strided::HostRead::new(OP, "dense weights input 1", &inputs[1])?;
        let bias = layout
            .bias
            .then(|| crate::strided::HostRead::new(OP, "dense bias input 3", &inputs[3]))
            .transpose()?;
        Ok(Self {
            weights,
            bias,
            layout,
        })
    }
    fn project(&self, expert: usize, input: &[f32], output: &mut [f32]) {
        let l = self.layout;
        for (column, value) in output.iter_mut().enumerate() {
            let sum = super::native::ordered_dot(input, |k| {
                let index = expert * l.k * l.n
                    + if l.transposed {
                        column * l.k + k
                    } else {
                        k * l.n + column
                    };
                // SAFETY: complete Host span/contiguous source proof and the
                // validated route/column/depth bounds cover every scalar.
                unsafe { self.weights.as_ptr().add(index).read_unaligned() }
            });
            *value = if let Some(bias) = &self.bias {
                // SAFETY: exact [experts,N] source geometry and the same Host
                // span proof cover this post-MatMul scalar. No Y is yet written.
                sum + unsafe { bias.as_ptr().add(expert * l.n + column).read_unaligned() }
            } else {
                sum
            };
        }
    }
}

pub(crate) fn builder(graph: &Graph, node: &Node) -> Result<Box<dyn ExpertProgramBuilder>> {
    let (source, projection) = if node.op_type == onnx_runtime_ir::quantized_grouped::PACKED_OP {
        (
            ExpertTensorProgram::from_packed_projection(graph, node).map_err(error)?,
            Projection::Packed(Metadata::from_node(node).map_err(error)?),
        )
    } else if node.op_type == onnx_runtime_ir::quantized_grouped::OP {
        (
            ExpertTensorProgram::from_affine_projection(graph, node).map_err(error)?,
            Projection::Affine(onnx_runtime_ep_api::packed_routed::AffineGrouped::from_node(node)?),
        )
    } else {
        (
            ExpertTensorProgram::from_dense_projection(graph, node).map_err(error)?,
            Projection::Dense(Op::from_node(node).map_err(error)?),
        )
    };
    let cold = source
        .operands()
        .iter()
        .map(|operand| {
            node.inputs[operand.source().get()]
                .filter(|&id| graph.is_constant_initializer(id))
                .and_then(|id| match graph.initializers.get(&id) {
                    Some(WeightRef::Inline(tensor)) => Some(tensor.data.clone()),
                    _ => None,
                })
        })
        .collect();
    Ok(Box::new(Builder {
        source,
        cold,
        projection,
    }))
}
struct Builder {
    source: ExpertTensorProgram,
    cold: Vec<Option<TensorBytes>>,
    projection: Projection,
}
impl ExpertProgramBuilder for Builder {
    fn graph(&self) -> &Graph {
        self.source.graph()
    }
    fn experts(&self) -> usize {
        self.source.experts()
    }
    fn finish(
        self: Box<Self>,
        body: Box<dyn Kernel>,
        target: Arc<dyn ExecutionProvider>,
        ids: &[usize],
        placement: ExpertPlacementPolicy,
        context: ExpertProgramContext,
    ) -> Result<Box<dyn Kernel>> {
        let ExpertPlacementPolicy::Cached(policy) = placement else {
            return Err(error(
                "independent grouped projection placement currently requires Cached policy; select Cached or leave expert placement disabled",
            ));
        };
        if ids.is_empty()
            || ids.windows(2).any(|w| w[0] >= w[1])
            || ids.last().is_some_and(|&id| id >= self.experts())
        {
            return Err(error(
                "expert eligibility must be nonempty, distinct, ascending and within this projection's actual bank",
            ));
        }
        let mut eligible = vec![false; self.experts()];
        for &id in ids {
            eligible[id] = true;
        }
        let cache = ExpertCache::new(policy, &self.source, self.cold)?;
        Ok(Box::new(Dispatched {
            source: self.source,
            projection: self.projection,
            body,
            workspace_context: target.workspace_preparation_context(),
            target,
            eligible,
            cache: RefCell::new(cache),
            scratch: RefCell::new(ScratchPlans::default()),
            context,
        }))
    }
}
struct Dispatched {
    source: ExpertTensorProgram,
    projection: Projection,
    body: Box<dyn Kernel>,
    target: Arc<dyn ExecutionProvider>,
    eligible: Vec<bool>,
    cache: RefCell<ExpertCache>,
    scratch: RefCell<ScratchPlans>,
    workspace_context: WorkspaceContextReader,
    context: ExpertProgramContext,
}
struct Plan {
    layout: WorkspaceLayout<11>,
    parallel: Option<WorkspaceLayout<3>>,
    tile: usize,
    bound: WorkspaceRequirement,
}
fn array<T>(count: usize) -> Result<Layout> {
    Layout::array::<T>(count).map_err(|e| {
        error(format!(
            "hybrid projection workspace ({count} elements) exceeds addressable capacity: {e}"
        ))
    })
}
impl Dispatched {
    fn plan(&self, l: GroupLayout) -> Result<Plan> {
        let width =
            l.k.checked_add(l.n)
                .and_then(|n| n.checked_mul(4))
                .ok_or_else(|| error("hybrid projection tile geometry overflows"))?;
        let tile = ScratchPlans::preferred_tile_rows(l.routes, width);
        let prepared =
            ScratchPlans::prepare(&self.scratch, &self.workspace_context, tile, |rows| {
                let x = [rows, l.k];
                let y = [rows, l.n];
                let mut inputs: smallvec::SmallVec<[_; 8]> =
                    smallvec::smallvec![TensorMetadata::new(DataType::Float32, &x, true)];
                for op in self.source.operands() {
                    inputs.push(TensorMetadata::new(op.dtype(), op.body_shape(), true));
                }
                self.body.workspace_requirement(
                    &inputs,
                    &[OutputMetadata::tensor(DataType::Float32, &y)],
                )
            })?;
        let scratch = prepared.layout(tile);
        let bound = WorkspaceRequirement {
            capacity: onnx_runtime_ep_api::CapacityRange::exact(scratch.size() as u64),
            alignment: scratch.align(),
            ..WorkspaceRequirement::NONE
        };
        let multiply = |a: usize, b: usize| {
            a.checked_mul(b)
                .ok_or_else(|| error("hybrid projection workspace product overflows"))
        };
        let layout = WorkspaceLayout::new([
            array::<f32>(l.lanes)?,
            array::<f32>(multiply(tile, l.k)?)?,
            array::<f32>(multiply(tile, l.n)?)?,
            array::<f32>(l.k)?,
            array::<RouteDecision>(l.routes)?,
            array::<usize>(l.routes)?,
            array::<usize>(l.groups)?,
            array::<usize>(
                l.groups
                    .checked_add(1)
                    .ok_or_else(|| error("expert count overflows"))?,
            )?,
            array::<usize>(l.groups)?,
            array::<bool>(l.groups)?,
            scratch,
        ])?;
        let parallel = WorkspaceLayout::new([
            Layout::from_size_align(layout.bytes(), layout.alignment()).map_err(error)?,
            array::<f32>(l.lanes)?,
            array::<f32>(l.k)?,
        ])
        .ok();
        // Extra concurrency headroom is optional even when only the serial
        // layout fits the platform address range. Required storage stays checked.
        Ok(Plan {
            parallel,
            layout,
            tile,
            bound,
        })
    }
    fn execute(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        context: KernelExecutionContext<'_>,
    ) -> Result<()> {
        let l = self.projection.layout(inputs, outputs)?;
        if l.lanes == 0 {
            return match &self.projection {
                Projection::Packed(_) => Ok(()),
                Projection::Affine(config) => {
                    super::affine::Affine(*config).execute_in_context(inputs, outputs, context)
                }
                Projection::Dense(op) => {
                    super::native::Native(*op).execute_in_context(inputs, outputs, context)
                }
            };
        }
        // The exported body slices the original physical expert-major bank.
        // Reject unsupported views rather than asking Session to compact an
        // entire bank or treating its first byte as a contiguous expert slice.
        for operand in self.source.operands() {
            let input = &inputs[operand.source().get()];
            if input.dtype != operand.dtype() || input.shape != operand.source_shape() {
                return Err(error(format!(
                    "source input {} has {:?} {:?}, expected {:?} {:?}; recompile placement for the actual complete bank geometry",
                    operand.source().get(),
                    input.dtype,
                    input.shape,
                    operand.dtype(),
                    operand.source_shape()
                )));
            }
            if !input.is_contiguous() {
                return Err(error(format!(
                    "source input {} must be contiguous original expert-major storage; bind a contiguous bank or disable expert placement instead of materializing the entire strided bank",
                    operand.source().get()
                )));
            }
        }
        let plan = self.plan(l)?;
        let bank = self.projection.prepare(inputs, l)?;
        let rows = Rows::new(OP, "X", &inputs[0])?;
        let route_source = RouteSource::new(Op::GroupedMatMul { transposed: true }, &inputs[2])?;
        let (workspace, cpu_lane) = match (context.workspace(), plan.parallel) {
            (Some(workspace), Some(parallel)) if workspace.bytes() >= parallel.bytes() => {
                let [serial, output, row] = parallel.bind(Some(workspace))?;
                (Some(serial), Some((output, row)))
            }
            (workspace, _) => (workspace, None),
        };
        let [
            y,
            gather,
            result,
            row_scratch,
            decisions,
            order,
            counts,
            starts,
            active,
            selected,
            scratch,
        ] = plan.layout.bind(workspace)?;
        // SAFETY: the operation lends one exclusive Host lane disjoint from all
        // input/output tensors. The complete checked layout is bound before any
        // initialization, and none of these slices escapes this synchronous call.
        unsafe {
            let y = initialize(y, 0f32);
            let gather = initialize(gather, 0f32);
            let result = initialize(result, 0f32);
            let row_scratch = initialize(row_scratch, 0f32);
            let decisions = initialize(
                decisions,
                RouteDecision {
                    expert: 0,
                    weight: 1.,
                },
            );
            let order = initialize(order, 0usize);
            let counts = initialize(counts, 0usize);
            let starts = initialize(starts, 0usize);
            let active = initialize(active, 0usize);
            let selected = initialize(selected, false);
            route_source.copy_into(l.groups, order)?;
            for (decision, &expert) in decisions.iter_mut().zip(order.iter()) {
                decision.expert = expert;
            }
            let order = std::slice::from_raw_parts_mut(
                order.as_mut_ptr().cast::<MaybeUninit<usize>>(),
                order.len(),
            );
            let routes = ExpertRoutes::group(
                decisions,
                order,
                counts,
                starts,
                active,
                NonZeroUsize::new(l.selections)
                    .ok_or_else(|| error("nonempty projection has zero selections"))?,
            )?;
            let use_cache = self.cache.borrow_mut().prepare(
                &self.source,
                inputs,
                context,
                l.routes / l.selections,
            )?;
            if use_cache {
                self.cache
                    .borrow_mut()
                    .select(&self.eligible, &routes, selected)?;
            } else {
                selected.copy_from_slice(&self.eligible);
            }
            let bank = bank.read()?;
            let has_target = routes.groups().any(|group| selected[group.expert()]);
            let has_cpu = routes.groups().any(|group| !selected[group.expert()]);
            let parallel =
                cpu_lane.is_some() && has_cpu && has_target && rayon::current_num_threads() > 1;
            #[cfg(feature = "tracing")]
            let trace = crate::trace::expert_calibration_context();
            #[cfg(feature = "tracing")]
            if let Some(trace) = &trace {
                let target_groups = routes.groups().filter(|g| selected[g.expert()]).count();
                trace.instant(
                    "cpu.expert.projection",
                    "expert.calibration",
                    Some(
                        onnx_runtime_tracer::Args::new()
                            .with("op", OP)
                            .with("target_groups", target_groups)
                            .with("cpu_groups", routes.groups().count() - target_groups)
                            .with("source_rows", l.routes / l.selections)
                            .with("route_occurrences", l.routes)
                            .with("cached", use_cache)
                            .with("large_batch_bypass", !use_cache)
                            .with("parallel", parallel),
                    ),
                );
            }
            let mut target = |y: &mut [f32], row_scratch: &mut [f32]| -> Result<()> {
                #[cfg(feature = "tracing")]
                let _span = trace
                    .as_ref()
                    .map(|trace| trace.span("cpu.expert.projection.target", "expert.calibration"));
                for group in routes.groups().filter(|group| selected[group.expert()]) {
                    for start in (0..group.len()).step_by(plan.tile) {
                        let count = plan.tile.min(group.len() - start);
                        for (local, task) in group.iter().skip(start).take(count).enumerate() {
                            let x = rows.get(task.row, &mut row_scratch[..rows.scratch_len()])?;
                            gather[local * l.k..(local + 1) * l.k].copy_from_slice(x);
                        }
                        self.foreign(
                            inputs,
                            group.expert(),
                            l,
                            count,
                            &gather[..count * l.k],
                            &mut result[..count * l.n],
                            scratch,
                            plan.bound,
                            use_cache,
                            context,
                        )?;
                        for (local, task) in group.iter().skip(start).take(count).enumerate() {
                            let slot = task.slot;
                            y[slot * l.n..(slot + 1) * l.n]
                                .copy_from_slice(&result[local * l.n..(local + 1) * l.n]);
                        }
                    }
                }
                Ok(())
            };
            let cpu = |y: &mut [f32], row_scratch: &mut [f32]| -> Result<()> {
                #[cfg(feature = "tracing")]
                let _span = trace
                    .as_ref()
                    .map(|trace| trace.span("cpu.expert.projection.cpu", "expert.calibration"));
                for group in routes.groups().filter(|group| !selected[group.expert()]) {
                    for task in group.iter() {
                        let x = rows.get(task.row, &mut row_scratch[..rows.scratch_len()])?;
                        bank.project(
                            group.expert() * l.n,
                            x,
                            &mut y[task.slot * l.n..(task.slot + 1) * l.n],
                        );
                    }
                }
                Ok(())
            };
            if let Some((cpu_output, cpu_row)) = cpu_lane.filter(|_| parallel) {
                let cpu_output = initialize(cpu_output, 0f32);
                let cpu_row = initialize(cpu_row, 0f32);
                run_projection_pair(|| cpu(cpu_output, cpu_row), || target(y, row_scratch))?;
                // Both sides have completed successfully. Merge only CPU slots;
                // no external output is published before this join.
                for group in routes.groups().filter(|group| !selected[group.expert()]) {
                    for task in group.iter() {
                        let range = task.slot * l.n..(task.slot + 1) * l.n;
                        y[range.clone()].copy_from_slice(&cpu_output[range]);
                    }
                }
            } else {
                if has_cpu {
                    cpu(y, row_scratch)?;
                }
                if has_target {
                    target(y, row_scratch)?;
                }
            }
            crate::dtype::write_dense(&mut outputs[0], y)
                .map_err(|e| error(format!("hybrid output publication: {e}")))
        }
    }
    #[allow(clippy::too_many_arguments)]
    fn foreign(
        &self,
        inputs: &[TensorView],
        expert: usize,
        l: GroupLayout,
        count: usize,
        x: &[f32],
        y: &mut [f32],
        scratch: WorkspaceView,
        bound: WorkspaceRequirement,
        use_cache: bool,
        context: KernelExecutionContext<'_>,
    ) -> Result<()> {
        let shape_x = [count, l.k];
        let stride_x = [l.k as i64, 1];
        let shape_y = [count, l.n];
        let stride_y = [l.n as i64, 1];
        let mut views: smallvec::SmallVec<[_; 8]> = smallvec::smallvec![TensorView::new(
            DevicePtr(x.as_ptr().cast()),
            DataType::Float32,
            &shape_x,
            &stride_x,
            DeviceId::cpu()
        )];
        if !use_cache {
            for operand in self.source.operands() {
                let source = &inputs[operand.source().get()];
                let offset = expert
                    .checked_mul(operand.expert_bytes())
                    .and_then(|n| n.checked_add(source.byte_offset))
                    .ok_or_else(|| error("expert source offset overflows"))?;
                views.push(
                    TensorView::new(
                        source.data,
                        operand.dtype(),
                        operand.body_shape(),
                        operand.body_strides(),
                        source.device,
                    )
                    .with_byte_offset(offset)
                    .with_backing(source.backing)
                    .with_retained_backing(source.retained_backing()),
                );
            }
        }
        let mut outputs = [TensorMut::new(
            DevicePtrMut(y.as_mut_ptr().cast()),
            DataType::Float32,
            &shape_y,
            &stride_y,
            DeviceId::cpu(),
        )];
        let metadata: smallvec::SmallVec<[_; 8]> = views
            .iter()
            .map(|v| TensorMetadata::new(v.dtype, v.shape, true))
            .collect();
        let mut run = |body: &dyn Kernel| -> Result<()> {
            let preparation = body.workspace_requirement_for_execution(
                &views,
                &outputs,
                &metadata,
                &[OutputMetadata::tensor(DataType::Float32, &shape_y)],
                if use_cache {
                    None
                } else {
                    Some(self.scratch.borrow().preparation(count))
                },
            )?;
            let resolved = preparation.resolve_execution::<EpError>(
                body,
                &views,
                None,
                WorkspaceTightFloor::Unresolved,
                |request| {
                    let WorkspaceAdmissionRequest::Fit(requirement) = request else {
                        return Err(error("target projection requested per-expert Host admission; declare bounded metadata-ready scratch"));
                    };
                    let layout = ScratchPlans::bounded_layout(requirement, bound, count)?;
                    WorkspaceLayout::new([layout])?.bind(Some(scratch))?;
                    Ok(Some(scratch))
                },
            )?;
            let layout = ScratchPlans::bounded_layout(resolved.requirement(), bound, count)?;
            let [used] = WorkspaceLayout::new([layout])?.bind(Some(scratch))?;
            body.execute_in_context(&views, &mut outputs, context.for_workspace(Some(used)))
        };
        if use_cache {
            self.cache.borrow_mut().with_program(
                &self.source,
                expert,
                self.target.as_ref(),
                &self.context,
                run,
            )
        } else {
            run(self.body.as_ref())
        }
    }
}
/// One CPU task per projection. The target stays on the caller thread because
/// Kernel is Send, not Sync. Rayon joins the CPU reader even on target failure
/// or unwind, before borrowed inputs and operation workspace can be released.
fn run_projection_pair(
    cpu: impl FnOnce() -> Result<()> + Send,
    target: impl FnOnce() -> Result<()>,
) -> Result<()> {
    let mut cpu_result = Ok(());
    let target_result = rayon::in_place_scope(|scope| {
        scope.spawn(|_| cpu_result = cpu());
        target()
    });
    target_result.and(cpu_result)
}

// SAFETY: caller owns exclusive live Host backing; each complete checked typed
// layout proves alignment, exact extent and disjointness from the other lanes.
unsafe fn initialize<'a, T: Copy>(view: WorkspaceView, value: T) -> &'a mut [T] {
    let len = view.bytes() / std::mem::size_of::<T>();
    let ptr = if len == 0 {
        std::ptr::NonNull::<T>::dangling().as_ptr()
    } else {
        view.ptr().0.cast::<T>()
    };
    for i in 0..len {
        unsafe { ptr.add(i).write(value) };
    }
    unsafe { std::slice::from_raw_parts_mut(ptr, len) }
}
impl Kernel for Dispatched {
    fn check_input_shape_rebind(
        &self,
        previous: &[Vec<usize>],
        next: &[Vec<usize>],
    ) -> std::result::Result<(), &'static str> {
        crate::kernels::expert_shapes::projection(previous, next)
    }

    fn resolve_output_shapes(
        &self,
        inputs: &[TensorMetadata<'_>],
    ) -> Result<Option<Vec<Vec<usize>>>> {
        let layout = self.projection.metadata_layout(
            inputs,
            &[OutputMetadata::Unresolved {
                dtype: DataType::Float32,
            }],
        )?;
        // The shared contract proved rank-two X and rank-two [M,S] routes.
        // Read M from X rather than dividing route count by possibly zero S.
        Ok(Some(vec![vec![
            inputs[0].shape[0],
            layout.selections,
            layout.n,
        ]]))
    }
    fn supports_strided_input(&self, index: usize) -> bool {
        // Inspect exported banks directly so the executor cannot silently
        // materialize a whole strided bank on our behalf.
        index < 5
    }
    fn capture_support(&self) -> onnx_runtime_ep_api::CaptureSupport {
        onnx_runtime_ep_api::CaptureSupport::unsupported(
            "hybrid cached expert projections may compile/evict or execute CPU misses; select eager execution",
        )
    }
    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        outputs: &[OutputMetadata<'_>],
    ) -> Result<WorkspacePreparation> {
        let l = self.projection.metadata_layout(inputs, outputs)?;
        if l.lanes == 0 {
            return match &self.projection {
                Projection::Packed(_) => {
                    Ok(WorkspacePreparation::Ready(WorkspaceRequirement::NONE))
                }
                Projection::Affine(config) => {
                    super::affine::Affine(*config).workspace_requirement(inputs, outputs)
                }
                Projection::Dense(op) => {
                    super::native::Native(*op).workspace_requirement(inputs, outputs)
                }
            };
        }
        let plan = self.plan(l)?;
        Ok(WorkspacePreparation::Ready(WorkspaceRequirement {
            capacity: onnx_runtime_ep_api::CapacityRange::new(
                plan.layout.bytes() as u64,
                plan.parallel
                    .map_or(plan.layout.bytes(), |layout| layout.bytes()) as u64,
            )
            .map_err(error)?,
            alignment: plan.layout.alignment(),
            ..WorkspaceRequirement::NONE
        }))
    }
    fn workspace_requirement_for_execution(
        &self,
        inputs: &[TensorView],
        outputs: &[TensorMut],
        metadata: &[TensorMetadata<'_>],
        facts: &[OutputMetadata<'_>],
        _: Option<WorkspacePreparation>,
    ) -> Result<WorkspaceExecutionPreparation> {
        if !outputs.is_empty() {
            self.projection.layout(inputs, outputs)?;
        }
        Ok(WorkspaceExecutionPreparation::Ready(
            self.workspace_requirement(metadata, facts)?
                .require_ready()?,
        ))
    }
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.execute(inputs, outputs, KernelExecutionContext::new(None, None))
    }
    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        context: KernelExecutionContext<'_>,
    ) -> Result<()> {
        self.execute(inputs, outputs, context)
    }
}

#[cfg(test)]
mod overlap_tests {
    use super::*;
    use std::{cell::Cell, sync::mpsc, time::Duration};

    fn pool() -> rayon::ThreadPool {
        rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap()
    }
    #[test]
    fn cpu_and_target_overlap_without_sharing_the_target_kernel() {
        pool().install(|| {
            let caller = std::thread::current().id();
            let target_state = Cell::new(0); // Deliberately not Sync.
            let (entered_tx, entered_rx) = mpsc::channel();
            let (release_tx, release_rx) = mpsc::channel();
            let mut output = [0; 2];
            let output_ref = &mut output;
            run_projection_pair(
                move || {
                    entered_tx.send(()).unwrap();
                    release_rx.recv_timeout(Duration::from_secs(5)).unwrap();
                    output_ref[0] = 17;
                    Ok(())
                },
                || {
                    assert_eq!(std::thread::current().id(), caller);
                    entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
                    target_state.set(23);
                    release_tx.send(()).unwrap();
                    Ok(())
                },
            )
            .unwrap();
            assert_eq!(output[0], 17);
            assert_eq!(target_state.get(), 23);
        });
    }
    #[test]
    fn target_failure_joins_cpu_before_borrowed_workspace_is_reused() {
        pool().install(|| {
            let mut output = [0; 4];
            let (entered_tx, entered_rx) = mpsc::channel();
            let (release_tx, release_rx) = mpsc::channel();
            let output_ref = &mut output;
            let failure = run_projection_pair(
                move || {
                    entered_tx.send(()).unwrap();
                    release_rx.recv_timeout(Duration::from_secs(5)).unwrap();
                    output_ref.fill(31);
                    Ok(())
                },
                || {
                    entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
                    release_tx.send(()).unwrap();
                    Err(error("injected target failure"))
                },
            )
            .unwrap_err();
            assert!(failure.to_string().contains("injected target failure"));
            assert_eq!(output, [31; 4]);
            output.fill(47);
            run_projection_pair(
                || {
                    output.fill(53);
                    Ok(())
                },
                || Ok(()),
            )
            .unwrap();
            assert_eq!(output, [53; 4]);
        });
    }
    #[test]
    fn cpu_failure_is_returned_after_target_completion() {
        let target_finished = Cell::new(false);
        let failure = run_projection_pair(
            || Err(error("injected CPU failure")),
            || {
                target_finished.set(true);
                Ok(())
            },
        )
        .unwrap_err();
        assert!(target_finished.get());
        assert!(failure.to_string().contains("injected CPU failure"));
    }
    #[test]
    fn target_unwind_joins_cpu_before_input_and_workspace_borrows_end() {
        let mut workspace = [0; 8];
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool().install(|| {
                let (release_tx, release_rx) = mpsc::channel();
                let workspace_ref = &mut workspace;
                run_projection_pair(
                    move || {
                        release_rx.recv_timeout(Duration::from_secs(5)).unwrap();
                        workspace_ref.fill(7);
                        Ok(())
                    },
                    || {
                        release_tx.send(()).unwrap();
                        panic!("injected target unwind")
                    },
                )
            })
        }));
        assert!(result.is_err());
        assert_eq!(workspace, [7; 8]);
    }
}
