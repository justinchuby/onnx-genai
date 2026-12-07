//! Independently placed packed projections over the source's original route IDs.
//! Gate, activation and down-projection ordering stays in the enclosing graph.
use super::{Packed, RouteSource, error};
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
const OP: &str = "PackedGroupedMatMul";

pub(crate) fn builder(graph: &Graph, node: &Node) -> Result<Box<dyn ExpertProgramBuilder>> {
    let source = ExpertTensorProgram::from_packed_projection(graph, node).map_err(error)?;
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
        metadata: Metadata::from_node(node).map_err(error)?,
    }))
}
struct Builder {
    source: ExpertTensorProgram,
    cold: Vec<Option<TensorBytes>>,
    metadata: Metadata,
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
                "independent packed projection placement currently requires Cached policy; select Cached or leave expert placement disabled",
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
            native: Packed {
                metadata: self.metadata,
            },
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
    native: Packed,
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
        let tile = l.routes.min((256 * 1024 / width.max(1)).max(1));
        let prepared =
            ScratchPlans::prepare(&self.scratch, &self.workspace_context, tile, |rows| {
                let x = [rows, l.k];
                let y = [rows, l.n];
                let mut inputs: smallvec::SmallVec<[_; 2]> =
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
        Ok(Plan {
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
        let l = packed_group_layout(&self.native.metadata, inputs, outputs)?;
        if l.lanes == 0 {
            return Ok(());
        }
        let plan = self.plan(l)?;
        let bank = crate::kernels::packed_bank::Prepared::new(
            OP,
            "packed weights",
            &inputs[1],
            &self.native.metadata,
        )?;
        let rows = Rows::new(OP, "X", &inputs[0])?;
        let route_source = RouteSource::new(Op::GroupedMatMul { transposed: true }, &inputs[2])?;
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
        ] = plan.layout.bind(context.workspace())?;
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
            let bank = bank.read();
            let mut weights = [0f32; 256];
            #[cfg(feature = "tracing")]
            if let Some(trace) = crate::trace::expert_calibration_context() {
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
                            .with("large_batch_bypass", !use_cache),
                    ),
                );
            }
            for group in routes.groups() {
                if !selected[group.expert()] {
                    for task in group.iter() {
                        let x = rows.get(task.row, &mut row_scratch[..rows.scratch_len()])?;
                        let slot = task.slot;
                        for (column, value) in
                            y[slot * l.n..(slot + 1) * l.n].iter_mut().enumerate()
                        {
                            *value = bank.dot(group.expert() * l.n + column, x, &mut weights);
                        }
                    }
                    continue;
                }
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
        let mut operand_strides = Vec::new();
        let mut views: smallvec::SmallVec<[_; 2]> = smallvec::smallvec![TensorView::new(
            DevicePtr(x.as_ptr().cast()),
            DataType::Float32,
            &shape_x,
            &stride_x,
            DeviceId::cpu()
        )];
        let mut cache = self.cache.borrow_mut();
        let body = if use_cache {
            cache.program(&self.source, expert, self.target.as_ref(), &self.context)?
        } else {
            self.body.as_ref()
        };
        if !use_cache {
            for operand in self.source.operands() {
                let source = &inputs[operand.source().get()];
                let offset = expert
                    .checked_mul(operand.expert_bytes())
                    .and_then(|n| n.checked_add(source.byte_offset))
                    .ok_or_else(|| error("expert source offset overflows"))?;
                let mut stride = 1usize;
                let mut strides = vec![0i64; operand.body_shape().len()];
                for (index, &d) in operand.body_shape().iter().enumerate().rev() {
                    strides[index] =
                        i64::try_from(stride).map_err(|_| error("expert stride exceeds INT64"))?;
                    stride = stride
                        .checked_mul(d)
                        .ok_or_else(|| error("expert stride overflows"))?;
                }
                operand_strides.push((source, offset, strides));
            }
            for (operand, (source, offset, strides)) in
                self.source.operands().iter().zip(&operand_strides)
            {
                views.push(
                    TensorView::new(
                        source.data,
                        operand.dtype(),
                        operand.body_shape(),
                        strides,
                        source.device,
                    )
                    .with_byte_offset(*offset)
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
        let metadata: smallvec::SmallVec<[_; 2]> = views
            .iter()
            .map(|v| TensorMetadata::new(v.dtype, v.shape, true))
            .collect();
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
        let resolved=preparation.resolve_execution::<EpError>(body,&views,None,WorkspaceTightFloor::Unresolved,|request| {
            let WorkspaceAdmissionRequest::Fit(requirement)=request else {return Err(error("target projection requested per-expert Host admission; declare bounded metadata-ready scratch"));};
            let layout=ScratchPlans::bounded_layout(requirement,bound,count)?;
            WorkspaceLayout::new([layout])?.bind(Some(scratch))?;
            Ok(Some(scratch))
        })?;
        let layout = ScratchPlans::bounded_layout(resolved.requirement(), bound, count)?;
        let [used] = WorkspaceLayout::new([layout])?.bind(Some(scratch))?;
        body.execute_in_context(&views, &mut outputs, context.for_workspace(Some(used)))
    }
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
    fn resolve_output_shapes(
        &self,
        inputs: &[TensorMetadata<'_>],
    ) -> Result<Option<Vec<Vec<usize>>>> {
        let layout = packed_group_metadata_layout(
            &self.native.metadata,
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
        matches!(index, 0 | 2)
    }
    fn capture_support(&self) -> onnx_runtime_ep_api::CaptureSupport {
        onnx_runtime_ep_api::CaptureSupport::unsupported(
            "hybrid cached packed projections may compile/evict or execute CPU misses; select eager execution",
        )
    }
    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        outputs: &[OutputMetadata<'_>],
    ) -> Result<WorkspacePreparation> {
        let l = packed_group_metadata_layout(&self.native.metadata, inputs, outputs)?;
        if l.lanes == 0 {
            return Ok(WorkspacePreparation::Ready(WorkspaceRequirement::NONE));
        }
        let plan = self.plan(l)?;
        Ok(WorkspacePreparation::Ready(WorkspaceRequirement {
            capacity: onnx_runtime_ep_api::CapacityRange::exact(plan.layout.bytes() as u64),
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
            packed_group_layout(&self.native.metadata, inputs, outputs)?;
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
