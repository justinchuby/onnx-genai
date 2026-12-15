//! Optional independently compiled expert bodies over one source route snapshot.
//! CPU experts retain the original dot/activation implementation. Foreign bodies
//! borrow bounded staging from the same operation loan; no sub-Executor is used.
use super::*;
use onnx_runtime_ep_api::{
    DevicePtrMut, EpError, ExecutionProvider, ExpertPlacementPolicy, ExpertProgramBuilder,
    WorkspaceAdmissionRequest, WorkspaceContextKey, WorkspaceContextReader,
    WorkspaceExecutionPreparation, WorkspaceLayout, WorkspaceLifetime, WorkspaceTightFloor,
    routed_execution::{ProviderLocalRoutedDriver, RoutedDriver, RoutedProgram, dispatch_routed},
    routed_experts::{ExpertGroup, ExpertGroupIndex, ExpertRoutes, ExpertSchedule, RouteDecision},
};
use onnx_runtime_ir::{DeviceId, Graph, routed_moe::expert_body::SelectedExpertBody};
use std::{
    alloc::Layout,
    cell::{Ref, RefCell},
    mem::MaybeUninit,
    num::NonZeroUsize,
    ptr::NonNull,
    sync::Arc,
};

pub(super) fn builder(graph: &Graph, node: &Node) -> Result<Box<dyn ExpertProgramBuilder>> {
    let source = SelectedExpertBody::from_source(graph, node).map_err(error)?;
    let cold_sources = source
        .operands()
        .iter()
        .map(|operand| {
            node.inputs()[operand.source().get()]
                .filter(|&id| graph.is_constant_initializer(id))
                .and_then(|id| match graph.initializers().get(&id) {
                    Some(onnx_runtime_ir::WeightRef::Inline(tensor)) => Some(tensor.data.clone()),
                    _ => None,
                })
        })
        .collect();
    Ok(Box::new(Builder {
        config: RoutedMoe::parse(node)?,
        source,
        cold_sources,
    }))
}
struct Builder {
    config: RoutedMoe,
    source: SelectedExpertBody,
    cold_sources: Vec<Option<onnx_runtime_ir::TensorBytes>>,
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
        eligible_experts: &[usize],
        placement: ExpertPlacementPolicy,
        context: onnx_runtime_ep_api::ExpertProgramContext,
    ) -> Result<Box<dyn Kernel>> {
        if eligible_experts.is_empty()
            || eligible_experts.windows(2).any(|p| p[0] >= p[1])
            || eligible_experts
                .last()
                .is_some_and(|&id| id >= self.experts())
        {
            return Err(error(
                "eligible expert placement must be nonempty, distinct, ascending and within this source bank; supply valid global expert IDs",
            ));
        }
        let mut eligible = vec![false; self.experts()];
        for &id in eligible_experts {
            eligible[id] = true;
        }
        let cache = match placement {
            ExpertPlacementPolicy::Cached(policy) => Some(RefCell::new(
                super::cache::ExpertCache::new(policy, self.source.program(), self.cold_sources)?,
            )),
            _ => None,
        };
        Ok(Box::new(Dispatched {
            config: self.config,
            source: self.source,
            body,
            eligible,
            placement,
            scratch: RefCell::new(ScratchPlans::default()),
            context: target.workspace_preparation_context(),
            cache,
            compile_context: context,
            _target: target,
        }))
    }
}
struct Dispatched {
    config: RoutedMoe,
    source: SelectedExpertBody,
    body: Box<dyn Kernel>,
    eligible: Vec<bool>,
    placement: ExpertPlacementPolicy,
    cache: Option<RefCell<super::cache::ExpertCache>>,
    compile_context: onnx_runtime_ep_api::ExpertProgramContext,
    scratch: RefCell<ScratchPlans>,
    context: WorkspaceContextReader,
    _target: Arc<dyn ExecutionProvider>,
}
impl Dispatched {
    // Metadata only, bounded by the staging tile budget. Prefix entries never
    // change when a larger batch extends the cache. No query in the expert loop.
    fn scratch_plans(&self, rows: usize) -> Result<Ref<'_, ScratchPlans>> {
        ScratchPlans::prepare(&self.scratch, &self.context, rows, |count| {
            let shape = [count, self.source.hidden()];
            let mut inputs: smallvec::SmallVec<[_; 8]> =
                smallvec::smallvec![TensorMetadata::new(DataType::Float32, &shape, true)];
            for operand in self.source.operands() {
                inputs.push(TensorMetadata::new(
                    operand.dtype(),
                    operand.body_shape(),
                    true,
                ));
            }
            self.body.workspace_requirement(
                &inputs,
                &[OutputMetadata::tensor(DataType::Float32, &shape)],
            )
        })
    }
    fn geometry(
        &self,
        inputs: &[TensorMetadata<'_>],
        outputs: &[OutputMetadata<'_>],
    ) -> Result<Geometry> {
        let g = Geometry::new(&self.config, inputs, outputs)?;
        if (g.experts, g.hidden, g.intermediate)
            != (
                self.source.experts(),
                self.source.hidden(),
                self.source.intermediate(),
            )
        {
            return Err(error(format!(
                "routed expert geometry E/H/I={}/{}/{} differs from compiled source {}/{}/{}; rebuild this body for the new bank geometry",
                g.experts,
                g.hidden,
                g.intermediate,
                self.source.experts(),
                self.source.hidden(),
                self.source.intermediate()
            )));
        }
        Ok(g)
    }
    fn validate_operands(&self, inputs: &[TensorView]) -> Result<()> {
        for operand in self.source.operands() {
            let slot = operand.source().get();
            let view = &inputs[slot];
            view.validate().map_err(|e| {
                error(format!(
                    "compiled expert source input {slot} failed tensor validation: {e}"
                ))
            })?;
            if !view.device.is_host_accessible()
                || !view.is_contiguous()
                || view.dtype != operand.dtype()
                || view.shape != operand.source_shape()
            {
                return Err(error(format!(
                    "compiled expert source input {slot} requires contiguous Host {:?} {:?}, got {:?} {:?} on {:?}; supply the declared expert-major layout before dispatch",
                    operand.dtype(),
                    operand.source_shape(),
                    view.dtype,
                    view.shape,
                    view.device
                )));
            }
            view.byte_offset
                .checked_add(
                    operand
                        .expert_bytes()
                        .checked_mul(self.source.experts())
                        .ok_or_else(|| error("expert bank byte extent overflow"))?,
                )
                .filter(|&end| end <= isize::MAX as usize)
                .ok_or_else(|| {
                    error(format!(
                        "source input {slot} byte offset/extent exceeds addressable capacity"
                    ))
                })?;
        }
        Ok(())
    }
    fn run(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        kernel_execution_context: onnx_runtime_ep_api::resources::KernelExecutionContext<'_>,
        driver: &mut dyn RoutedDriver,
    ) -> Result<()> {
        let workspace = kernel_execution_context.workspace();
        let metadata: smallvec::SmallVec<[_; 8]> = inputs
            .iter()
            .map(|v| TensorMetadata::new(v.dtype, v.shape, !v.is_absent()))
            .collect();
        let facts: smallvec::SmallVec<[_; 1]> =
            outputs.iter().map(OutputMetadata::from_view).collect();
        let g = self.geometry(&metadata, &facts)?;
        if g.tokens == 0 {
            self.config.validate_empty(inputs, &outputs[0], &g)?;
            let routes = ExpertRoutes::empty(self.config.k)?;
            return dispatch_routed(&routes, &mut |_| Ok(()), driver);
        }
        self.validate_operands(inputs)?;
        let actual = self.config.actual(inputs, &outputs[0], &g)?;
        let preferred = Plan::preferred_rows(&g, self.config.k)?;
        let scratch = self.scratch_plans(preferred)?;
        let minimum = Plan::new(
            &g,
            self.config.k,
            1,
            scratch.entries[0].layout,
            self.placement != ExpertPlacementPolicy::StaticEligible,
        )?;
        let available = workspace.map_or(0, WorkspaceView::bytes);
        let plan = super::super::typed_workspace::largest_fitting_tile(
            preferred,
            available,
            |rows| {
                Plan::new(
                    &g,
                    self.config.k,
                    rows,
                    scratch.entries[rows - 1].layout,
                    self.placement != ExpertPlacementPolicy::StaticEligible,
                )
            },
            |plan| plan.layout.bytes(),
        )
        .unwrap_or(minimum);
        // SAFETY: Kernel workspace contract lends exclusive live Host backing,
        // disjoint from tensors, until dispatch and all synchronous bodies settle.
        let buffers = unsafe { plan.bind(workspace)? };
        let first = actual
            .first
            .validate()
            .map_err(|e| error(format!("first expert bank (inputs 2..4): {e}")))?;
        let down = actual
            .down
            .validate()
            .map_err(|e| error(format!("down expert bank (inputs 5..7): {e}")))?;
        match (first, down) {
            (Bank::Affine(first), Bank::Affine(down)) => self.compute(
                &g,
                (&actual.x, &actual.router),
                (&first, &down),
                inputs,
                plan.rows,
                &scratch,
                buffers,
                driver,
                &mut outputs[0],
                kernel_execution_context,
            ),
            (Bank::Packed(first), Bank::Packed(down)) => self.compute(
                &g,
                (&actual.x, &actual.router),
                (&first, &down),
                inputs,
                plan.rows,
                &scratch,
                buffers,
                driver,
                &mut outputs[0],
                kernel_execution_context,
            ),
            _ => Err(error(
                "compiled expert program requires matching source bank encodings; rebuild placement for this exact source decoding program",
            )),
        }
    }
    #[allow(clippy::too_many_arguments)]
    fn compute<A: Dot, B: Dot>(
        &self,
        g: &Geometry,
        rows: (&Rows<'_>, &Rows<'_>),
        banks: (&A, &B),
        inputs: &[TensorView],
        tile_rows: NonZeroUsize,
        preparations: &ScratchPlans,
        buffers: Buffers<'_>,
        driver: &mut dyn RoutedDriver,
        output: &mut TensorMut,
        kernel_execution_context: onnx_runtime_ep_api::resources::KernelExecutionContext<'_>,
    ) -> Result<()> {
        let Buffers {
            y,
            x_row,
            router,
            logits,
            probabilities,
            activated,
            gather,
            body_y,
            contributions,
            decisions,
            included,
            order,
            counts,
            starts,
            active,
            indices,
            tile_groups,
            tile_marks,
            target_decisions,
            scratch,
        } = buffers;
        let (x, router_rows) = rows;
        for (id, index) in indices.iter_mut().enumerate() {
            *index = id;
        }
        for row in 0..g.tokens {
            let source = router_rows.get(row, &mut router[..router_rows.scratch_len()])?;
            let selected = self.config.route(source, indices, logits, probabilities);
            for (rank, (&expert, &weight)) in selected.iter().zip(probabilities.iter()).enumerate()
            {
                let slot = row * self.config.k + rank;
                decisions[slot] = RouteDecision { expert, weight };
                included[slot] =
                    weight.partial_cmp(&THRESHOLD) == Some(std::cmp::Ordering::Greater);
            }
        }
        let routes = ExpertRoutes::group_masked(
            decisions,
            included,
            order,
            counts,
            starts,
            active,
            std::num::NonZeroUsize::new(self.config.k).expect("parsed positive k"),
        )?;
        // Decide each complete expert group once from this immutable snapshot,
        // before the driver or any body may execute. The default static policy
        // borrows its cold eligibility mask without scanning routed tasks.
        let use_cache = self
            .cache
            .as_ref()
            .map(|cache| {
                cache.borrow_mut().prepare(
                    self.source.program(),
                    inputs,
                    kernel_execution_context,
                    g.tokens,
                )
            })
            .transpose()?
            .unwrap_or(false);
        let selected_targets = if use_cache {
            self.cache
                .as_ref()
                .expect("cached policy")
                .borrow_mut()
                .select(&self.eligible, &routes, target_decisions)?;
            &*target_decisions
        } else if matches!(self.placement, ExpertPlacementPolicy::Cached(_)) {
            &self.eligible
        } else {
            select_targets(
                &self.eligible,
                self.placement,
                &routes,
                tile_rows,
                target_decisions,
            )?
        };
        #[cfg(feature = "tracing")]
        let calibration = crate::trace::expert_calibration_context();
        #[cfg(feature = "tracing")]
        if let Some(context) = &calibration {
            let policy = match self.placement {
                ExpertPlacementPolicy::StaticEligible => "static_eligible",
                ExpertPlacementPolicy::Cached(_) => "cached_miss_share",
                ExpertPlacementPolicy::EstimatedCosts { .. } => "estimated_costs",
            };
            for group in routes.groups() {
                // The default static path scans no group tasks unless Full
                // calibration tracing was explicitly enabled.
                crate::trace::expert_selection(
                    context,
                    group.expert(),
                    group.len(),
                    actual_tile_launches(group, tile_rows),
                    tile_rows.get(),
                    selected_targets[group.expert()],
                    policy,
                );
            }
        }
        let mut execute = |schedule: ExpertSchedule<'_>| {
            let mut decode = [0f32; 256];
            for start in (0..g.tokens).step_by(tile_rows.get()) {
                let end = (start + tile_rows.get()).min(g.tokens);
                let mut live = 0;
                for slot in start * self.config.k..end * self.config.k {
                    let expert = decisions[slot].expert;
                    if included[slot] && !tile_marks[expert] {
                        let index = routes.selected_experts().binary_search(&expert).map_err(|_| error("active tile expert is absent from its immutable route snapshot"))?;
                        tile_groups[live] = index;
                        live += 1;
                        tile_marks[expert] = true;
                    }
                }
                tile_groups[..live].sort_unstable();
                for subset in schedule.subsets() {
                    for &index in &tile_groups[..live] {
                        let Some(group) = subset.group(ExpertGroupIndex::new(index)) else {
                            continue;
                        };
                        let Some(group) = group.for_rows(start..end)? else {
                            continue;
                        };
                        #[cfg(feature = "tracing")]
                        let fragment_span = calibration.as_ref().map(|context| {
                            let target = selected_targets[group.expert()];
                            crate::trace::expert_fragment_span(
                                context,
                                group.expert(),
                                group.len(),
                                start,
                                end,
                                target,
                                if target { self._target.name() } else { "cpu" },
                            )
                        });
                        if selected_targets[group.expert()] {
                            self.foreign(
                                g,
                                inputs,
                                group,
                                x,
                                x_row,
                                gather,
                                body_y,
                                scratch,
                                preparations.entries[group.len() - 1].preparation,
                                use_cache,
                                kernel_execution_context,
                            )?;
                            for (local, task) in group.iter().enumerate() {
                                let slot = task.slot - start * self.config.k;
                                contributions[slot * g.hidden..(slot + 1) * g.hidden]
                                    .copy_from_slice(
                                        &body_y[local * g.hidden..(local + 1) * g.hidden],
                                    );
                            }
                        } else {
                            for task in group.iter() {
                                let token = x.get(task.row, &mut x_row[..x.scratch_len()])?;
                                self.config.activate_expert(
                                    g,
                                    banks.0,
                                    group.expert(),
                                    token,
                                    activated,
                                    &mut decode,
                                );
                                let slot = task.slot - start * self.config.k;
                                for (col, value) in contributions
                                    [slot * g.hidden..(slot + 1) * g.hidden]
                                    .iter_mut()
                                    .enumerate()
                                {
                                    *value = banks.1.dot(
                                        group.expert() * g.hidden + col,
                                        activated,
                                        &mut decode,
                                    );
                                }
                            }
                        }
                        #[cfg(feature = "tracing")]
                        crate::trace::expert_fragment_completed(fragment_span);
                    }
                }
                for row in start..end {
                    for rank in 0..self.config.k {
                        let slot = row * self.config.k + rank;
                        if !included[slot] {
                            continue;
                        }
                        let local = slot - start * self.config.k;
                        for col in 0..g.hidden {
                            y[row * g.hidden + col] +=
                                contributions[local * g.hidden + col] * decisions[slot].weight;
                        }
                    }
                }
                for &index in &tile_groups[..live] {
                    tile_marks[routes.selected_experts()[index]] = false;
                }
            }
            Ok(())
        };
        dispatch_routed(&routes, &mut execute, driver)?;
        super::super::write_dense_f32(output, y)
    }
    #[allow(clippy::too_many_arguments)]
    fn foreign(
        &self,
        g: &Geometry,
        inputs: &[TensorView],
        group: ExpertGroup<'_>,
        x: &Rows<'_>,
        row_scratch: &mut [f32],
        gather: &mut [f32],
        output: &mut [f32],
        scratch: WorkspaceView,
        cached: WorkspacePreparation,
        use_cache: bool,
        kernel_execution_context: onnx_runtime_ep_api::resources::KernelExecutionContext<'_>,
    ) -> Result<()> {
        for (local, task) in group.iter().enumerate() {
            let row = x.get(task.row, &mut row_scratch[..x.scratch_len()])?;
            gather[local * g.hidden..(local + 1) * g.hidden].copy_from_slice(row);
        }
        let shape = [group.len(), g.hidden];
        let strides = [g.hidden as i64, 1];
        let mut views: smallvec::SmallVec<[_; 8]> = smallvec::smallvec![TensorView::new(
            DevicePtr(gather.as_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu()
        )];
        if !use_cache {
            for operand in self.source.operands() {
                let source = &inputs[operand.source().get()];
                // Whole source extent and contiguous expert-major layout were
                // validated before reads. No pointer arithmetic or weight copy.
                let offset = source.byte_offset + group.expert() * operand.expert_bytes();
                views.push(
                    TensorView::new(
                        source.data,
                        operand.dtype(),
                        operand.body_shape(),
                        operand.body_strides(),
                        source.device,
                    )
                    .with_byte_offset(offset)
                    // Preserve the original bank range; byte_offset already
                    // includes the expert slice. A source catalog must validate
                    // this provenance before granting an owned immutable import.
                    .with_backing(source.backing)
                    .with_retained_backing(source.retained_backing()),
                );
            }
        }
        let destination = TensorMut::new(
            DevicePtrMut(output.as_mut_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        let mut destinations = [destination];
        let metadata: smallvec::SmallVec<[_; 8]> = views
            .iter()
            .map(|v| TensorMetadata::new(v.dtype, v.shape, true))
            .collect();
        let mut run = |body: &dyn Kernel| -> Result<()> {
            let preparation = body.workspace_requirement_for_execution(
                &views,
                &destinations,
                &metadata,
                &[OutputMetadata::tensor(DataType::Float32, &shape)],
                if use_cache { None } else { Some(cached) },
            )?;
            // Resolve actual-view and optional Bind preparation inside the existing
            // lane. HostAdmission is explicitly unsupported: no expert-level loans.
            let bound = cached.require_ready()?;
            let resolved = preparation.resolve_execution::<EpError>(
            body, &views, None, WorkspaceTightFloor::Unresolved,
            |request| {
                let WorkspaceAdmissionRequest::Fit(requirement) = request else {
                    return Err(error("expert body requested Host admission; declare bounded Ready/Bind scratch to reuse the operation loan"));
                };
                let layout = ScratchPlans::bounded_layout(requirement, bound, group.len())?;
                WorkspaceLayout::new([layout])?.bind(Some(scratch))?;
                Ok(Some(scratch))
            },
        )?;
            // Keep the preparation guard through synchronous execution, including
            // failures. Even zero demand gets an explicit lane, never hidden grants.
            let layout = ScratchPlans::bounded_layout(resolved.requirement(), bound, group.len())?;
            let [used] = WorkspaceLayout::new([layout])?.bind(Some(scratch))?;
            body.execute_in_context(
                &views,
                &mut destinations,
                kernel_execution_context.for_workspace(Some(used)),
            )
        };
        if let Some(cache) = self.cache.as_ref().filter(|_| use_cache) {
            cache.borrow_mut().with_program(
                self.source.program(),
                group.expert(),
                self._target.as_ref(),
                &self.compile_context,
                run,
            )
        } else {
            run(self.body.as_ref())
        }
    }
}
impl Kernel for Dispatched {
    fn check_input_shape_rebind(
        &self,
        previous: &[Vec<usize>],
        next: &[Vec<usize>],
    ) -> std::result::Result<(), &'static str> {
        crate::kernels::expert_shapes::selected_routed(previous, next)
    }

    fn resolve_output_shapes(
        &self,
        inputs: &[TensorMetadata<'_>],
    ) -> Result<Option<Vec<Vec<usize>>>> {
        self.geometry(
            inputs,
            &[OutputMetadata::Unresolved {
                dtype: DataType::Float32,
            }],
        )?;
        Ok(Some(vec![inputs[0].shape.to_vec()]))
    }
    fn capture_support(&self) -> onnx_runtime_ep_api::CaptureSupport {
        if self.cache.is_some() {
            onnx_runtime_ep_api::CaptureSupport::unsupported(
                "cached hybrid experts may compile/evict target programs and execute CPU misses; use eager routed execution or disable Cached placement for device-graph capture",
            )
        } else {
            onnx_runtime_ep_api::CaptureSupport::Supported
        }
    }
    fn supports_strided_input(&self, index: usize) -> bool {
        // Inspect bank strides ourselves and reject them before reading; never
        // ask the executor to materialize an entire strided expert bank.
        index < 8
    }
    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        outputs: &[OutputMetadata<'_>],
    ) -> Result<WorkspacePreparation> {
        let g = self.geometry(inputs, outputs)?;
        if g.tokens == 0 {
            return Ok(WorkspacePreparation::Ready(WorkspaceRequirement::NONE));
        }
        // The target has its own workspace context. Do not pretend the outer
        // CPU provider key covers it: resolve the cached target prefix at the
        // live preparation boundary, before parent resource admission.
        Ok(WorkspacePreparation::Deferred)
    }
    fn workspace_requirement_for_execution(
        &self,
        _inputs: &[TensorView],
        _outputs: &[TensorMut],
        inputs: &[TensorMetadata<'_>],
        outputs: &[OutputMetadata<'_>],
        _cached: Option<WorkspacePreparation>,
    ) -> Result<WorkspaceExecutionPreparation> {
        let g = self.geometry(inputs, outputs)?;
        if g.tokens == 0 {
            return Ok(WorkspaceExecutionPreparation::Ready(
                WorkspaceRequirement::NONE,
            ));
        }
        let rows = Plan::preferred_rows(&g, self.config.k)?;
        let scratch = self.scratch_plans(rows)?;
        let minimum = Plan::new(
            &g,
            self.config.k,
            1,
            scratch.entries[0].layout,
            self.placement != ExpertPlacementPolicy::StaticEligible,
        )?;
        let preferred = Plan::new(
            &g,
            self.config.k,
            rows,
            scratch.entries[rows - 1].layout,
            self.placement != ExpertPlacementPolicy::StaticEligible,
        )?;
        Ok(WorkspaceExecutionPreparation::Ready(WorkspaceRequirement {
            capacity: onnx_runtime_ep_api::CapacityRange::new(
                minimum.layout.bytes() as u64,
                preferred.layout.bytes() as u64,
            )
            .expect("monotone tile layout"),
            alignment: preferred.layout.alignment(),
            ..WorkspaceRequirement::NONE
        }))
    }
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.run(
            inputs,
            outputs,
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(None, None),
            &mut ProviderLocalRoutedDriver,
        )
    }
    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        kernel_execution_context: onnx_runtime_ep_api::resources::KernelExecutionContext<'_>,
    ) -> Result<()> {
        self.run(
            inputs,
            outputs,
            kernel_execution_context,
            &mut ProviderLocalRoutedDriver,
        )
    }
    fn routed_program(&self) -> Option<&dyn RoutedProgram> {
        Some(self)
    }
}
impl RoutedProgram for Dispatched {
    fn execute_routed(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        kernel_execution_context: onnx_runtime_ep_api::resources::KernelExecutionContext<'_>,
        driver: &mut dyn RoutedDriver,
    ) -> Result<()> {
        self.run(inputs, outputs, kernel_execution_context, driver)
    }
}

// Stable expert buckets are sorted by original slot, hence token-row tile IDs
// are nondecreasing. Count actual nonempty fragments, including sparse holes.
fn actual_tile_launches(group: ExpertGroup<'_>, tile_rows: NonZeroUsize) -> usize {
    let mut previous = None;
    let mut launches = 0;
    for task in group.iter() {
        let tile = task.row / tile_rows;
        if previous != Some(tile) {
            launches += 1;
            previous = Some(tile);
        }
    }
    launches
}
fn select_targets<'a>(
    eligible: &'a [bool],
    placement: ExpertPlacementPolicy,
    routes: &ExpertRoutes<'_>,
    tile_rows: NonZeroUsize,
    decisions: &'a mut [bool],
) -> Result<&'a [bool]> {
    if placement == ExpertPlacementPolicy::StaticEligible {
        return Ok(eligible);
    }
    if decisions.len() != eligible.len() {
        return Err(error(
            "dynamic expert placement decision storage differs from the admitted expert bank; prepare the complete operation workspace",
        ));
    }
    decisions.fill(false);
    for group in routes.groups() {
        if eligible[group.expert()] {
            let launches = actual_tile_launches(group, tile_rows);
            decisions[group.expert()] = placement.select_target(group.len(), launches)
                .map_err(|source| error(format!(
                    "expert {} placement for {} complete-group rows and {launches} actual tile fragments: {source}",
                    group.expert(), group.len()
                )))?;
        }
    }
    Ok(decisions)
}

// Scratch need not grow monotonically with group size (backend algorithms can
// switch). A prefix maximum covers every subgroup of an admitted tile.
#[derive(Default)]
pub(crate) struct ScratchPlans {
    context: Option<WorkspaceContextKey>,
    entries: Vec<ScratchEntry>,
}
struct ScratchEntry {
    layout: Layout,
    preparation: WorkspacePreparation,
}
fn scratch_error(message: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("expert body workspace: {message}"))
}
impl ScratchPlans {
    /// Cross-provider calls pay a synchronous boundary per fragment. Prefer a
    /// coarse but bounded Host staging batch; the one-row floor and actual-loan
    /// fit remain authoritative. Target scratch and operation-wide outputs are
    /// accounted separately by the complete caller layout.
    pub(crate) fn preferred_tile_rows(rows: usize, bytes_per_row: usize) -> usize {
        const STAGING_BYTES: usize = 1024 * 1024;
        rows.min((STAGING_BYTES / bytes_per_row.max(1)).max(1))
    }
    /// Prepare only missing group sizes under one stable target context. Failed
    /// growth or a changing context leaves the previous prefix cache intact.
    pub(crate) fn prepare<'a>(
        storage: &'a RefCell<Self>,
        reader: &WorkspaceContextReader,
        rows: usize,
        mut query: impl FnMut(usize) -> Result<WorkspacePreparation>,
    ) -> Result<Ref<'a, Self>> {
        let context = reader.read();
        let cache = storage.borrow();
        let same_context = cache.context == Some(context);
        let cached = if same_context { cache.entries.len() } else { 0 };
        let mut prefix = if same_context {
            cache.entries.last().map(|e| e.layout)
        } else {
            None
        }
        .unwrap_or(Layout::new::<()>());
        drop(cache);
        if cached < rows {
            let mut added = Vec::new();
            for count in cached + 1..=rows {
                let preparation = query(count).map_err(|e| {
                    scratch_error(format!("metadata preparation for {count} rows: {e}"))
                })?;
                prefix = Self::extend(prefix, preparation, count)?;
                added.push(ScratchEntry {
                    layout: prefix,
                    preparation,
                });
            }
            if reader.read() != context {
                return Err(scratch_error(
                    "target EP workspace context changed during scratch preparation; retry with a stable context",
                ));
            }
            let mut cache = storage.borrow_mut();
            if !same_context {
                cache.entries.clear();
            }
            cache.context = Some(context);
            cache.entries.extend(added);
        }
        Ok(storage.borrow())
    }
    pub(crate) fn layout(&self, rows: usize) -> Layout {
        self.entries[rows - 1].layout
    }
    pub(crate) fn preparation(&self, rows: usize) -> WorkspacePreparation {
        self.entries[rows - 1].preparation
    }

    pub(crate) fn bounded_layout(
        requirement: WorkspaceRequirement,
        bound: WorkspaceRequirement,
        rows: usize,
    ) -> Result<Layout> {
        let layout = Self::extend(
            Layout::new::<()>(),
            WorkspacePreparation::Ready(requirement),
            rows,
        )?;
        if layout.size() as u64 > bound.capacity.minimum() || layout.align() > bound.alignment {
            return Err(scratch_error(format!(
                "expert body execution scratch {requirement:?} exceeds its metadata bound {bound:?} for {rows} rows; declare a safe metadata upper bound before operation admission"
            )));
        }
        Ok(layout)
    }
    pub(crate) fn extend(
        previous: Layout,
        preparation: WorkspacePreparation,
        rows: usize,
    ) -> Result<Layout> {
        let requirement = preparation.require_ready().map_err(|e| scratch_error(format!(
            "expert body scratch for {rows} rows must resolve from metadata before operation admission: {e}; provide a metadata-ready target body"
        )))?;
        if requirement.lifetime != WorkspaceLifetime::StepScoped {
            return Err(scratch_error(format!(
                "expert body scratch for {rows} rows requests SessionPersistent retention; use a StepScoped body workspace because the operation lends only synchronous scratch"
            )));
        }
        let bytes = usize::try_from(requirement.capacity.minimum()).map_err(|_| {
            scratch_error(format!(
                "expert body scratch for {rows} rows exceeds addressable capacity"
            ))
        })?;
        let current = Layout::from_size_align(bytes, requirement.alignment)
            .map_err(|e| scratch_error(format!("invalid expert body scratch for {rows} rows ({bytes} bytes, alignment {}): {e}; declare an addressable layout", requirement.alignment)))?;
        Layout::from_size_align(previous.size().max(current.size()), previous.align().max(current.align()))
            .map_err(|e| scratch_error(format!("expert scratch prefix through {rows} rows is unaddressable: {e}; reduce the target scratch requirement")))
    }
}

struct Plan {
    layout: WorkspaceLayout<20>,
    rows: NonZeroUsize,
}
impl Plan {
    fn preferred_rows(g: &Geometry, k: usize) -> Result<usize> {
        let per_row = k
            .checked_add(2)
            .and_then(|n| n.checked_mul(g.hidden))
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| {
                error("expert tile row byte count overflows; reduce hidden width or k")
            })?;
        Ok(ScratchPlans::preferred_tile_rows(g.tokens, per_row))
    }
    fn new(g: &Geometry, k: usize, rows: usize, scratch: Layout, dynamic: bool) -> Result<Self> {
        let rows = NonZeroUsize::new(rows).filter(|rows| rows.get() <= g.tokens)
            .ok_or_else(|| error(format!("expert tile requires 1..={} rows, got {rows}; use a nonempty tile within the prepared batch", g.tokens)))?;
        let product = |a: usize, b| {
            a.checked_mul(b).ok_or_else(|| {
                error(
                    "expert operation workspace extent overflows; reduce token/hidden/k dimensions",
                )
            })
        };
        let routes = product(g.tokens, k)?;
        let row_values = product(rows.get(), g.hidden)?;
        let contributions = product(row_values, k)?;
        let f = |name, n| array::<f32>(name, n);
        let u = |name, n| array::<usize>(name, n);
        let layout = WorkspaceLayout::new([
            f("Y staging", product(g.tokens, g.hidden)?)?,
            f("X row", g.hidden)?,
            f("router row", g.experts)?,
            f("selected logits", k)?,
            f("selected probabilities", k)?,
            f("activated row", g.intermediate)?,
            f("gathered tile", row_values)?,
            f("body output tile", row_values)?,
            f("contribution tile", contributions)?,
            array::<RouteDecision>("route decisions", routes)?,
            array::<bool>("source activity", routes)?,
            u("bucket slots", routes)?,
            u("expert cursors", g.experts)?,
            u(
                "expert starts",
                g.experts
                    .checked_add(1)
                    .ok_or_else(|| error("expert prefix count overflow"))?,
            )?,
            u("active experts", g.experts)?,
            u("TopK indices", g.experts)?,
            u("tile groups", g.experts)?,
            array::<bool>("tile membership", g.experts)?,
            // Static placement keeps the exact previous byte floor/offsets.
            array::<bool>(
                "complete group target decisions",
                if dynamic { g.experts } else { 0 },
            )?,
            scratch,
        ])
        .map_err(|e| error(format!("cannot plan expert operation: {e}")))?;
        Ok(Self { layout, rows })
    }
    /// # Safety
    /// Same exclusive Host workspace contract as Dispatched::run. Binding the
    /// complete layout precedes initialization or any source payload read.
    unsafe fn bind<'a>(&self, workspace: Option<WorkspaceView>) -> Result<Buffers<'a>> {
        let [
            y,
            x_row,
            router,
            logits,
            probabilities,
            activated,
            gather,
            body_y,
            contributions,
            decisions,
            included,
            order,
            counts,
            starts,
            active,
            indices,
            tile_groups,
            tile_marks,
            target_decisions,
            scratch,
        ] = self
            .layout
            .bind(workspace)
            .map_err(|e| error(format!("expert operation workspace: {e}")))?;
        // SAFETY: checked layout proves each type's size/alignment/disjointness;
        // caller proves Host lifetime/exclusivity. All exposed values initialize.
        Ok(unsafe {
            Buffers {
                y: initialize(y, 0.),
                x_row: initialize(x_row, 0.),
                router: initialize(router, 0.),
                logits: initialize(logits, 0.),
                probabilities: initialize(probabilities, 0.),
                activated: initialize(activated, 0.),
                gather: initialize(gather, 0.),
                body_y: initialize(body_y, 0.),
                contributions: initialize(contributions, 0.),
                decisions: initialize(
                    decisions,
                    RouteDecision {
                        expert: 0,
                        weight: 0.,
                    },
                ),
                included: initialize(included, false),
                order: uninitialized(order),
                counts: initialize(counts, 0),
                starts: initialize(starts, 0),
                active: initialize(active, 0),
                indices: initialize(indices, 0),
                tile_groups: initialize(tile_groups, 0),
                tile_marks: initialize(tile_marks, false),
                target_decisions: initialize(target_decisions, false),
                scratch,
            }
        })
    }
}
fn array<T>(name: &str, count: usize) -> Result<Layout> {
    Layout::array::<T>(count).map_err(|e| {
        error(format!(
            "expert {name} workspace ({count} elements) is unaddressable: {e}"
        ))
    })
}
// SAFETY: caller proves type layout, live exclusive Host lifetime and disjointness.
unsafe fn uninitialized<'a, T>(view: WorkspaceView) -> &'a mut [MaybeUninit<T>] {
    let n = view.bytes() / std::mem::size_of::<T>();
    let pointer = if n == 0 {
        NonNull::dangling().as_ptr()
    } else {
        view.ptr().0.cast::<MaybeUninit<T>>()
    };
    unsafe { std::slice::from_raw_parts_mut(pointer, n) }
}
// SAFETY: same proof as uninitialized, followed by complete typed initialization.
unsafe fn initialize<'a, T: Copy>(view: WorkspaceView, value: T) -> &'a mut [T] {
    let storage = unsafe { uninitialized::<T>(view) };
    storage.fill(MaybeUninit::new(value));
    unsafe { std::slice::from_raw_parts_mut(storage.as_mut_ptr().cast(), storage.len()) }
}
struct Buffers<'a> {
    y: &'a mut [f32],
    x_row: &'a mut [f32],
    router: &'a mut [f32],
    logits: &'a mut [f32],
    probabilities: &'a mut [f32],
    activated: &'a mut [f32],
    gather: &'a mut [f32],
    body_y: &'a mut [f32],
    contributions: &'a mut [f32],
    decisions: &'a mut [RouteDecision],
    included: &'a mut [bool],
    order: &'a mut [MaybeUninit<usize>],
    counts: &'a mut [usize],
    starts: &'a mut [usize],
    active: &'a mut [usize],
    indices: &'a mut [usize],
    tile_groups: &'a mut [usize],
    tile_marks: &'a mut [bool],
    target_decisions: &'a mut [bool],
    scratch: WorkspaceView,
}

#[cfg(test)]
mod scratch_tests {
    use super::*;
    fn ready(size: u64, alignment: usize) -> WorkspacePreparation {
        WorkspacePreparation::Ready(WorkspaceRequirement {
            capacity: onnx_runtime_ep_api::CapacityRange::exact(size),
            alignment,
            ..WorkspaceRequirement::NONE
        })
    }
    #[test]
    fn scratch_metadata_prefix_is_reused_and_growth_is_transactional() {
        use std::sync::atomic::{AtomicU64, Ordering};
        static EPOCH: AtomicU64 = AtomicU64::new(1);
        fn context() -> WorkspaceContextKey {
            WorkspaceContextKey::new(EPOCH.load(Ordering::Relaxed))
        }
        let reader = WorkspaceContextReader::new(context);
        let storage = RefCell::new(ScratchPlans::default());
        let mut queries = Vec::new();
        let prepared = ScratchPlans::prepare(&storage, &reader, 3, |row| {
            queries.push(row);
            Ok(ready((4 - row) as u64 * 16, 16))
        })
        .unwrap();
        assert_eq!(queries, [1, 2, 3]);
        assert_eq!(prepared.layout(3).size(), 48);
        drop(prepared);
        let prepared = ScratchPlans::prepare(&storage, &reader, 2, |_| {
            panic!("warm metadata must not be queried again")
        })
        .unwrap();
        assert_eq!(prepared.layout(2).size(), 48);
        drop(prepared);
        let failure = ScratchPlans::prepare(&storage, &reader, 5, |row| {
            if row == 5 {
                Err(error("injected metadata failure"))
            } else {
                Ok(ready(128, 16))
            }
        });
        assert!(failure.is_err());
        assert_eq!(storage.borrow().entries.len(), 3);
        EPOCH.store(2, Ordering::Relaxed);
        let prepared = ScratchPlans::prepare(&storage, &reader, 2, |_| Ok(ready(32, 16))).unwrap();
        assert_eq!(prepared.entries.len(), 2);
        assert_eq!(prepared.layout(2).size(), 32);
        drop(prepared);
        EPOCH.store(3, Ordering::Relaxed);
        let failure = ScratchPlans::prepare(&storage, &reader, 2, |_| {
            EPOCH.store(4, Ordering::Relaxed);
            Ok(ready(64, 16))
        });
        assert!(failure.is_err());
        assert_eq!(storage.borrow().context, Some(WorkspaceContextKey::new(2)));
        assert_eq!(storage.borrow().entries.len(), 2);
    }
    #[test]
    fn scratch_prefix_covers_nonmonotone_sizes_and_alignment() {
        let first = ScratchPlans::extend(Layout::new::<()>(), ready(64, 64), 1).unwrap();
        let second = ScratchPlans::extend(first, ready(512, 128), 2).unwrap();
        let third = ScratchPlans::extend(second, ready(16, 16), 3).unwrap();
        assert_eq!((first.size(), first.align()), (64, 64));
        assert_eq!((second.size(), second.align()), (512, 128));
        assert_eq!((third.size(), third.align()), (512, 128));
        let aligned = ScratchPlans::extend(third, ready(0, 256), 4).unwrap();
        assert_eq!((aligned.size(), aligned.align()), (512, 256));
    }
    #[test]
    fn live_scratch_cannot_exceed_the_cached_metadata_bound() {
        let bound = ready(64, 64).require_ready().unwrap();
        for bad in [ready(65, 64), ready(0, 128)] {
            let message = ScratchPlans::bounded_layout(bad.require_ready().unwrap(), bound, 2)
                .unwrap_err()
                .to_string();
            assert!(
                message.contains("metadata bound") && message.contains("2 rows"),
                "{message}"
            );
        }
        let optional = WorkspaceRequirement {
            capacity: onnx_runtime_ep_api::CapacityRange::new(16, 4096).unwrap(),
            alignment: 16,
            ..WorkspaceRequirement::NONE
        };
        let fitting = ScratchPlans::bounded_layout(optional, bound, 1).unwrap();
        assert_eq!((fitting.size(), fitting.align()), (16, 16));
        let zero = ScratchPlans::bounded_layout(WorkspaceRequirement::NONE, bound, 1).unwrap();
        assert_eq!(zero.size(), 0);
        let persistent_zero = WorkspaceRequirement {
            lifetime: WorkspaceLifetime::SessionPersistent,
            ..WorkspaceRequirement::NONE
        };
        assert!(ScratchPlans::bounded_layout(persistent_zero, bound, 1).is_err());
    }
    #[test]
    fn scratch_rejects_unresolved_persistent_and_unaddressable_requirements() {
        let empty = Layout::new::<()>();
        let message = ScratchPlans::extend(empty, WorkspacePreparation::Deferred, 2)
            .unwrap_err()
            .to_string();
        assert!(
            message.contains("2 rows") && message.contains("metadata"),
            "{message}"
        );
        let persistent = WorkspacePreparation::Ready(WorkspaceRequirement {
            lifetime: WorkspaceLifetime::SessionPersistent,
            ..WorkspaceRequirement::NONE
        });
        assert!(
            ScratchPlans::extend(empty, persistent, 1)
                .unwrap_err()
                .to_string()
                .contains("StepScoped")
        );
        for invalid in [ready(1, 3), ready(u64::MAX, 1)] {
            assert!(ScratchPlans::extend(empty, invalid, 1).is_err());
        }
        // Each individual layout fits, but combining a large size with a
        // stronger alignment can exceed Layout's addressable padded extent.
        let huge = Layout::from_size_align(isize::MAX as usize, 1).unwrap();
        assert!(ScratchPlans::extend(huge, ready(0, 2), 2).is_err());
    }
}

#[cfg(test)]
mod placement_tests {
    use super::*;
    use onnx_runtime_ep_api::ExpertCostEstimate;

    #[test]
    fn complete_group_selection_counts_sparse_tile_fragments_and_repeats() {
        let policy = ExpertPlacementPolicy::EstimatedCosts {
            cpu: ExpertCostEstimate::new(10, 0),
            target: ExpertCostEstimate::new(1, 10),
        };
        let eligible = [false, true];
        let mut selections = [false; 2];
        for (expert_rows, expect_target, fragments) in [
            ([0, 1, 2], true, 2),
            ([0, 2, 4], false, 3),
            ([0, 1, 2], true, 2),
        ] {
            let decisions: Vec<_> = (0..6)
                .map(|row| RouteDecision {
                    expert: usize::from(expert_rows.contains(&row)),
                    weight: 1.,
                })
                .collect();
            let mut order = [MaybeUninit::uninit(); 6];
            let mut counts = [0; 2];
            let mut starts = [0; 3];
            let mut active = [0; 2];
            let routes = ExpertRoutes::group(
                &decisions,
                &mut order,
                &mut counts,
                &mut starts,
                &mut active,
                NonZeroUsize::new(1).unwrap(),
            )
            .unwrap();
            let group = routes.groups().find(|group| group.expert() == 1).unwrap();
            assert_eq!(group.len(), 3);
            assert_eq!(
                actual_tile_launches(group, NonZeroUsize::new(2).unwrap()),
                fragments
            );
            assert_eq!(group.slots(), expert_rows);
            let selected = select_targets(
                &eligible,
                policy,
                &routes,
                NonZeroUsize::new(2).unwrap(),
                &mut selections,
            )
            .unwrap();
            assert_eq!(selected, &[false, expect_target]);
            assert_eq!(
                group.slots(),
                expert_rows,
                "selection must borrow the same frozen route slots"
            );
        }
    }

    #[test]
    fn repeated_occurrences_and_nonfinite_weights_do_not_change_group_selection_or_slots() {
        let decisions = [
            RouteDecision {
                expert: 1,
                weight: 0.,
            },
            RouteDecision {
                expert: 1,
                weight: -0.,
            },
            RouteDecision {
                expert: 1,
                weight: f32::NAN,
            },
            RouteDecision {
                expert: 0,
                weight: 1.,
            },
            RouteDecision {
                expert: 1,
                weight: 2.,
            },
            RouteDecision {
                expert: 0,
                weight: 1.,
            },
        ];
        let mut order = [MaybeUninit::uninit(); 6];
        let mut counts = [0; 2];
        let mut starts = [0; 3];
        let mut active = [0; 2];
        let routes = ExpertRoutes::group(
            &decisions,
            &mut order,
            &mut counts,
            &mut starts,
            &mut active,
            NonZeroUsize::new(2).unwrap(),
        )
        .unwrap();
        let group = routes.groups().find(|group| group.expert() == 1).unwrap();
        let bits: Vec<_> = group.iter().map(|task| task.weight.to_bits()).collect();
        assert_eq!(group.slots(), &[0, 1, 2, 4]);
        assert_eq!(
            actual_tile_launches(group, NonZeroUsize::new(2).unwrap()),
            2
        );
        let mut selected = [false; 2];
        assert_eq!(
            select_targets(
                &[false, true],
                ExpertPlacementPolicy::EstimatedCosts {
                    cpu: ExpertCostEstimate::new(10, 0),
                    target: ExpertCostEstimate::new(0, 0),
                },
                &routes,
                NonZeroUsize::new(2).unwrap(),
                &mut selected
            )
            .unwrap(),
            &[false, true]
        );
        assert_eq!(
            group
                .iter()
                .map(|task| task.weight.to_bits())
                .collect::<Vec<_>>(),
            bits
        );
    }

    #[test]
    fn static_placement_borrows_cold_mask_without_dynamic_storage_or_costs() {
        let routes = ExpertRoutes::empty(1).unwrap();
        let eligible = [false, true, false];
        let selected = select_targets(
            &eligible,
            ExpertPlacementPolicy::StaticEligible,
            &routes,
            NonZeroUsize::new(2).unwrap(),
            &mut [],
        )
        .unwrap();
        assert!(std::ptr::eq(selected.as_ptr(), eligible.as_ptr()));
        assert_eq!(selected, eligible);
    }

    #[test]
    fn overflow_identifies_expert_and_backend_then_healthy_selection_retries() {
        let decisions = [RouteDecision {
            expert: 1,
            weight: 1.,
        }; 2];
        let mut order = [MaybeUninit::uninit(); 2];
        let mut counts = [0; 2];
        let mut starts = [0; 3];
        let mut active = [0; 2];
        let routes = ExpertRoutes::group(
            &decisions,
            &mut order,
            &mut counts,
            &mut starts,
            &mut active,
            NonZeroUsize::new(1).unwrap(),
        )
        .unwrap();
        let mut selected = [false; 2];
        let error = select_targets(
            &[false, true],
            ExpertPlacementPolicy::EstimatedCosts {
                cpu: ExpertCostEstimate::new(u64::MAX, 0),
                target: ExpertCostEstimate::new(0, 0),
            },
            &routes,
            NonZeroUsize::new(2).unwrap(),
            &mut selected,
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("expert 1")
                && error.contains("CPU")
                && error.contains("2 complete-group rows")
                && error.contains("overflows"),
            "{error}"
        );
        assert_eq!(
            select_targets(
                &[false, true],
                ExpertPlacementPolicy::EstimatedCosts {
                    cpu: ExpertCostEstimate::new(10, 0),
                    target: ExpertCostEstimate::new(0, 0),
                },
                &routes,
                NonZeroUsize::new(2).unwrap(),
                &mut selected
            )
            .unwrap(),
            &[false, true]
        );
    }
}
