//! Optional independently compiled expert bodies over one source route snapshot.
//! CPU experts retain the original dot/activation implementation. Foreign bodies
//! borrow bounded staging from the same operation loan; no sub-Executor is used.
use super::*;
use onnx_runtime_ep_api::{
    DevicePtrMut, ExpertProgramBuilder, WorkspaceLayout,
    routed_execution::{ProviderLocalRoutedDriver, RoutedDriver, RoutedProgram, dispatch_routed},
    routed_experts::{ExpertGroup, ExpertGroupIndex, ExpertRoutes, ExpertSchedule, RouteDecision},
};
use onnx_runtime_ir::{DeviceId, Graph, routed_moe::expert_body::AffineExpertBody};
use std::{alloc::Layout, mem::MaybeUninit, num::NonZeroUsize, ptr::NonNull};

pub(super) fn builder(graph: &Graph, node: &Node) -> Result<Box<dyn ExpertProgramBuilder>> {
    Ok(Box::new(Builder {
        config: RoutedMoe::parse(node)?,
        source: AffineExpertBody::from_source(graph, node).map_err(error)?,
    }))
}
struct Builder {
    config: RoutedMoe,
    source: AffineExpertBody,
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
        selected: &[usize],
    ) -> Result<Box<dyn Kernel>> {
        if selected.is_empty()
            || selected.windows(2).any(|p| p[0] >= p[1])
            || selected.last().is_some_and(|&id| id >= self.experts())
        {
            return Err(error(
                "compiled expert placement must be nonempty, distinct, ascending and within this source bank; supply valid global expert IDs",
            ));
        }
        let mut compiled = vec![false; self.experts()];
        for &id in selected {
            compiled[id] = true;
        }
        let mut strides = Vec::new();
        for operand in self.source.operands() {
            let mut stride = 1usize;
            let mut current = vec![0; operand.body_shape().len()];
            for (axis, &dim) in operand.body_shape().iter().enumerate().rev() {
                current[axis] = i64::try_from(stride)
                    .map_err(|_| error("expert operand stride exceeds INT64"))?;
                stride = stride
                    .checked_mul(dim)
                    .ok_or_else(|| error("expert operand stride overflows"))?;
            }
            strides.push(current);
        }
        Ok(Box::new(Dispatched {
            config: self.config,
            source: self.source,
            body,
            compiled,
            strides,
        }))
    }
}
struct Dispatched {
    config: RoutedMoe,
    source: AffineExpertBody,
    body: Box<dyn Kernel>,
    compiled: Vec<bool>,
    strides: Vec<Vec<i64>>,
}
impl Dispatched {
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
        workspace: Option<WorkspaceView>,
        driver: &mut dyn RoutedDriver,
    ) -> Result<()> {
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
        let minimum = Plan::new(&g, self.config.k, 1)?;
        let available = workspace.map_or(0, WorkspaceView::bytes);
        let plan = super::super::typed_workspace::largest_fitting_tile(
            preferred,
            available,
            |rows| Plan::new(&g, self.config.k, rows),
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
        let (Bank::Affine(first), Bank::Affine(down)) = (first, down) else {
            return Err(error(
                "compiled affine expert program cannot reinterpret packed banks; rebuild placement with an exact body exporter for this encoding",
            ));
        };
        self.compute(
            &g,
            (&actual.x, &actual.router),
            (&first, &down),
            inputs,
            plan.rows,
            buffers,
            driver,
            &mut outputs[0],
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn compute<A: Dot, B: Dot>(
        &self,
        g: &Geometry,
        rows: (&Rows<'_>, &Rows<'_>),
        banks: (&A, &B),
        inputs: &[TensorView],
        tile_rows: NonZeroUsize,
        buffers: Buffers<'_>,
        driver: &mut dyn RoutedDriver,
        output: &mut TensorMut,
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
                        if self.compiled[group.expert()] {
                            self.foreign(g, inputs, group, x, x_row, gather, body_y)?;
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
        for (operand, stride) in self.source.operands().iter().zip(&self.strides) {
            let source = &inputs[operand.source().get()];
            // Whole source extent and contiguous expert-major layout were
            // validated before reads. No pointer arithmetic or weight copy.
            let offset = source.byte_offset + group.expert() * operand.expert_bytes();
            views.push(
                TensorView::new(
                    source.data,
                    operand.dtype(),
                    operand.body_shape(),
                    stride,
                    source.device,
                )
                .with_byte_offset(offset),
            );
        }
        let destination = TensorMut::new(
            DevicePtrMut(output.as_mut_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        // Explicitly deny hidden Host scratch checkout. A future declared
        // nonzero scratch bound must be part of this operation's same loan.
        let no_scratch =
            WorkspaceView::new(DevicePtrMut(NonNull::<u128>::dangling().as_ptr().cast()), 0);
        self.body
            .execute_with_workspace(&views, &mut [destination], Some(no_scratch))
    }
}
impl Kernel for Dispatched {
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
        let minimum = Plan::new(&g, self.config.k, 1)?;
        let preferred = Plan::new(&g, self.config.k, Plan::preferred_rows(&g, self.config.k)?)?;
        Ok(WorkspacePreparation::Ready(WorkspaceRequirement {
            capacity: onnx_runtime_ep_api::CapacityRange::new(
                minimum.layout.bytes() as u64,
                preferred.layout.bytes() as u64,
            )
            .expect("monotone tile layout"),
            alignment: minimum.layout.alignment(),
            ..WorkspaceRequirement::NONE
        }))
    }
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.run(inputs, outputs, None, &mut ProviderLocalRoutedDriver)
    }
    fn execute_with_workspace(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
    ) -> Result<()> {
        self.run(inputs, outputs, workspace, &mut ProviderLocalRoutedDriver)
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
        workspace: Option<WorkspaceView>,
        driver: &mut dyn RoutedDriver,
    ) -> Result<()> {
        self.run(inputs, outputs, workspace, driver)
    }
}

struct Plan {
    layout: WorkspaceLayout<18>,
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
        Ok(g.tokens.min((256 * 1024 / per_row).max(1)))
    }
    fn new(g: &Geometry, k: usize, rows: usize) -> Result<Self> {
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
}
