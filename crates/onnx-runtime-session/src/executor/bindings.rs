use super::*;

/// Cold metadata identity includes the provider context and collection policy.
#[derive(Clone, Copy)]
struct WorkspaceMetadataQuery {
    context: onnx_runtime_ep_api::WorkspaceContextKey,
    policy: WorkspaceCollectionPolicy,
}

/// Capacity describes possible logical growth, not padding on a statically
/// declared axis. This applies only when execution exposes a logical prefix.
fn refill_binding_capacity_shape(
    name: &str,
    decl: Option<&[Dim]>,
    physical: &[usize],
    logical: &[usize],
    exposes_logical: bool,
    out: &mut Vec<usize>,
) -> Result<()> {
    out.clear();
    out.extend_from_slice(physical);
    if !exposes_logical {
        return Ok(());
    }
    let Some(decl) = decl.filter(|d| d.len() == physical.len()) else {
        return Ok(());
    };
    for (axis, dimension) in decl.iter().enumerate() {
        if let Dim::Static(n) = dimension {
            if logical.get(axis) != Some(n) || physical[axis] < *n {
                return Err(EpError::InvalidTensorView{reason:format!("input binding '{name}' axis {axis} must expose static logical extent {n}, with physical capacity at least {n}; got logical {logical:?}, physical {physical:?}. Bind a model-compatible logical shape and sufficient backing")}.into());
            }
            out[axis] = *n;
        }
    }
    Ok(())
}

/// Consume the selected implementation's shape-independent promise before
/// attempting concrete shape resolution. Unsupported executor-owned structural
/// nodes have no leaf-kernel requirement. Accepted graph kernels are planned as
/// one opaque implementation, never by inspecting their internal op names.
pub(super) fn workspace_planning_for_node(
    ep: &dyn ExecutionProvider,
    graph: &Graph,
    node: &onnx_runtime_ir::Node,
    graph_kernel: bool,
    opsets: &Graph,
) -> onnx_runtime_ep_api::WorkspacePlanning {
    use onnx_runtime_ep_api::{KernelMatch, WorkspacePlanning};
    if graph_kernel {
        return WorkspacePlanning::Metadata;
    }
    if is_control_flow_op(&node.op_type, node.domain())
        || is_container_op(&node.op_type, node.domain())
    {
        return WorkspacePlanning::None;
    }
    let shapes = node
        .inputs()
        .iter()
        .map(|input| {
            input
                .map(|v| graph.value(v).shape().to_vec())
                .unwrap_or_default()
        })
        .collect::<Vec<_>>();
    let dtypes = node
        .inputs()
        .iter()
        .map(|input| {
            input
                .map(|v| graph.value(v).dtype())
                .unwrap_or(DataType::Undefined)
        })
        .collect::<Vec<_>>();
    let layouts = node
        .inputs()
        .iter()
        .map(|input| {
            input
                .map(|v| graph.value(v).layout.clone())
                .unwrap_or_else(TensorLayout::contiguous)
        })
        .collect::<Vec<_>>();
    match ep.supports_op(
        node,
        graph
            .effective_opset(node)
            .unwrap_or_else(|| effective_opset(opsets, node)),
        &shapes,
        &dtypes,
        &layouts,
    ) {
        KernelMatch::Supported {
            workspace_planning, ..
        } => workspace_planning,
        // A decline for symbolic/partial metadata is not a no-scratch
        // promise. Concrete preparation must still compile and query it.
        KernelMatch::Unsupported { .. } => WorkspacePlanning::Metadata,
    }
}

/// Build-time capability inventory. A boundary keeps one real Metadata-site
/// witness, not a certificate for that site or its enclosing child program.
pub(super) struct WorkspaceInventory {
    pub(super) node_locations: Vec<String>,
    pub(super) child_boundaries: Vec<WorkspaceSite>,
}

pub(super) fn collect_workspace_inventory(
    ep: &dyn ExecutionProvider,
    graph: &Graph,
    plan: &[NodePlan],
) -> Result<WorkspaceInventory> {
    fn collect(
        ep: &dyn ExecutionProvider,
        root: &Graph,
        graph: &Graph,
        scope: &mut Vec<(NodeId, onnx_runtime_ir::GraphAttribute)>,
        out: &mut Vec<String>,
    ) -> Result<Option<WorkspaceSite>> {
        let claims = onnx_runtime_ep_api::GraphKernelClaims::query(ep, graph)?;
        let mut witness = None;
        let prefix = scope
            .iter()
            .map(|(id, attribute)| format!("node#{}/{attribute}/", id.0))
            .collect::<String>();
        for (id, node) in graph.nodes().iter() {
            if workspace_planning_for_node(ep, graph, node, claims.contains(id), root)
                == onnx_runtime_ep_api::WorkspacePlanning::Metadata
            {
                out.push(format!(
                    "{prefix}node#{} '{}::{}'",
                    id.0,
                    node.domain(),
                    node.op_type
                ));
                witness.get_or_insert_with(|| WorkspaceSite {
                    scope: scope.clone(),
                    node: id,
                });
            }
        }
        let mut children = graph.subgraphs().iter().collect::<Vec<_>>();
        children.sort_unstable_by(|a, b| a.0.cmp(b.0));
        for ((id, attribute), child) in children {
            if !claims.contains(*id) {
                scope.push((*id, attribute.clone()));
                let child_witness = collect(ep, root, child, scope, out)?;
                scope.pop();
                if witness.is_none() {
                    witness = child_witness;
                }
            }
        }
        Ok(witness)
    }
    let mut node_locations = plan
        .iter()
        .filter(|node| node.workspace_planning == onnx_runtime_ep_api::WorkspacePlanning::Metadata)
        .map(|node| {
            let op = graph.node(node.node_id);
            format!("node#{} '{}::{}'", node.node_id.0, op.domain(), op.op_type)
        })
        .collect::<Vec<_>>();
    let mut child_boundaries = Vec::new();
    let mut children = graph.subgraphs().iter().collect::<Vec<_>>();
    children.sort_unstable_by(|a, b| a.0.cmp(b.0));
    for ((owner, attribute), child) in children {
        if !plan
            .iter()
            .any(|node| node.node_id == *owner && node.graph_kernel)
            && let Some(witness) = collect(
                ep,
                graph,
                child,
                &mut vec![(*owner, attribute.clone())],
                &mut node_locations,
            )?
        {
            child_boundaries.push(witness);
        }
    }
    Ok(WorkspaceInventory {
        node_locations,
        child_boundaries,
    })
}

/// The justification for an upper bound applied to an otherwise-unresolved
/// dimension during prepare-only workspace planning. Both variants are a
/// *provable* ceiling on the dim's real extent, so reserving against them is
/// correct by construction for a *reservation* (which needs "enough", not
/// "exact"); a value that cannot be exceeded can never under-reserve.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum AxisBound {
    /// The symbol carries an explicit configured maximum (`max_seq_len`-style
    /// declared ceiling on the axis); the real extent can never exceed it.
    ConfiguredMax(usize),
    /// A recognized context/sequence axis bounded by the physically-allocated
    /// KV capacity established for this prepare call. Even a capacity-padded KV
    /// tensor cannot exceed its own allocation, so this is a hard ceiling.
    KvCapacity(usize),
}

impl AxisBound {
    pub(super) fn extent(self) -> usize {
        match self {
            AxisBound::ConfiguredMax(n) | AxisBound::KvCapacity(n) => n,
        }
    }
}

/// Outcome of resolving one planned-workspace node input shape for prepare-only
/// reservation. [`Self::Exact`] means every dim resolved by exact substitution
/// (the ONLY outcome for graphs that already resolved before this change — so
/// their reservations stay byte-identical). [`Self::Bounded`] means at least one
/// context/sequence-axis dim was unresolved and reserved against a provable
/// upper bound. Unresolved and unbounded shapes remain Deferred, never guessed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum PlannedInputShape {
    Exact(Vec<usize>),
    Deferred(String),
    Bounded {
        dims: Vec<usize>,
        /// `(axis, symbol, applied bound)` for each over-reserved dim.
        applied: Vec<(usize, SymbolId, AxisBound)>,
    },
}

impl PlannedInputShape {
    #[cfg(test)]
    pub(super) fn dims(&self) -> Option<&[usize]> {
        match self {
            Self::Exact(dims) | Self::Bounded { dims, .. } => Some(dims),
            Self::Deferred(_) => None,
        }
    }
}

/// Merge a per-node workspace requirement into the running peak for its
/// lifetime class, keeping the largest byte count and the strictest alignment.
pub(super) fn merge_workspace_peak(
    peak: &mut WorkspaceRequirement,
    requirement: WorkspaceRequirement,
) {
    let alignment = peak.alignment.max(requirement.alignment);
    let capacity = peak.capacity.serial_peak(requirement.capacity);
    if peak.capacity.is_empty() || requirement.capacity.minimum() > peak.capacity.minimum() {
        *peak = requirement;
    }
    peak.capacity = capacity;
    peak.alignment = alignment;
}

/// Symbol reads follow the existing resolver, including failed substitutions.
/// Ordinary callers use the map directly; collection records only cold metadata
/// dependencies, never tensor payloads or ownership proofs.
pub(super) trait WorkspaceSymbolBindings {
    fn get_binding(&self, symbol: &SymbolId) -> Option<usize>;

    fn resolve_shape(&self, shape: &[Dim]) -> Option<Vec<usize>> {
        super::geometry::substitute_with(shape, |symbol| self.get_binding(symbol))
    }
}

impl WorkspaceSymbolBindings for HashMap<SymbolId, usize> {
    fn get_binding(&self, symbol: &SymbolId) -> Option<usize> {
        self.get(symbol).copied()
    }
}

struct RecordedWorkspaceSymbols<'a> {
    values: &'a HashMap<SymbolId, usize>,
    reads: &'a std::cell::RefCell<WorkspaceDependencyRecorder>,
    site: WorkspaceSiteId,
}
impl<'a> RecordedWorkspaceSymbols<'a> {
    fn new(
        values: &'a HashMap<SymbolId, usize>,
        reads: &'a std::cell::RefCell<WorkspaceDependencyRecorder>,
        registration: WorkspaceSiteRegistration<'_>,
    ) -> Self {
        let site = reads.borrow_mut().begin_site(registration);
        Self {
            values,
            reads,
            site,
        }
    }
}
impl WorkspaceSymbolBindings for RecordedWorkspaceSymbols<'_> {
    fn get_binding(&self, symbol: &SymbolId) -> Option<usize> {
        let value = self.values.get(symbol).copied();
        self.reads.borrow_mut().record(self.site, *symbol, value);
        value
    }
}

impl Executor {
    fn constant_i64_values(&self, value: ValueId) -> Option<Vec<i64>> {
        if let Some(WeightRef::Inline(tensor)) = self.graph.initializers().get(&value) {
            return match tensor.dtype {
                DataType::Int64 => onnx_runtime_ir::read_vec_le::<i64>(&tensor.data).ok(),
                DataType::Int32 => onnx_runtime_ir::read_vec_le::<i32>(&tensor.data)
                    .ok()
                    .map(|values| values.into_iter().map(i64::from).collect()),
                _ => None,
            };
        }
        let producer = self.graph.value(value).producer()?;
        let node = self.graph.node(producer);
        if !node.domain().is_empty() || node.op_type != "Constant" {
            return None;
        }
        if let Some(values) = node.attr("value_ints").and_then(Attribute::as_ints) {
            return Some(values.to_vec());
        }
        match node.attr("value") {
            Some(Attribute::Tensor(tensor)) if tensor.dtype == DataType::Int64 => {
                onnx_runtime_ir::read_vec_le::<i64>(&tensor.data).ok()
            }
            Some(Attribute::Tensor(tensor)) if tensor.dtype == DataType::Int32 => {
                onnx_runtime_ir::read_vec_le::<i32>(&tensor.data)
                    .ok()
                    .map(|values| values.into_iter().map(i64::from).collect())
            }
            _ => None,
        }
    }

    fn normalize_i64_axis(axis: i64, rank: usize) -> Option<usize> {
        let rank = i64::try_from(rank).ok()?;
        let axis = if axis < 0 {
            axis.checked_add(rank)?
        } else {
            axis
        };
        if (0..rank).contains(&axis) {
            usize::try_from(axis).ok()
        } else {
            None
        }
    }

    fn normalize_i64_bound(bound: i64, len: usize) -> Option<i64> {
        let len = i64::try_from(len).ok()?;
        let bound = if bound < 0 {
            bound.checked_add(len)?
        } else {
            bound
        };
        Some(bound.clamp(0, len))
    }

    fn exact_runtime_i64_vector(
        &self,
        value: ValueId,
        symbols: &impl WorkspaceSymbolBindings,
        depth: usize,
    ) -> Option<Vec<i64>> {
        if depth >= 16 {
            return None;
        }
        if let Some(values) = self.constant_i64_values(value) {
            return Some(values);
        }
        let producer = self.graph.value(value).producer()?;
        let node = self.graph.node(producer);
        match (node.domain(), node.op_type.as_str()) {
            ("", "Shape") => {
                let input = node.inputs().first().copied().flatten()?;
                let shape = self.exact_runtime_value_shape(input, symbols, depth + 1)?;
                let rank = i64::try_from(shape.len()).ok()?;
                let start = node.attr("start").and_then(Attribute::as_int).unwrap_or(0);
                let end = node.attr("end").and_then(Attribute::as_int).unwrap_or(rank);
                let start = Self::normalize_i64_bound(start, shape.len())?;
                let end = Self::normalize_i64_bound(end, shape.len())?;
                if end < start {
                    return None;
                }
                shape
                    .get(usize::try_from(start).ok()?..usize::try_from(end).ok()?)?
                    .iter()
                    .map(|&dim| i64::try_from(dim).ok())
                    .collect()
            }
            ("", "Sub") => {
                let lhs = node.inputs().first().copied().flatten()?;
                let rhs = node.inputs().get(1).copied().flatten()?;
                let lhs = self.exact_runtime_i64_vector(lhs, symbols, depth + 1)?;
                let rhs = self.exact_runtime_i64_vector(rhs, symbols, depth + 1)?;
                let len = lhs.len().max(rhs.len());
                if !(lhs.len() == len || lhs.len() == 1) || !(rhs.len() == len || rhs.len() == 1) {
                    return None;
                }
                (0..len)
                    .map(|i| {
                        let a = lhs[if lhs.len() == 1 { 0 } else { i }];
                        let b = rhs[if rhs.len() == 1 { 0 } else { i }];
                        a.checked_sub(b)
                    })
                    .collect()
            }
            _ => None,
        }
    }

    fn broadcast_shapes(lhs: &[usize], rhs: &[usize]) -> Option<Vec<usize>> {
        let rank = lhs.len().max(rhs.len());
        let mut out = Vec::with_capacity(rank);
        for i in 0..rank {
            let a = lhs
                .len()
                .checked_sub(i + 1)
                .and_then(|axis| lhs.get(axis))
                .copied()
                .unwrap_or(1);
            let b = rhs
                .len()
                .checked_sub(i + 1)
                .and_then(|axis| rhs.get(axis))
                .copied()
                .unwrap_or(1);
            let dim = match (a, b) {
                (a, b) if a == b => a,
                (1, b) => b,
                (a, 1) => a,
                _ => return None,
            };
            out.push(dim);
        }
        out.reverse();
        Some(out)
    }

    fn exact_runtime_value_shape(
        &self,
        value: ValueId,
        symbols: &impl WorkspaceSymbolBindings,
        depth: usize,
    ) -> Option<Vec<usize>> {
        if let Some(shape) = self
            .value_shapes
            .get(&value)
            .and_then(Option::as_ref)
            .and_then(|shape| symbols.resolve_shape(shape))
        {
            return Some(shape);
        }
        if depth >= 16 {
            return None;
        }
        let producer = self.graph.value(value).producer()?;
        let node = self.graph.node(producer);
        match (node.domain(), node.op_type.as_str()) {
            ("", "Cast" | "CastLike" | "Identity" | "CumSum") => {
                let input = node.inputs().first().copied().flatten()?;
                self.exact_runtime_value_shape(input, symbols, depth + 1)
            }
            ("", "Unsqueeze") => {
                let input = node.inputs().first().copied().flatten()?;
                let mut shape = self.exact_runtime_value_shape(input, symbols, depth + 1)?;
                let axes = if let Some(axes) = node.attr("axes").and_then(Attribute::as_ints) {
                    axes.to_vec()
                } else {
                    let axes = node.inputs().get(1).copied().flatten()?;
                    self.constant_i64_values(axes)?
                };
                let output_rank = shape.len().checked_add(axes.len())?;
                let mut axes = axes
                    .into_iter()
                    .map(|axis| Self::normalize_i64_axis(axis, output_rank))
                    .collect::<Option<Vec<_>>>()?;
                axes.sort_unstable();
                axes.dedup();
                if axes.len() != output_rank - shape.len() {
                    return None;
                }
                for axis in axes {
                    shape.insert(axis, 1);
                }
                Some(shape)
            }
            ("", "Slice") => {
                let data = node.inputs().first().copied().flatten()?;
                let starts = node.inputs().get(1).copied().flatten()?;
                let ends = node.inputs().get(2).copied().flatten()?;
                let shape = self.exact_runtime_value_shape(data, symbols, depth + 1)?;
                let starts = self.exact_runtime_i64_vector(starts, symbols, depth + 1)?;
                let ends = self.exact_runtime_i64_vector(ends, symbols, depth + 1)?;
                let axes = match node.inputs().get(3).copied().flatten() {
                    Some(axes) => self.constant_i64_values(axes)?,
                    None => (0..i64::try_from(starts.len()).ok()?).collect(),
                };
                let steps = match node.inputs().get(4).copied().flatten() {
                    Some(steps) => self.constant_i64_values(steps)?,
                    None => vec![1; axes.len()],
                };
                if starts.len() != axes.len()
                    || ends.len() != axes.len()
                    || steps.len() != axes.len()
                {
                    return None;
                }
                let mut output = shape.clone();
                for ((&start, &end), (&axis, &step)) in
                    starts.iter().zip(&ends).zip(axes.iter().zip(&steps))
                {
                    if step <= 0 {
                        return None;
                    }
                    let axis = Self::normalize_i64_axis(axis, shape.len())?;
                    let start = Self::normalize_i64_bound(start, shape[axis])?;
                    let end = Self::normalize_i64_bound(end, shape[axis])?;
                    let len = if end <= start {
                        0
                    } else {
                        let span = usize::try_from(end.checked_sub(start)?).ok()?;
                        let step = usize::try_from(step).ok()?;
                        span.div_ceil(step)
                    };
                    output[axis] = len;
                }
                Some(output)
            }
            ("", "And" | "GreaterOrEqual") => {
                let lhs = node.inputs().first().copied().flatten()?;
                let rhs = node.inputs().get(1).copied().flatten()?;
                let lhs = self.exact_runtime_value_shape(lhs, symbols, depth + 1)?;
                let rhs = self.exact_runtime_value_shape(rhs, symbols, depth + 1)?;
                Self::broadcast_shapes(&lhs, &rhs)
            }
            ("", "Where") => {
                let condition = node.inputs().first().copied().flatten()?;
                let x = node.inputs().get(1).copied().flatten()?;
                let y = node.inputs().get(2).copied().flatten()?;
                let condition = self.exact_runtime_value_shape(condition, symbols, depth + 1)?;
                let x = self.exact_runtime_value_shape(x, symbols, depth + 1)?;
                let y = self.exact_runtime_value_shape(y, symbols, depth + 1)?;
                let xy = Self::broadcast_shapes(&x, &y)?;
                Self::broadcast_shapes(&condition, &xy)
            }
            ("", "Reshape") => {
                let data = node.inputs().first().copied().flatten()?;
                let target = node.inputs().get(1).copied().flatten()?;
                let data_shape = self.exact_runtime_value_shape(data, symbols, depth + 1)?;
                let target = self.constant_i64_values(target)?;
                let data_elements = data_shape
                    .iter()
                    .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))?;
                let mut output = Vec::with_capacity(target.len());
                let mut infer_axis = None;
                let mut known_elements = 1usize;
                for (axis, &dim) in target.iter().enumerate() {
                    let resolved = match dim {
                        -1 => {
                            if infer_axis.replace(axis).is_some() {
                                return None;
                            }
                            1
                        }
                        0 => *data_shape.get(axis)?,
                        n if n > 0 => usize::try_from(n).ok()?,
                        _ => return None,
                    };
                    known_elements = known_elements.checked_mul(resolved)?;
                    output.push(resolved);
                }
                if let Some(axis) = infer_axis {
                    if known_elements == 0 || !data_elements.is_multiple_of(known_elements) {
                        return None;
                    }
                    output[axis] = data_elements / known_elements;
                } else if known_elements != data_elements {
                    return None;
                }
                Some(output)
            }
            _ => None,
        }
    }

    pub(crate) fn prepare_mapped_growth(
        &self,
        bytes: u64,
        role: onnx_runtime_memory_api::MemoryRole,
    ) -> Result<Option<onnx_runtime_memory_governor::MappedGrowthGrant>> {
        Ok(self.ep.prepare_mapped_growth(bytes, role)?)
    }

    pub(crate) fn release_mapped_growth(
        &self,
        bytes: u64,
        role: onnx_runtime_memory_api::MemoryRole,
    ) {
        self.ep.release_mapped_growth(bytes, role);
    }

    pub(crate) fn workspace_node_locations(&self) -> &[String] {
        &self.workspace_node_locations
    }

    /// Derive a *provable* upper bound for an unresolved symbolic axis, or
    /// `None` when no justifiable ceiling exists (in which case the caller must
    /// fail rather than guess). A reservation needs "enough", not "exact": any
    /// value the real extent cannot exceed is correct by construction here.
    ///
    /// Two — and only two — ceilings are justifiable:
    /// 1. A recognized context/sequence axis
    ///    ([`Self::capture_growing_symbols`]) is bounded by the physically
    ///    allocated KV capacity established for this prepare call (the max
    ///    concrete extent bound to any growing symbol). This is the true ceiling
    ///    even when the KV tensor is capacity-padded beyond the model's declared
    ///    `max_seq_len`, so it is preferred; if the model *also* declares a
    ///    larger maximum, the larger of the two is taken to never under-reserve.
    /// 2. Any axis carrying its own configured maximum
    ///    ([`SymbolConstraints::max`], the `max_seq_len`-style declared ceiling)
    ///    is bounded by that maximum.
    ///
    /// Anything else — an unbound symbol that is neither a known sequence axis
    /// nor carries a declared maximum — returns `None`: its extent is genuinely
    /// unknown, and reserving against a guess would silently under-reserve
    /// (memory corruption surfacing far from here), which is exactly the class
    /// of bug this planner must refuse to introduce.
    fn planned_axis_upper_bound(
        &self,
        symbol: SymbolId,
        symbols: &impl WorkspaceSymbolBindings,
    ) -> Option<AxisBound> {
        let declared_max = self
            .graph
            .symbol_constraints
            .get(&symbol)
            .and_then(|c| c.max);
        if self.capture_growing_symbols.contains(&symbol)
            && let Some(capacity) = self
                .capture_growing_symbols
                .iter()
                .filter_map(|growing| symbols.get_binding(growing))
                .max()
        {
            return Some(AxisBound::KvCapacity(
                capacity.max(declared_max.unwrap_or(0)),
            ));
        }
        declared_max.map(AxisBound::ConfiguredMax)
    }

    /// Resolve a planned-workspace node input shape for prepare-only reservation.
    /// Prefers exact substitution; where a dim is unresolved *because it is a
    /// context/sequence axis* (or otherwise carries a configured maximum), binds
    /// it to a provable upper bound and reports the over-reservation. A dim
    /// unresolved for any *other* reason is a hard error — there the extent is
    /// genuinely unknown and a guess would under-reserve.
    pub(super) fn resolve_workspace_input_shape(
        &self,
        value: ValueId,
        symbols: &impl WorkspaceSymbolBindings,
        node_id: NodeId,
        node: &Node,
        index: usize,
        policy: WorkspaceCollectionPolicy,
    ) -> Result<PlannedInputShape> {
        if let Some(dims) = self.exact_runtime_value_shape(value, symbols, 0) {
            return Ok(PlannedInputShape::Exact(dims));
        }
        if policy == WorkspaceCollectionPolicy::ExecutionExact {
            return Ok(PlannedInputShape::Deferred(format!(
                "node #{} ('{}::{}') input {index} value#{} has no exact runtime shape; defer workspace planning until its live metadata is available",
                node_id.0,
                node.domain(),
                node.op_type,
                value.0
            )));
        }
        let Some(shape) = self.value_shapes.get(&value).and_then(Option::as_ref) else {
            return Ok(PlannedInputShape::Deferred(format!(
                "node #{} ('{}::{}') input {index} has unknown rank/shape; resolve runtime bindings before admission",
                node_id.0,
                node.domain(),
                node.op_type
            )));
        };
        let mut dims = Vec::with_capacity(shape.len());
        let mut applied = Vec::new();
        for (axis, dim) in shape.iter().enumerate() {
            match dim {
                Dim::Static(n) => dims.push(*n),
                Dim::Symbolic(symbol) => {
                    if let Some(bound) = symbols.get_binding(symbol) {
                        dims.push(bound);
                    } else if let Some(axis_bound) = self.planned_axis_upper_bound(*symbol, symbols)
                    {
                        dims.push(axis_bound.extent());
                        applied.push((axis, *symbol, axis_bound));
                    } else {
                        let value_name = self
                            .graph
                            .value(value)
                            .name
                            .clone()
                            .unwrap_or_else(|| format!("value#{}", value.0));
                        let symbol_name = self
                            .symbol_name(*symbol)
                            .unwrap_or_else(|| format!("symbol#{}", symbol.0));
                        return Ok(PlannedInputShape::Deferred(format!(
                            "prepare-only workspace planning cannot resolve input {index} \
                             '{value_name}' for node {} ('{}::{}'): axis {axis} is symbolic \
                             ('{symbol_name}') and unresolved, and is neither a context/sequence \
                             axis bounded by max_seq_len/KV capacity nor an axis with a configured \
                             maximum — its extent is genuinely unknown, so reserving against a \
                             guess would under-reserve",
                            node_id.0,
                            node.domain(),
                            node.op_type
                        )));
                    }
                }
            }
        }
        if applied.is_empty() {
            Ok(PlannedInputShape::Exact(dims))
        } else {
            Ok(PlannedInputShape::Bounded { dims, applied })
        }
    }

    /// Resolve concrete metadata and reserve kernel workspace without executing
    /// any graph node.
    pub(crate) fn prepare_with_device_bindings(
        &mut self,
        inputs: &[(&str, &Tensor)],
        bindings: &mut [DeviceIoBinding],
    ) -> Result<WorkspacePreparationReport> {
        if self.heterogeneous.is_some() {
            return Err(heterogeneous_api_error(
                "workspace preparation with persistent device bindings",
            ));
        }
        self.resolve_awaiting_validation()?;
        let external = self.prepare_external_bindings_mode(bindings, true)?;
        let symbols = self.bind_symbols(inputs, &external)?;
        let workspace_context = self.ep.workspace_preparation_context().read();
        let candidate = self.workspace_collection_candidate(
            &symbols,
            &external,
            workspace_context,
            WorkspaceCollectionPolicy::ReservationBounds,
        )?;
        let (persistent, step) = candidate
            .as_ref()
            .map(WorkspaceCollectionCandidate::bounds)
            .unwrap_or_else(|| {
                let collected = &self
                    .workspace_collection_memo
                    .as_ref()
                    .expect("memo hit has a collected plan")
                    .collected;
                (collected.persistent, collected.step)
            });
        // Metadata hits never prove physical ownership. Reserve on every call;
        // a failed reservation keeps the previous memo rather than publishing
        // a new candidate or manufacturing a complete preparation report.
        self.reserve_prepared_workspaces(persistent, step)?;
        self.persistent_workspace_upgrades.reset();
        self.step_workspace_upgrades.reset();
        if let Some(candidate) = candidate {
            self.publish_workspace_candidate(&external, workspace_context, candidate)?;
        }
        Ok(self
            .workspace_collection_memo
            .as_ref()
            .expect("successful collection was published")
            .collected
            .report())
    }

    /// Publish metadata only: Run does not promise or reserve physical capacity.
    /// Actual Host admission still establishes minimum workspace before weights
    /// and negotiates optional capacity afterward. Do not reset refusal history.
    pub(super) fn refresh_workspace_metadata_for_run(
        &mut self,
        symbols: &HashMap<SymbolId, usize>,
        external: &ExternalBindings<'_>,
    ) -> Result<bool> {
        let context = self.ep.workspace_preparation_context().read();
        if let Some(candidate) = self.workspace_collection_candidate(
            symbols,
            external,
            context,
            WorkspaceCollectionPolicy::ExecutionExact,
        )? {
            self.publish_workspace_candidate(external, context, candidate)?;
            self.workspace_refresh.mark_current();
            return Ok(true);
        }
        self.workspace_refresh.mark_current();
        Ok(false)
    }

    /// None is a matching metadata collection, including a Partial plan. No
    /// owner/admission promise is made; callers choose their reservation phase.
    pub(super) fn workspace_collection_candidate(
        &mut self,
        symbols: &HashMap<SymbolId, usize>,
        external: &ExternalBindings<'_>,
        workspace_context: onnx_runtime_ep_api::WorkspaceContextKey,
        policy: WorkspaceCollectionPolicy,
    ) -> Result<Option<WorkspaceCollectionCandidate>> {
        if self.workspace_collection_matches(symbols, external, workspace_context, policy) {
            return Ok(None);
        }
        if self.workspace_collection_configuration_matches(external, workspace_context, policy) {
            let base = Arc::clone(
                self.workspace_collection_memo
                    .as_ref()
                    .expect("matching collection"),
            );
            let mut dirty = self.workspace_refresh.take_dirty_buffer();
            base.collected
                .dependencies
                .changed_sites(symbols, &mut dirty);
            // Temporary nested queries still require cold construction. Their
            // estimates cannot be promoted to persistent child cache evidence.
            if !dirty.is_empty()
                && dirty
                    .iter()
                    .all(|site| base.collected.dependencies.root_plan_index(*site).is_some())
            {
                let result = (|| {
                    let reads = std::cell::RefCell::new(WorkspaceDependencyRecorder::default());
                    let mut builder = WorkspaceCollectionBuilder::default();
                    let mut updates = Vec::with_capacity(dirty.len());
                    for &original in &dirty {
                        let node = base.collected.dependencies.site(original).node;
                        let pi = base
                            .collected
                            .dependencies
                            .root_plan_index(original)
                            .expect("root patch has a plan index");
                        if self.plan.get(pi).map(|entry| entry.node_id) != Some(node) {
                            return Err(SessionError::Internal(format!(
                                "workspace patch plan index {pi} no longer names node #{}; rebuild preparation before reusing the dependency index",
                                node.0
                            )));
                        }
                        let bindings = RecordedWorkspaceSymbols::new(
                            symbols,
                            &reads,
                            WorkspaceSiteRegistration::Root {
                                plan_index: pi,
                                node,
                            },
                        );
                        let preparation = self.collect_workspace_site(
                            pi,
                            bindings.site,
                            &bindings,
                            external,
                            WorkspaceMetadataQuery {
                                context: workspace_context,
                                policy,
                            },
                            &mut builder,
                        )?;
                        updates.push(WorkspaceSiteUpdate {
                            original,
                            candidate: bindings.site,
                            preparation,
                            key: self.kernel_bindings[pi].clone(),
                        });
                    }
                    let validity = builder.finish()?;
                    for update in &mut updates {
                        if !validity.covers_site(update.candidate) {
                            update.key = None;
                        }
                    }
                    WorkspaceCollectionPatch::new(
                        base,
                        updates,
                        reads.into_inner().finish(),
                        validity,
                    )
                    .map(|patch| Some(WorkspaceCollectionCandidate::Patch(patch)))
                })();
                self.workspace_refresh.restore_dirty_buffer(dirty);
                return result;
            }
            self.workspace_refresh.restore_dirty_buffer(dirty);
        }
        self.collect_workspace_requirements(symbols, external, workspace_context, policy)
            .map(|collected| Some(WorkspaceCollectionCandidate::Full(collected)))
    }

    pub(super) fn workspace_collection_matches(
        &self,
        symbols: &HashMap<SymbolId, usize>,
        external: &ExternalBindings<'_>,
        context: onnx_runtime_ep_api::WorkspaceContextKey,
        policy: WorkspaceCollectionPolicy,
    ) -> bool {
        self.workspace_collection_configuration_matches(external, context, policy)
            && self
                .workspace_collection_memo
                .as_ref()
                .is_some_and(|memo| memo.collected.dependencies.matches(symbols))
    }

    fn workspace_collection_configuration_matches(
        &self,
        external: &ExternalBindings<'_>,
        context: onnx_runtime_ep_api::WorkspaceContextKey,
        policy: WorkspaceCollectionPolicy,
    ) -> bool {
        self.overridable_inputs.is_empty()
            && self.workspace_collection_memo.as_ref().is_some_and(|memo| {
                memo.context == context
                    && memo.collected.policy == policy
                    && memo.output_bindings.matches(external)
                    && memo.growing_symbols == self.capture_growing_symbols
                    && memo.artifacts == self.artifact_config
                    && memo.collected.validity.is_current()
                    && std::env::var_os("ONNX_GENAI_LOG_WORKSPACE_BOUND").is_none()
            })
    }

    pub(super) fn update_workspace_refresh_frontier(
        &mut self,
        symbols: &HashMap<SymbolId, usize>,
        external: &ExternalBindings<'_>,
        context: onnx_runtime_ep_api::WorkspaceContextKey,
    ) {
        if self.workspace_collection_memo.as_ref().is_some_and(|memo| {
            self.workspace_collection_configuration_matches(
                external,
                context,
                memo.collected.policy,
            )
        }) {
            let memo = self
                .workspace_collection_memo
                .as_ref()
                .expect("matching configuration has a collection");
            self.workspace_refresh
                .refresh(&memo.collected.dependencies, symbols);
        } else {
            self.workspace_refresh.invalidate();
        }
    }

    pub(super) fn publish_workspace_collection(
        &mut self,
        external: &ExternalBindings<'_>,
        context: onnx_runtime_ep_api::WorkspaceContextKey,
        collected: CollectedWorkspaceRequirements,
    ) {
        self.workspace_collection_memo = Some(Arc::new(WorkspaceCollectionMemo {
            context,
            output_bindings: WorkspaceOutputBindings::from_external(external),
            growing_symbols: self.capture_growing_symbols.clone(),
            artifacts: self.artifact_config,
            collected,
        }));
    }

    pub(super) fn publish_workspace_candidate(
        &mut self,
        external: &ExternalBindings<'_>,
        context: onnx_runtime_ep_api::WorkspaceContextKey,
        candidate: WorkspaceCollectionCandidate,
    ) -> Result<()> {
        if self.ep.workspace_preparation_context().read() != context {
            return Err(SessionError::Internal("provider workspace context changed during preparation; retry with a stable execution context before publishing metadata".into()));
        }
        match candidate {
            WorkspaceCollectionCandidate::Full(collected) => {
                self.publish_workspace_collection(external, context, collected)
            }
            WorkspaceCollectionCandidate::Patch(patch) => {
                let current = self.workspace_collection_memo.as_mut().ok_or_else(|| {
                    SessionError::Internal(
                        "workspace patch lost its base collection; rebuild preparation".into(),
                    )
                })?;
                if !Arc::ptr_eq(current, &patch.base)
                    || current.context != context
                    || !current.output_bindings.matches(external)
                    || current.artifacts != self.artifact_config
                    || current.growing_symbols != self.capture_growing_symbols
                    || !self.overridable_inputs.is_empty()
                {
                    return Err(SessionError::Internal(
                        "workspace patch base or bindings changed before commit; retry preparation"
                            .into(),
                    ));
                }
                let WorkspaceCollectionPatch {
                    base,
                    updates,
                    dependencies,
                    validity,
                    summary,
                } = patch;
                drop(base);
                let current = Arc::get_mut(current).ok_or_else(|| SessionError::Internal("workspace metadata still has a retained snapshot; release that snapshot before committing a preparation patch".into()))?;
                let memberships =
                    current
                        .collected
                        .validity
                        .prepare_patch(&updates, &self.cache, &validity)?;
                current
                    .collected
                    .commit_patch(updates, dependencies, summary, memberships);
            }
        }
        Ok(())
    }

    pub(super) fn collect_workspace_requirements(
        &mut self,
        symbols: &HashMap<SymbolId, usize>,
        external: &ExternalBindings<'_>,
        workspace_context: onnx_runtime_ep_api::WorkspaceContextKey,
        policy: WorkspaceCollectionPolicy,
    ) -> Result<CollectedWorkspaceRequirements> {
        let reads = std::cell::RefCell::new(WorkspaceDependencyRecorder::default());
        let mut site_results = Vec::new();
        let mut validity = WorkspaceCollectionBuilder::default();

        for pi in 0..self.plan.len() {
            if self.plan[pi].workspace_planning == onnx_runtime_ep_api::WorkspacePlanning::None {
                continue;
            }
            let node_id = self.plan[pi].node_id;
            let bindings = RecordedWorkspaceSymbols::new(
                symbols,
                &reads,
                WorkspaceSiteRegistration::Root {
                    plan_index: pi,
                    node: node_id,
                },
            );
            site_results.push(self.collect_workspace_site(
                pi,
                bindings.site,
                &bindings,
                external,
                WorkspaceMetadataQuery {
                    context: workspace_context,
                    policy,
                },
                &mut validity,
            )?);
        }
        if policy == WorkspaceCollectionPolicy::ExecutionExact {
            // The build inventory already classified every reachable child.
            // A single unconditional unknown per relevant boundary prevents
            // parent retirement; actual child executors collect their own
            // bindings and instances. No provider queries or leaf scans here.
            for witness in &self.workspace_child_boundaries {
                reads
                    .borrow_mut()
                    .begin_site(WorkspaceSiteRegistration::Nested {
                        scope: &witness.scope,
                        node: witness.node,
                    });
                site_results.push(WorkspaceSitePreparation::Deferred(vec![PendingWorkspaceSite::node(
                    &witness.scope, witness.node,
                    "witnesses an unresolved child boundary; collect metadata in the actually selected child executor after formal/capture binding".into(),
                )]));
            }
        } else {
            let child_graphs = self
                .graph
                .subgraphs()
                .iter()
                .filter(|((owner, _), _)| {
                    !self
                        .plan
                        .iter()
                        .any(|node| node.node_id == *owner && node.graph_kernel)
                })
                .map(|((owner, attribute), child)| (vec![(*owner, attribute.clone())], child))
                .collect::<Vec<_>>();
            for (scope, child) in child_graphs {
                self.collect_nested_workspace_requirement(
                    child,
                    symbols,
                    &scope,
                    &reads,
                    &mut site_results,
                )?;
            }
        }

        CollectedWorkspaceRequirements::from_sites(
            reads.into_inner().finish(),
            validity.finish()?,
            site_results,
            policy,
        )
    }

    /// Plan exactly one metadata site. Reservation and retirement consume the
    /// same result, preserving bounded-shape provenance and unresolved reasons.
    /// This does not reserve backing or publish a scope-wide certificate.
    fn collect_workspace_site(
        &mut self,
        pi: usize,
        site: WorkspaceSiteId,
        symbols: &impl WorkspaceSymbolBindings,
        external: &ExternalBindings<'_>,
        query: WorkspaceMetadataQuery,
        validity: &mut WorkspaceCollectionBuilder,
    ) -> Result<WorkspaceSitePreparation> {
        let WorkspaceMetadataQuery {
            context: workspace_context,
            policy,
        } = query;
        let node_id = self.plan[pi].node_id;
        let node = self.graph.node(node_id);
        let mut pending = Vec::new();
        let planned_shapes = self.plan[pi]
            .inputs
            .iter()
            .enumerate()
            .map(|(index, input)| match input {
                None => Ok(PlannedInputShape::Exact(Vec::new())),
                Some(value) => self
                    .resolve_workspace_input_shape(*value, symbols, node_id, node, index, policy),
            })
            .collect::<Result<Vec<_>>>()?;
        if std::env::var("ONNX_GENAI_LOG_WORKSPACE_BOUND").is_ok() {
            for (index, planned) in planned_shapes.iter().enumerate() {
                if let PlannedInputShape::Bounded { dims, applied } = planned {
                    eprintln!(
                        "[onnx-genai-workspace] node {} ('{}::{}') input {index} \
                         over-reserved against bounded axis: dims={dims:?} bounds={applied:?}",
                        node_id.0,
                        node.domain(),
                        node.op_type
                    );
                }
            }
        }
        let mut input_shapes = Vec::with_capacity(planned_shapes.len());
        let mut deferred_shape = false;
        let mut bounded_shape = false;
        for shape in planned_shapes {
            match shape {
                PlannedInputShape::Exact(dims) => input_shapes.push(dims),
                PlannedInputShape::Bounded { dims, .. } => {
                    bounded_shape = true;
                    input_shapes.push(dims);
                }
                PlannedInputShape::Deferred(reason) => {
                    pending.push(PendingWorkspaceSite::input_shape(&[], node_id, reason));
                    deferred_shape = true;
                }
            }
        }
        if deferred_shape {
            return Ok(WorkspaceSitePreparation::Deferred(pending));
        }
        // Preparation uses the same specialization binding as dispatch.
        // Reuse it before resolving constants or constructing a cache key:
        // both are cold-path work when concrete metadata has not changed.
        let shape_facts = self.kernel_shape_facts[pi];
        let prebound = self.kernel_bindings[pi]
            .as_ref()
            .is_some_and(|binding| self.cache.has_prebound(binding, &input_shapes, shape_facts));
        if !prebound {
            let constant_inputs = self.plan[pi]
                .inputs
                .iter()
                .map(|input| {
                    input.is_some_and(|value| is_immutable_initializer(&self.graph, value))
                })
                .collect::<Vec<_>>();
            let constant_values = resolve_kernel_constant_inputs(
                &self.graph,
                &self.weights,
                &self.plan[pi].inputs,
                &input_shapes,
            )?;
            let opset = effective_opset(&self.graph, node);
            // Must match what dispatch computes for this node, or prepare-only
            // planning would key a different kernel than execution uses.
            let graph_tokens = std::array::from_fn(|index| {
                let capture = &self.slot_capture[index];
                capture
                    .capture_schedule
                    .as_ref()
                    .is_some_and(|schedule| {
                        schedule.segments.iter().any(|segment| {
                            segment.captured && (segment.start..segment.end).contains(&pi)
                        })
                    })
                    .then_some(capture.device_graph_token)
                    .flatten()
            });
            let (_, key) = self.cache.get_or_create(
                node_id,
                node,
                &input_shapes,
                &self.plan[pi].input_dtypes,
                &constant_inputs,
                &constant_values,
                opset,
                shape_facts,
                self.artifact_config,
                &mut self.provider_artifact_readiness,
                self.ep.as_ref(),
                graph_tokens,
                self.plan[pi]
                    .graph_kernel
                    .then_some(onnx_runtime_ep_api::GraphKernelRequest {
                        initializer_resolver: Some(&super::build::WeightStoreInitializerResolver(
                            self.weights.as_ref(),
                        )),
                        execution_resources: self.execution_resources.as_ref(),
                        scope: onnx_runtime_ep_api::GraphKernelScope::Executor {
                            provider: self.artifact_config.provider(),
                            executor: self.artifact_config.executor(),
                            generation: self.artifact_config.generation(),
                        },

                        graph: &self.graph,
                        node,
                        inputs: &self.plan[pi].inputs,
                    }),
            )?;
            self.kernel_bindings[pi] = Some(key);
        }
        let kernel = self
            .cache
            .get_prebound(
                self.kernel_bindings[pi]
                    .as_ref()
                    .expect("workspace kernel binding installed"),
                &input_shapes,
                shape_facts,
            )
            .expect("workspace kernel resolved immediately before lookup");
        let compiled = kernel;
        let kernel = compiled.kernel();
        let metadata = input_shapes
            .iter()
            .zip(&self.plan[pi].input_dtypes)
            .zip(&self.plan[pi].inputs)
            .map(|((shape, dtype), input)| TensorMetadata::new(*dtype, shape, input.is_some()))
            .collect::<Vec<_>>();
        let output_metadata = if kernel.has_kernel_sized_outputs() {
            super::dispatch::unresolved_output_metadata(node, &self.graph)
        } else {
            workspace_output_metadata(&self.graph, node, symbols, Some(external))
        };
        let preparation = compiled.workspace_preparation_for_collection(
            workspace_context,
            &metadata,
            &output_metadata,
            site,
            validity,
        )?;
        let requirement = match preparation {
            onnx_runtime_ep_api::WorkspacePreparation::Ready(requirement) => requirement,
            onnx_runtime_ep_api::WorkspacePreparation::Deferred => {
                pending.push(PendingWorkspaceSite::node(
                    &[],
                    node.id(),
                    format!(
                        "('{}::{}') requires live tensor bindings or runtime values",
                        node.domain(),
                        node.op_type
                    ),
                ));
                return Ok(WorkspaceSitePreparation::Deferred(pending));
            }
        };
        Ok(WorkspaceSitePreparation::Ready {
            requirement,
            evidence: if bounded_shape {
                WorkspaceBoundEvidence::Bounded
            } else {
                WorkspaceBoundEvidence::Exact
            },
        })
    }

    fn reserve_prepared_workspaces(
        &mut self,
        peak_persistent: WorkspaceRequirement,
        peak_step: WorkspaceRequirement,
    ) -> Result<()> {
        let private = self.in_private_host_arena();
        let replacement = self.workspace_replacement();
        let owners = self.workspaces.active_mut();
        replacement.check(owners.persistent.as_ref(), peak_persistent)?;
        replacement.check(owners.step.as_ref(), peak_step)?;
        Self::reserve_prepared_workspace(
            self.ep.as_ref(),
            &mut owners.persistent,
            peak_persistent,
        )?;
        if private && let Some(owner) = owners.persistent.as_mut() {
            owner.buffer.buffer_mut().require_backing_release();
        }
        Self::reserve_prepared_workspace(self.ep.as_ref(), &mut owners.step, peak_step)?;
        if private && let Some(owner) = owners.step.as_mut() {
            owner.buffer.buffer_mut().require_backing_release();
        }

        Ok(())
    }

    /// Reserve `peak` into `slot` against the device authority, reusing a
    /// large-enough existing preparation. A zero requirement is a no-op.
    pub(super) fn reserve_prepared_workspace(
        ep: &dyn ExecutionProvider,
        slot: &mut Option<PreparedWorkspace>,
        peak: WorkspaceRequirement,
    ) -> Result<()> {
        if peak.capacity.is_empty() {
            return Ok(());
        }
        let bytes = usize::try_from(peak.capacity.minimum()).map_err(|_| {
            SessionError::Internal(format!(
                "workspace requirement {} does not fit usize",
                peak.capacity.minimum()
            ))
        })?;
        if slot
            .as_ref()
            .is_some_and(|prepared| prepared.bytes >= bytes && prepared.alignment >= peak.alignment)
        {
            return Ok(());
        };
        let peak = workspace_high_water(peak, slot.as_ref());
        usize::try_from(peak.capacity.minimum()).map_err(|_| {
            SessionError::Internal(format!(
                "workspace peak {} does not fit usize; reduce the prepared capacity",
                peak.capacity.minimum()
            ))
        })?;
        Self::replace_prepared_workspace(slot, |old| {
            ep.replace_workspace(old, peak.capacity, peak.alignment, peak.role())
        })
    }

    pub(super) fn reserve_tight_workspace(
        ep: &dyn ExecutionProvider,
        slot: &mut Option<PreparedWorkspace>,
        minimum: onnx_runtime_ep_api::HostAdmissionRequirement,
    ) -> Result<()> {
        let service = ep.synchronous_host_workspace().ok_or_else(|| EpError::KernelFailed(format!("provider '{}' has no synchronous Host workspace replacement service; refuse cold resource admission on this execution domain",ep.name())))?;
        let requirement = minimum.requirement();
        Self::replace_prepared_workspace(slot, |old| {
            service.replace_tight(
                old,
                requirement.capacity.minimum(),
                requirement.alignment,
                requirement.role(),
            )
        })
    }

    pub(super) fn upgrade_prepared_workspace(
        ep: &dyn ExecutionProvider,
        slot: &mut Option<PreparedWorkspace>,
        preferred: onnx_runtime_ep_api::HostAdmissionRequirement,
        attempts: &mut onnx_runtime_ep_api::WorkspaceUpgradeAttempts,
    ) -> Result<()> {
        let service = ep.synchronous_host_workspace().ok_or_else(|| EpError::KernelFailed(format!("provider '{}' has no synchronous Host upgrade service; retain its mandatory workspace", ep.name())))?;
        Self::mutate_prepared_workspace(slot, |owner| {
            attempts.try_upgrade(service, owner, preferred).map(|_| ())
        })
    }

    fn replace_prepared_workspace(
        slot: &mut Option<PreparedWorkspace>,
        replace: impl FnOnce(
            &mut Option<WorkspaceAllocation>,
        ) -> onnx_runtime_ep_api::Result<WorkspaceAllocation>,
    ) -> Result<()> {
        Self::mutate_prepared_workspace(slot, |owner| {
            let fresh = replace(owner)?;
            *owner = Some(fresh);
            Ok(())
        })
    }

    fn mutate_prepared_workspace(
        slot: &mut Option<PreparedWorkspace>,
        mutate: impl FnOnce(&mut Option<WorkspaceAllocation>) -> onnx_runtime_ep_api::Result<()>,
    ) -> Result<()> {
        // Restore the owner on normal errors and unwind. Once the provider
        // takes it, the empty option prevents resurrecting a consumed release.
        struct RestoreSlot<'a> {
            slot: &'a mut Option<PreparedWorkspace>,
            owner: Option<WorkspaceAllocation>,
        }
        impl Drop for RestoreSlot<'_> {
            fn drop(&mut self) {
                *self.slot = self.owner.take().map(PreparedWorkspace::from_buffer);
            }
        }
        let owner = slot.take().map(|workspace| workspace.buffer);
        let mut restore = RestoreSlot { slot, owner };
        mutate(&mut restore.owner)?;
        Ok(())
    }

    fn collect_nested_workspace_requirement(
        &self,
        graph: &Graph,
        symbols: &HashMap<SymbolId, usize>,
        scope: &[(NodeId, onnx_runtime_ir::GraphAttribute)],
        reads: &std::cell::RefCell<WorkspaceDependencyRecorder>,
        site_results: &mut Vec<WorkspaceSitePreparation>,
    ) -> Result<()> {
        let claims = onnx_runtime_ep_api::GraphKernelClaims::query(self.ep.as_ref(), graph)?;
        let captures = graph.captured_inputs_by_node();
        for (node_id, node) in graph.nodes().iter() {
            let graph_kernel = claims.contains(node_id);
            if workspace_planning_for_node(self.ep.as_ref(), graph, node, graph_kernel, &self.graph)
                == onnx_runtime_ep_api::WorkspacePlanning::None
            {
                continue;
            }
            let bindings = RecordedWorkspaceSymbols::new(
                symbols,
                reads,
                WorkspaceSiteRegistration::Nested {
                    scope,
                    node: node_id,
                },
            );
            let inputs = if graph_kernel {
                node.inputs_with_captures(captures.get(&node_id).into_iter().flatten().copied())
            } else {
                node.inputs().to_vec()
            };
            let input_shapes = inputs
                .iter()
                .map(|input| match input {
                    None => Some(Vec::new()),
                    Some(value) => graph
                        .value(*value)
                        .tensor_shape()
                        .and_then(|shape| bindings.resolve_shape(shape)),
                })
                .collect::<Option<Vec<_>>>();
            let Some(input_shapes) = input_shapes else {
                site_results.push(WorkspaceSitePreparation::Deferred(vec![PendingWorkspaceSite::node(scope,node_id,format!("('{}::{}') has runtime-dependent formal/captured shapes; resolve actual child bindings before admission", node.domain(), node.op_type))]));
                continue;
            };
            let mut kernel = if graph_kernel {
                self.ep.get_graph_kernel(
                    onnx_runtime_ep_api::GraphKernelRequest {
                        initializer_resolver: Some(&super::build::WeightStoreInitializerResolver(
                            self.weights.as_ref(),
                        )),
                        execution_resources: self.execution_resources.as_ref(),
                        scope: onnx_runtime_ep_api::GraphKernelScope::Executor {
                            provider: self.artifact_config.provider(),
                            executor: self.artifact_config.executor(),
                            generation: self.artifact_config.generation(),
                        },
                        graph,
                        node,
                        inputs: &inputs,
                    },
                    &input_shapes,
                    graph
                        .effective_opset(node)
                        .unwrap_or_else(|| effective_opset(&self.graph, node)),
                )?
            } else {
                self.ep.get_kernel_for_executor(
                    self.artifact_config.provider(),
                    self.artifact_config.executor(),
                    self.artifact_config.generation(),
                    node,
                    &input_shapes,
                    graph
                        .effective_opset(node)
                        .unwrap_or_else(|| effective_opset(&self.graph, node)),
                )?
            };
            let constant_inputs = inputs
                .iter()
                .map(|input| input.is_some_and(|value| is_immutable_initializer(graph, value)))
                .collect::<Vec<_>>();
            kernel.set_constant_inputs(&constant_inputs);
            let constant_values =
                resolve_kernel_constant_inputs(graph, &self.weights, &inputs, &input_shapes)?;
            kernel.prepare_constant_inputs(&constant_values, self.ep.as_ref())?;
            let metadata = input_shapes
                .iter()
                .zip(&inputs)
                .map(|(shape, input)| {
                    let dtype = input
                        .map(|value| graph.value(value).dtype())
                        .unwrap_or(DataType::Undefined);
                    TensorMetadata::new(dtype, shape, input.is_some())
                })
                .collect::<Vec<_>>();
            let output_metadata = if kernel.has_kernel_sized_outputs() {
                super::dispatch::unresolved_output_metadata(node, graph)
            } else {
                workspace_output_metadata(graph, node, &bindings, None)
            };
            let requirement = match kernel.workspace_requirement(&metadata, &output_metadata)? {
                onnx_runtime_ep_api::WorkspacePreparation::Ready(requirement) => requirement,
                onnx_runtime_ep_api::WorkspacePreparation::Deferred => {
                    site_results.push(WorkspaceSitePreparation::Deferred(vec![
                        PendingWorkspaceSite::node(
                            scope,
                            node.id(),
                            format!(
                                "('{}::{}') requires live tensor bindings or runtime values",
                                node.domain(),
                                node.op_type
                            ),
                        ),
                    ]));
                    continue;
                }
            };
            site_results.push(WorkspaceSitePreparation::Ready {
                requirement,
                evidence: WorkspaceBoundEvidence::Temporary,
            });
        }
        for ((node_id, attribute), child) in graph.subgraphs() {
            if claims.contains(*node_id) {
                continue;
            }
            let mut child_scope = scope.to_vec();
            child_scope.push((*node_id, attribute.clone()));
            self.collect_nested_workspace_requirement(
                child,
                symbols,
                &child_scope,
                reads,
                site_results,
            )?;
        }
        Ok(())
    }

    pub(super) fn release_workspaces(&mut self) -> Result<()> {
        // When pinned (an installed fixed-shape verify graph baked this buffer's
        // address), keep the whole lane alive so a later replay reads a
        // valid pointer. `reserve_prepared_workspace` reuses it whenever the next
        // requirement fits, so the pointer stays stable across replays.
        if self.parent_workspace_policy.is_some()
            || self.pin_workspace_lane
            || matches!(
                self.workspace_replacement(),
                WorkspaceReplacement::CapturePinned
            )
        {
            return Ok(());
        }
        if self
            .workspaces
            .active()
            .is_some_and(|pair| !pair.is_empty())
            && self.workspace_completion == WorkspaceCompletion::AwaitingValidation
        {
            self.refresh_awaiting_workspace_completion()?;
            if self.workspace_completion == WorkspaceCompletion::AwaitingValidation {
                return Ok(());
            }
        }
        if self.in_private_host_arena()
            && self.workspace_completion == WorkspaceCompletion::Completed
        {
            self.workspaces
                .retire_private(self.ep.as_ref())
                .map_err(Into::into)
        } else if self.workspace_completion == WorkspaceCompletion::Completed {
            self.workspaces.recycle_completed(&self.ep)
        } else {
            self.workspaces.retire_step(self.ep.as_ref())
        }
    }

    /// Whether this executor's workspace lane is pinned across runs.
    pub(crate) fn workspace_lane_pinned(&self) -> bool {
        self.pin_workspace_lane
    }

    /// Pin (or unpin) both workspace lifetime peaks across runs. Pinning
    /// keeps the reserved scratch buffer alive so a captured fixed-shape graph
    /// (the M=K speculative verify) replays against a stable pointer; unpinning
    /// permits idle publication or retirement on the next release. See [`Self::pin_workspace_lane`].
    pub(crate) fn set_pin_workspace_lane(&mut self, pin: bool) {
        self.pin_workspace_lane = pin;
    }

    /// Bind the graph's symbols to concrete sizes from the actual bound-input
    /// shapes, validating rank and static dims and detecting symbol conflicts.
    pub(super) fn bind_symbols<I: RunInput>(
        &mut self,
        inputs: &[(&str, I)],
        external: &ExternalBindings<'_>,
    ) -> Result<HashMap<SymbolId, usize>> {
        self.supplied_host_inputs.clear();
        let result = (|| {
            let mut bindings: HashMap<SymbolId, usize> = HashMap::new();
            for (argument, (name, tensor)) in inputs.iter().enumerate() {
                let vid =
                    *self
                        .input_index
                        .get(*name)
                        .ok_or_else(|| SessionError::InputNotFound {
                            name: (*name).to_string(),
                        })?;
                self.supplied_host_inputs.record(vid, argument);
                // Ordinary host uploads borrow/copy a contiguous byte prefix. A
                // custom strided Tensor must never be silently reinterpreted as
                // dense storage; explicit fixed-stride bindings carry that layout.
                if !tensor.is_contiguous() {
                    return Err(SessionError::Internal(format!(
                        "host input '{name}' has non-contiguous strides {:?} for {:?} shape {:?}; ordinary host input uploads require contiguous storage: materialize a contiguous host tensor or use allocate_device_binding_fixed_strides to preserve a physical layout",
                        tensor.strides(),
                        tensor.dtype(),
                        tensor.shape()
                    )));
                }
                self.bind_input_shape(name, vid, tensor.dtype(), tensor.shape(), &mut bindings)?;
            }
            self.supplied_host_inputs.finish();
            for (&vid, value) in &external.inputs {
                let name = self.graph.value(vid).name.as_deref().unwrap_or("<unnamed>");
                self.bind_input_shape(name, vid, value.dtype, &value.shape, &mut bindings)?;
            }
            for vid in self.omitted_initializer_inputs(external) {
                let weight = &self.graph.initializers()[&vid];
                let name = self
                    .graph
                    .value(vid)
                    .name
                    .as_deref()
                    .unwrap_or("<unnamed default>");
                self.bind_input_shape(name, vid, weight.dtype(), weight.dims(), &mut bindings)?;
            }
            Ok(bindings)
        })();
        if result.is_err() {
            self.supplied_host_inputs.clear();
        }
        result
    }

    fn validate_binding_dtype(&self, name: &str, value: ValueId, dtype: DataType) -> Result<()> {
        let expected = self.value_dtypes[&value];
        if dtype != expected {
            return Err(SessionError::DtypeMismatch {
                name: name.to_string(),
                expected: format!("{expected:?}"),
                got: format!("{dtype:?}"),
            });
        }
        Ok(())
    }

    pub(super) fn bind_input_shape(
        &self,
        name: &str,
        vid: ValueId,
        dtype: DataType,
        shape: &[usize],
        bindings: &mut HashMap<SymbolId, usize>,
    ) -> Result<()> {
        self.validate_binding_dtype(name, vid, dtype)?;
        let Some(decl) = &self.value_shapes[&vid] else {
            return Ok(());
        };
        if decl.len() != shape.len() {
            return Err(SessionError::RankMismatch {
                name: name.to_string(),
                expected: decl.len(),
                got: shape.len(),
            });
        }
        for (dim, &actual) in decl.iter().zip(shape) {
            match dim {
                Dim::Static(n) if *n != actual => {
                    return Err(SessionError::ShapeMismatch {
                        name: name.to_string(),
                        expected: as_static_shape(decl).unwrap_or_default(),
                        got: shape.to_vec(),
                    });
                }
                Dim::Static(_) => {}
                Dim::Symbolic(s) => {
                    if let Some(&prev) = bindings.get(s) {
                        if prev != actual {
                            let sym = self
                                .symbol_name(*s)
                                .unwrap_or_else(|| format!("symbol#{}", s.0));
                            return Err(SessionError::SymbolConflict {
                                symbol: sym,
                                first: prev,
                                second: actual,
                            });
                        }
                    } else {
                        bindings.insert(*s, actual);
                    }
                }
            }
        }
        Ok(())
    }

    /// Human-readable name of a symbol, if the graph recorded one.
    pub(super) fn symbol_name(&self, s: SymbolId) -> Option<String> {
        self.graph
            .symbol_constraints
            .get(&s)
            .and_then(|c| c.name.clone())
    }

    /// Sequential topological executor.
    pub(crate) fn visit_primary_managed_buffers<'a>(
        &'a self,
        visitor: &mut impl FnMut(crate::SessionBufferAllocation<'a>),
    ) {
        for (&value, buffer) in &self.buffers {
            if let Some(owner) = buffer.managed_owner() {
                visitor(crate::SessionBufferAllocation {
                    value,
                    name: self
                        .graph
                        .try_value(value)
                        .and_then(|meta| meta.name.as_deref()),
                    allocation: owner.identity(),
                    buffer_bytes: buffer.len(),
                    storage: crate::SessionBufferStorage::Resident,
                });
            }
        }
        for (&value, owner) in &self.shared_buffers {
            let buffer = owner.buffer();
            if let Some(managed) = buffer.managed_owner() {
                visitor(crate::SessionBufferAllocation {
                    value,
                    name: self
                        .graph
                        .try_value(value)
                        .and_then(|meta| meta.name.as_deref()),
                    allocation: managed.identity(),
                    buffer_bytes: buffer.len(),
                    storage: crate::SessionBufferStorage::Shared,
                });
            }
        }
    }

    pub(crate) fn run(&mut self, inputs: &[(&str, &Tensor)]) -> Result<Vec<Tensor>> {
        self.run_outputs(inputs)?
            .into_iter()
            .map(|output| {
                match output {
                    SessionOutput::Tensor(tensor) => Ok(tensor),
                    SessionOutput::Sequence(_) => Err(SessionError::SequenceOp {
                        op: "<graph output>".to_string(),
                        reason: "the tensor-only run API received a Sequence graph output; use InferenceSession::run_outputs to preserve sequence values".to_string(),
                    }),
                }
            })
            .collect()
    }

    pub(crate) fn run_host_inputs(
        &mut self,
        inputs: &[(&str, crate::HostTensorRef<'_>)],
    ) -> Result<Vec<Tensor>> {
        if self.heterogeneous.is_some() {
            return Err(SessionError::UnsupportedModel { reason: "run_host_inputs cannot lend host input views to a heterogeneous plan; use run with owned Tensor inputs or build a single-provider session".into() });
        }
        let result = self.run_scoped_mode(
            inputs,
            &HashMap::new(),
            &ExternalBindings::default(),
            RunMode::Eager,
            None,
            None,
        );
        self.release_workspaces()?;
        let ScopedRunResult::Executed(outputs) = result? else {
            unreachable!("eager runs execute")
        };
        outputs.into_iter().map(|output| match output {
            Some(SessionOutput::Tensor(tensor)) => Ok(tensor),
            Some(SessionOutput::Sequence(_)) => Err(SessionError::SequenceOp { op: "<graph output>".into(), reason: "run_host_inputs returns only tensor outputs; use run_outputs with owned Tensor inputs for Sequence graph outputs".into() }),
            None => Err(SessionError::Internal("run_host_inputs unexpectedly suppressed an unbound graph output; inspect the output binding plan".into())),
        }).collect()
    }

    pub(crate) fn run_outputs(&mut self, inputs: &[(&str, &Tensor)]) -> Result<Vec<SessionOutput>> {
        if let Some(heterogeneous) = self.heterogeneous.as_mut() {
            return heterogeneous
                .run(inputs)
                .map(|outputs| outputs.into_iter().map(SessionOutput::Tensor).collect());
        }
        let result = self.run_scoped(inputs, &HashMap::new(), &ExternalBindings::default());
        self.release_workspaces()?;
        result?
            .into_iter()
            .map(|output| {
                output.ok_or_else(|| {
                    SessionError::Internal(
                        "ordinary run unexpectedly suppressed a bound graph output".into(),
                    )
                })
            })
            .collect()
    }

    pub(crate) fn run_with_device_bindings(
        &mut self,
        inputs: &[(&str, &Tensor)],
        bindings: &mut [DeviceIoBinding],
    ) -> Result<crate::DeviceBindingOutputs> {
        self.run_device_bindings(inputs, bindings, RunBindingLifetime::Persistent)
    }

    pub(crate) fn run_with_scoped_device_bindings(
        &mut self,
        inputs: &[(&str, &Tensor)],
        bindings: &mut [DeviceIoBinding],
    ) -> Result<crate::DeviceBindingOutputs> {
        self.run_device_bindings(inputs, bindings, RunBindingLifetime::Scoped)
    }

    fn run_device_bindings(
        &mut self,
        inputs: &[(&str, &Tensor)],
        bindings: &mut [DeviceIoBinding],
        lifetime: RunBindingLifetime,
    ) -> Result<crate::DeviceBindingOutputs> {
        if self.heterogeneous.is_some() {
            return Err(heterogeneous_api_error(
                "execution with persistent device bindings/state",
            ));
        }
        let validation_submission =
            self.begin_device_validation_submission_for_bindings(bindings)?;
        let mut external = self.prepare_external_bindings(bindings)?;
        external.lifetime = lifetime;
        let result = self.run_scoped_mode(
            inputs,
            &HashMap::new(),
            &external,
            RunMode::Eager,
            Some(validation_submission),
            None,
        );
        self.scratch_external_bindings = external.into_scratch();
        self.release_workspaces()?;
        let outputs = match result? {
            ScopedRunResult::Executed(outputs) => outputs,
            ScopedRunResult::NotCapturable(_) => unreachable!("eager runs are always executed"),
        };
        outputs
            .into_iter()
            .map(|output| match output {
                None => Ok(None),
                Some(SessionOutput::Tensor(tensor)) => Ok(Some(tensor)),
                Some(SessionOutput::Sequence(_)) => Err(SessionError::SequenceOp {
                    op: "<graph output>".to_string(),
                    reason: "run_with_device_bindings cannot return an unbound Sequence graph output; use run_outputs without tensor device bindings".to_string(),
                }),
            })
            .collect()
    }

    pub(crate) fn arm_block_quantized_moe_traffic(&mut self, request_id: u32) -> Result<usize> {
        self.reset_device_graph()?;
        self.cache.arm_block_quantized_moe_traffic(request_id)
    }

    pub(crate) fn reset_block_quantized_moe_traffic(&mut self) -> Result<()> {
        self.cache.reset_block_quantized_moe_traffic()
    }

    pub(crate) fn snapshot_block_quantized_moe_traffic(
        &self,
    ) -> Result<onnx_runtime_ep_api::BlockQuantizedMoeTraffic> {
        self.cache.snapshot_block_quantized_moe_traffic()
    }

    #[cfg(all(test, feature = "gpu-tests"))]
    pub(crate) fn inject_block_quantized_moe_traffic_fault_for_test(
        &self,
        fault: onnx_runtime_ep_cuda::kernels::block_quantized_moe::BlockQuantizedMoeTrafficFaultForTest,
    ) -> Result<()> {
        self.cache
            .inject_block_quantized_moe_traffic_fault_for_test(fault)
    }

    pub(crate) fn disarm_block_quantized_moe_traffic(&mut self) -> Result<()> {
        self.reset_device_graph()?;
        self.cache.disarm_block_quantized_moe_traffic()
    }

    pub(crate) fn try_capture_with_device_bindings(
        &mut self,
        inputs: &[(&str, &Tensor)],
        bindings: &mut [DeviceIoBinding],
    ) -> Result<DeviceGraphCaptureResult> {
        if self.heterogeneous.is_some() {
            return Err(heterogeneous_api_error(
                "mixed-provider device-graph capture",
            ));
        }
        if optional_ops::graph_uses_optional_ops(&self.graph) {
            return Ok(DeviceGraphCaptureResult::NotCapturable(
                CaptureDeclineReport::one(CaptureDecline::graph(
                    "Optional operators use host orchestration and may alias run-scoped payload storage; run this graph eagerly",
                )),
            ));
        }
        if self.cap().device_graph_token.is_some() {
            self.reset_device_graph()?;
        }
        let external = self.prepare_external_bindings(bindings)?;
        let result = self.run_scoped_mode(
            inputs,
            &HashMap::new(),
            &external,
            RunMode::Capture,
            None,
            None,
        );
        self.scratch_external_bindings = external.into_scratch();
        self.release_workspaces()?;
        match result? {
            ScopedRunResult::Executed(outputs) => {
                let mut tensors = Vec::with_capacity(outputs.len());
                for output in outputs {
                    match output {
                        None => tensors.push(None),
                        Some(SessionOutput::Tensor(tensor)) => tensors.push(Some(tensor)),
                        Some(SessionOutput::Sequence(_)) => {
                            self.reset_device_graph()?;
                            return Ok(DeviceGraphCaptureResult::NotCapturable(
                                CaptureDeclineReport::one(CaptureDecline::graph(
                                    "device graph capture cannot return a Sequence graph output",
                                )),
                            ));
                        }
                    }
                }
                let token = self.cap().device_graph_token.ok_or_else(|| {
                    SessionError::Internal(
                        "device graph capture completed without an installation token".into(),
                    )
                })?;
                for binding in bindings.iter_mut() {
                    binding.set_device_graph_token(token);
                }
                let requirement = self.provider_artifact_readiness.captured_requirement();
                self.cap_mut().provider_artifact_requirement = requirement;
                self.cap_mut().device_graph_signature = Some(Self::binding_signature(bindings));
                Ok(DeviceGraphCaptureResult::Captured(tensors))
            }
            ScopedRunResult::NotCapturable(reason) => {
                Ok(DeviceGraphCaptureResult::NotCapturable(reason))
            }
        }
    }

    /// Replay the installed device graph for one decode step. Returns `true` when
    /// the graph remains installed and valid for the next step, or `false` when a
    /// control-flow branch flip retired it mid-step (the token was still produced
    /// correctly via an eager fallback) and the caller must re-warm/re-capture.
    pub(crate) fn replay_device_graph(&mut self, bindings: &mut [DeviceIoBinding]) -> Result<bool> {
        if self.heterogeneous.is_some() {
            return Err(heterogeneous_api_error(
                "mixed-provider device-graph replay",
            ));
        }
        // Fast replay bypasses the scoped runner, so it must drive the same
        // executor-local authority that gates eager execution and capture.
        // Complete any transition published by binding preparation before
        // relaunching the installed graph. Pending or failed outcomes remain
        // latched until a later cache miss advances the epoch.
        self.provider_artifact_readiness.finalize_if_needed(
            self.ep.as_ref(),
            self.artifact_config,
            &self.graph,
            &self.finalized_expert_banks,
        )?;
        let route_residency = self
            .provider_artifact_readiness
            .route_residency(self.ep.name(), self.instance_id)?;
        if !self.bindings_match_graph_signature(bindings) {
            self.reset_device_graph()?;
            return Err(SessionError::Internal(
                "device graph replay bindings changed logical/physical shape, logical-exposure \
                 policy, address, or I/O identity; graph was invalidated"
                    .into(),
            ));
        }
        let token = self.cap().device_graph_token.ok_or_else(|| {
            SessionError::Internal("device graph replay has no installation token".into())
        })?;
        // The installed graph for this slot can be reset out-of-band while our
        // host-side signature/schedule stays live: a kernel-variant eviction
        // retires kernels baked into a captured graph and resets BOTH the Primary
        // (M=1 decode) and Verify (M=K speculative) EP slots. That desync is
        // reachable only once both slots are populated (MTP: the M=1 base decode
        // and the M=K verify each install a graph, doubling per-node kernel
        // variants past the eviction bound). Replaying an emptied slot would
        // hard-error ("no executable is installed"); detect it and report an
        // invalidation so the caller re-warms and re-captures, exactly as it does
        // for a control-flow branch flip.
        if !self.ep.has_owned_device_graph(token)? {
            self.reset_device_graph()?;
            return Ok(false);
        }
        // Whole-subgraph capture (a single graph, no eager seams) keeps the
        // zero-host-work fast path: just relaunch the one installed graph.
        // Segmented capture must re-establish the run context and interleave
        // segment replays with eager seam-node execution, so it routes through
        // the scoped runner in replay mode. A missing schedule means prior
        // segmented state was lost — never assume whole-graph replay.
        let Some(single_graph) = self
            .cap()
            .capture_schedule
            .as_ref()
            .map(CaptureSchedule::is_single_graph)
        else {
            self.reset_device_graph()?;
            return Ok(false);
        };
        if single_graph {
            let exact_requirement = &self.cap().provider_artifact_requirement;
            let artifact_use = self.provider_artifact_readiness.acquire_use(
                self.ep.as_ref(),
                self.artifact_config,
                Some(exact_requirement),
            )?;
            let mut validation_submission =
                self.begin_device_validation_submission_for_bindings(bindings)?;
            if let Err(replay_error) = self.ep.replay_owned_device_graph(token) {
                let sync = self.ep.sync();
                drop(artifact_use);
                let validation = match sync {
                    Ok(()) => self.finish_device_validation_boundary_after_sync(route_residency),
                    Err(error) => Err(error.into()),
                };
                validation_submission.disarm();
                return match validation {
                    Ok(()) => Err(replay_error.into()),
                    Err(validation_error) => Err(SessionError::Internal(format!(
                        "device graph replay failed: {replay_error}; deferred validation cleanup \
                         also failed: {validation_error}"
                    ))),
                };
            }
            let sync = self.ep.sync();
            drop(artifact_use);
            let validation = match sync {
                Ok(()) => self.finish_device_validation_boundary_after_sync(route_residency),
                Err(error) => Err(error.into()),
            };
            validation_submission.disarm();
            validation?;
            return Ok(true);
        }
        let validation_submission =
            self.begin_device_validation_submission_for_bindings(bindings)?;
        let artifact_requirement = self.cap().provider_artifact_requirement.clone();
        let external = self.prepare_external_bindings(bindings)?;
        let result = self.run_scoped_mode::<&Tensor>(
            &[],
            &HashMap::new(),
            &external,
            RunMode::Replay,
            Some(validation_submission),
            Some(artifact_requirement),
        );
        self.scratch_external_bindings = external.into_scratch();
        self.release_workspaces()?;
        match result? {
            // `run_scoped_mode` clears `capture_schedule` when a branch flip
            // retired the graph this step; report that so the caller re-arms.
            ScopedRunResult::Executed(_) => Ok(self.cap().capture_schedule.is_some()),
            ScopedRunResult::NotCapturable(reason) => {
                self.reset_device_graph()?;
                Err(SessionError::Internal(format!(
                    "segmented device graph replay lost its schedule: {reason}"
                )))
            }
        }
    }

    pub(crate) fn reset_device_graph(&mut self) -> Result<bool> {
        if self.heterogeneous.is_some() {
            return Err(heterogeneous_api_error("mixed-provider device-graph reset"));
        }
        // Only upgrade a clean completed receipt here. If an earlier output read
        // already observed a failed receipt, leave `AwaitingValidation` intact so
        // `finish_device_validation_boundary()` below consumes and clears the
        // failed boundary while still surfacing the error.
        let _ = self.refresh_awaiting_workspace_completion();
        let token = self.cap().device_graph_token;
        let has_pending_validation = self.pending_device_validation.is_some()
            || self.workspace_completion == WorkspaceCompletion::AwaitingValidation;
        if has_pending_validation {
            self.finish_device_validation_boundary()?;
        } else {
            self.ep.sync()?;
        }
        let reset = match token {
            Some(token) => self.ep.reset_owned_device_graph(token)?,
            None => false,
        };
        if token.is_some() {
            let cap = self.cap_mut();
            cap.device_graph_token = None;
            cap.provider_artifact_requirement = CapturedProviderArtifactRequirement::Uncaptured;
            cap.device_graph_signature = None;
            cap.capture_schedule = None;
            cap.capture_cf_shapes.clear();
            cap.capture_warm_seeded.clear();
        }
        self.drain_capture_deferred_frees()?;
        Ok(reset)
    }

    /// Release every buffer parked in [`Self::capture_deferred_frees`] once
    /// stream capture is no longer active. Frees entries independently so one
    /// provider deallocation failure cannot leak the remaining allocations.
    pub(super) fn drain_capture_deferred_frees(&mut self) -> Result<()> {
        let mut first_error = None;
        for old in self.capture_deferred_frees.drain(..) {
            if let Err(error) = self.ep.deallocate(old)
                && first_error.is_none()
            {
                first_error = Some(SessionError::from(error));
            }
        }
        match first_error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    /// Retire every graph slot that currently holds an installed device graph.
    /// Called before a streaming-transient eager run can reclaim or recycle
    /// internal executor buffers whose device addresses may be baked into an
    /// installed graph.
    pub(super) fn reset_all_device_graphs(&mut self) -> Result<()> {
        let original_slot = self.graph_slot;
        let mut first_error = None;
        for slot in [DeviceGraphSlot::Primary, DeviceGraphSlot::Verify] {
            if self.slot_capture[slot.index()].device_graph_token.is_some() {
                self.graph_slot = slot;
                if let Err(error) = self.reset_device_graph()
                    && first_error.is_none()
                {
                    first_error = Some(error);
                }
            }
        }
        self.graph_slot = original_slot;
        match first_error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    /// Which of the EP's captured-graph slots this executor drives.
    pub(crate) fn graph_slot(&self) -> DeviceGraphSlot {
        self.graph_slot
    }

    /// Host-side captured-graph bookkeeping for the slot this executor is
    /// currently driving ([`Self::graph_slot`]). All capture/replay/seeding
    /// state reads and writes go through here so the `Primary` (M=1) and
    /// `Verify` (M=k+1) graphs never share a signature/schedule.
    #[inline]
    pub(super) fn cap(&self) -> &SlotCaptureState {
        &self.slot_capture[self.graph_slot.index()]
    }

    /// Mutable accessor mirroring [`Self::cap`].
    #[inline]
    pub(super) fn cap_mut(&mut self) -> &mut SlotCaptureState {
        let slot = self.graph_slot.index();
        &mut self.slot_capture[slot]
    }

    /// Retarget this executor's captured-graph slot. With per-slot host capture
    /// state ([`Self::slot_capture`]) each slot owns an independent
    /// signature/schedule/warm-shape set, so switching slots must NOT reset the
    /// other slot's installed graph — that is precisely what let the M=1 decode
    /// clobber the M=k+1 verify graph and pinned verify replays at 0. The switch
    /// is now a pure retarget: the EP keeps one [`CudaGraphLifecycle`] per slot,
    /// and this executor simply points its capture/replay calls at `slot`.
    /// Idempotent when `slot` already matches. Used to route the main executor's
    /// verify forward to [`DeviceGraphSlot::Verify`] while M=1 decode keeps
    /// [`DeviceGraphSlot::Primary`].
    pub(crate) fn set_graph_slot(&mut self, slot: DeviceGraphSlot) -> Result<()> {
        self.graph_slot = slot;
        Ok(())
    }

    /// Structured segment-boundary reasons from the most recent capture: one
    /// entry per non-capturable seam node the CUDA EP ran eagerly between
    /// captured segments. Empty for a whole-subgraph (single-graph) capture.
    pub(crate) fn capture_segmentation(&self) -> &[CaptureDecline] {
        &self.cap().capture_segmentation
    }

    /// Number of captured device-graph segments installed by the most recent
    /// capture (1 for a whole-subgraph capture, >=2 when seams split it).
    pub(crate) fn captured_segment_count(&self) -> usize {
        self.cap()
            .capture_schedule
            .as_ref()
            .map(CaptureSchedule::captured_segments)
            .unwrap_or(0)
    }

    pub(crate) fn check_device_capture_error(&self) -> Result<u32> {
        self.ep.sync()?;
        match self.pending_device_validation {
            Some(token) => self
                .ep
                .consume_device_validation_error(
                    self.validation_registration
                        .as_ref()
                        .expect("executor validation registration exists until Drop"),
                    token,
                )
                .map_err(SessionError::from),
            None => Ok(0),
        }
    }

    pub(crate) fn device_allocation_counts(&self) -> Option<DeviceAllocationCounts> {
        self.ep
            .device_allocation_counts()
            .map(|(allocations, frees)| DeviceAllocationCounts { allocations, frees })
    }

    pub(crate) fn raw_device_allocation_site_stats(
        &self,
    ) -> Vec<onnx_runtime_ep_api::RawDeviceAllocationSiteStats> {
        self.ep.raw_device_allocation_site_stats()
    }

    /// Place any long-lived device memory the provider holds under `governor`.
    /// Whether the memory this executor's provider hands out commits
    /// physically as it is used. See
    /// [`DeviceAllocator::commits_on_demand`](onnx_runtime_memory_api::DeviceAllocator::commits_on_demand).
    pub(crate) fn commits_on_demand(&self) -> bool {
        self.ep.commits_on_demand()
    }

    pub(crate) fn adopt_memory_governor(
        &self,
        governor: &dyn onnx_runtime_memory_governor::MemoryGovernor,
        tier: onnx_runtime_memory_api::Tier,
        holder: onnx_runtime_memory_governor::HolderId,
    ) -> onnx_runtime_ep_api::Result<u64> {
        self.ep.adopt_memory_governor(governor, tier, holder)
    }

    pub(crate) fn set_weight_residency_budget(
        &self,
        budget_bytes: u64,
    ) -> onnx_runtime_ep_api::Result<Option<u64>> {
        self.ep.set_weight_residency_budget(budget_bytes)
    }

    pub(crate) fn max_lazy_weight_working_set_bytes(&self) -> u64 {
        self.plan
            .iter()
            .map(|node| {
                node.lazy_weight_inputs
                    .iter()
                    .filter_map(|value_id| self.weight_handles.get(value_id))
                    .filter_map(|handle| handle.as_lazy())
                    .map(|weight| weight.region_bytes_len() as u64)
                    .sum()
            })
            .max()
            .unwrap_or(0)
    }

    pub(super) fn binding_signature(bindings: &[DeviceIoBinding]) -> Vec<DeviceBindingSignature> {
        bindings
            .iter()
            .map(|binding| DeviceBindingSignature {
                input_name: binding.input_name().to_string(),
                binds_input: binding.binds_input(),
                output_name: binding.output_name().map(str::to_string),
                dtype: binding.dtype,
                physical_shape: binding.physical_shape().to_vec(),
                kernel_input_shape: binding.kernel_input_shape().to_vec(),
                accepts_output_subshape: binding.output_name().is_some()
                    && binding.logical_shape() != binding.physical_shape(),
                exposes_logical_input_shape: binding.exposes_logical_input_shape(),
                mask_decode_freeze_safe: binding.mask_decode_freeze_safe(),
                fixed_physical_strides: binding.fixed_physical_strides(),
                device_ptr: binding.device_ptr() as usize,
            })
            .collect()
    }

    pub(super) fn captured_graph_tokens_for_plan_index(
        &self,
        plan_index: usize,
    ) -> [Option<DeviceGraphToken>; DeviceGraphSlot::COUNT] {
        std::array::from_fn(|index| {
            let capture = &self.slot_capture[index];
            capture
                .capture_schedule
                .as_ref()
                .is_some_and(|schedule| {
                    schedule.segments.iter().any(|segment| {
                        segment.captured && (segment.start..segment.end).contains(&plan_index)
                    })
                })
                .then_some(capture.device_graph_token)
                .flatten()
        })
    }

    fn bindings_match_graph_signature(&self, bindings: &[DeviceIoBinding]) -> bool {
        self.cap()
            .device_graph_signature
            .as_deref()
            .is_some_and(|signature| {
                signature.len() == bindings.len()
                    && signature.iter().zip(bindings).all(|(expected, binding)| {
                        expected.input_name == binding.input_name()
                            && expected.binds_input == binding.binds_input()
                            && expected.output_name.as_deref() == binding.output_name()
                            && expected.dtype == binding.dtype
                            && expected.physical_shape == binding.physical_shape()
                            && (expected.fixed_physical_strides
                                || self.segmented_binding_keeps_dynamic_input_eager(binding)
                                || (expected.kernel_input_shape == binding.kernel_input_shape()
                                    && expected.accepts_output_subshape
                                        == (binding.output_name().is_some()
                                            && binding.logical_shape()
                                                != binding.physical_shape())))
                            && expected.exposes_logical_input_shape
                                == binding.exposes_logical_input_shape()
                            && expected.mask_decode_freeze_safe == binding.mask_decode_freeze_safe()
                            && expected.fixed_physical_strides == binding.fixed_physical_strides()
                            && expected.device_ptr == binding.device_ptr() as usize
                    })
            })
    }

    fn segmented_binding_keeps_dynamic_input_eager(&self, binding: &DeviceIoBinding) -> bool {
        if !binding.has_dynamic_logical_input_shape() || !binding.binds_input() {
            return false;
        }
        let Some(schedule) = self.cap().capture_schedule.as_ref() else {
            return false;
        };
        if schedule.is_single_graph() {
            return false;
        }
        let Some(input) = self.input_index.get(binding.input_name()) else {
            return false;
        };
        !schedule.segments.iter().any(|segment| {
            segment.captured
                && (segment.start..segment.end).any(|pi| {
                    self.plan[pi]
                        .inputs
                        .iter()
                        .any(|planned_input| planned_input.as_ref() == Some(input))
                })
        })
    }

    pub(super) fn prepare_external_bindings<'input>(
        &mut self,
        bindings: &'input mut [DeviceIoBinding],
    ) -> Result<ExternalBindings<'input>> {
        let external = std::mem::take(&mut self.scratch_external_bindings);
        self.refill_external_bindings(external, bindings, false)
    }

    /// As [`Self::prepare_external_bindings`], but when `plan_capacity` is set the
    /// input value shapes bind a growing/logical-exposing input at its *physical
    /// capacity* rather than its current logical prefix.
    ///
    /// This is used only by prepare-only workspace planning
    /// ([`Self::prepare_with_device_bindings`]), which never executes a node: a
    /// governed kernel workspace must be reserved for the *maximum* extent an
    /// input reaches across the session, not the logical prefix bound at
    /// preparation time. A binding that exposes its logical prefix
    /// ([`DeviceIoBinding::exposes_logical_input_shape`]) — e.g. a growing-KV
    /// decode cache that cannot be frozen to capacity — otherwise binds its
    /// sequence symbol to the current (0/prefill) length, so the reserved
    /// SessionPersistent decode workspace is sized far below what steady-state
    /// decode consumes and later steps fault on the workspace invariant (#1179).
    /// Sizing against physical capacity over-reserves (reserve ≥ consume), which
    /// is exactly correct for a reservation; execution still binds the logical
    /// prefix and fits under it. For logical-exposing bindings, declared static
    /// axes remain fixed after logical/capacity validation; padding on those
    /// axes still contributes to physical strides/backing, not logical growth.
    pub(super) fn prepare_external_bindings_mode<'input>(
        &self,
        bindings: &'input mut [DeviceIoBinding],
        plan_capacity: bool,
    ) -> Result<ExternalBindings<'input>> {
        self.refill_external_bindings(ExternalBindings::default(), bindings, plan_capacity)
    }

    fn refill_external_bindings<'input>(
        &self,
        mut external: ExternalBindings<'input>,
        bindings: &'input mut [DeviceIoBinding],
        plan_capacity: bool,
    ) -> Result<ExternalBindings<'input>> {
        external.lifetime = RunBindingLifetime::Persistent;
        let mut seen_inputs: FastSet<&str> =
            FastSet::with_capacity_and_hasher(bindings.len(), Default::default());
        let mut seen_outputs: FastSet<&str> =
            FastSet::with_capacity_and_hasher(bindings.len(), Default::default());
        for binding in bindings.iter() {
            if binding.binds_input() && !seen_inputs.insert(binding.input_name()) {
                return Err(SessionError::Internal(format!(
                    "duplicate device input binding '{}'",
                    binding.input_name()
                )));
            }
            if let Some(output) = binding.output_name()
                && !seen_outputs.insert(output)
            {
                return Err(SessionError::Internal(format!(
                    "duplicate device output binding '{output}'"
                )));
            }
        }
        if !external.inputs.is_empty() {
            external.inputs.retain(|vid, _| {
                self.graph
                    .value(*vid)
                    .name
                    .as_deref()
                    .is_some_and(|name| seen_inputs.contains(name))
            });
        }
        if !external.outputs.is_empty() {
            external.outputs.retain(|vid, _| {
                self.graph
                    .value(*vid)
                    .name
                    .as_deref()
                    .is_some_and(|name| seen_outputs.contains(name))
            });
        }
        drop(seen_inputs);
        drop(seen_outputs);
        for binding in bindings.iter() {
            binding.require_usable()?;
        }
        for (binding_index, binding) in bindings.iter_mut().enumerate() {
            let ptr = binding.buffer_mut().as_mut_ptr();
            let input_name = binding.input_name();
            let bind_input = binding.binds_input();
            let output_name = binding.output_name();
            let dtype = binding.dtype;
            let len = binding.buffer().len();
            let alignment = binding.buffer().alignment();
            let device = binding.buffer().device();
            if device != self.ep.device_id() {
                return Err(SessionError::Internal(format!(
                    "device binding '{input_name}' is on {device:?}, session is on {:?}",
                    self.ep.device_id()
                )));
            }
            let physical_shape = binding.physical_shape();
            let fixed_physical_strides = binding.fixed_physical_strides();
            let name = crate::tensor::binding_name(bind_input, input_name, output_name)?;
            let required = crate::tensor::required_binding_bytes(dtype, physical_shape, name)?;
            crate::tensor::validate_binding_capacity(name, dtype, physical_shape, required, len)?;
            if bind_input {
                let input_vid = *self.input_index.get(input_name).ok_or_else(|| {
                    SessionError::InputNotFound {
                        name: input_name.to_string(),
                    }
                })?;
                let value = external
                    .inputs
                    .entry(input_vid)
                    .or_insert_with(|| ExternalValue {
                        backing_source: None,
                        dtype,
                        shape: Vec::new(),
                        accepts_subshape: false,
                        strides: None,
                        fixed_stride_shape: None,
                        ptr: ptr as usize,
                        len,
                        alignment,
                        device,
                    });
                value.backing_source = Some(RunBackingSource::DeviceBinding(binding_index));
                value.dtype = dtype;
                if plan_capacity {
                    refill_binding_capacity_shape(
                        input_name,
                        self.value_shapes.get(&input_vid).and_then(|s| s.as_deref()),
                        physical_shape,
                        binding.logical_shape(),
                        binding.exposes_logical_input_shape(),
                        &mut value.shape,
                    )?;
                } else {
                    value.shape.clear();
                    value.shape.extend_from_slice(binding.kernel_input_shape());
                }
                value.accepts_subshape = false;
                if fixed_physical_strides {
                    dispatch::refill_contiguous_strides(
                        value.strides.get_or_insert_default(),
                        physical_shape,
                    )?;
                    let stable_shape = value.fixed_stride_shape.get_or_insert_default();
                    stable_shape.clear();
                    stable_shape.extend_from_slice(physical_shape);
                } else {
                    value.strides = None;
                    value.fixed_stride_shape = None;
                }
                value.ptr = ptr as usize;
                value.len = len;
                value.alignment = alignment;
                value.device = device;
            }
            if let Some(output_name) = output_name {
                let output_vid = *self.output_index.get(output_name).ok_or_else(|| {
                    SessionError::Internal(format!(
                        "device binding output not found: {output_name}"
                    ))
                })?;
                if self.sequence_values.contains(&output_vid) {
                    return Err(SessionError::SequenceOp {
                        op: "<graph output binding>".to_string(),
                        reason: format!(
                            "graph output '{output_name}' is a Sequence value and cannot be bound to tensor device storage"
                        ),
                    });
                }
                self.validate_binding_dtype(output_name, output_vid, dtype)?;
                let value = external
                    .outputs
                    .entry(output_vid)
                    .or_insert_with(|| ExternalValue {
                        backing_source: None,
                        dtype,
                        shape: Vec::new(),
                        accepts_subshape: false,
                        strides: None,
                        fixed_stride_shape: None,
                        ptr: ptr as usize,
                        len,
                        alignment,
                        device,
                    });
                value.backing_source = Some(RunBackingSource::DeviceBinding(binding_index));
                value.dtype = dtype;
                value.shape.clear();
                value.shape.extend_from_slice(binding.physical_shape());
                value.accepts_subshape = binding.logical_shape() != binding.physical_shape();
                if fixed_physical_strides {
                    dispatch::refill_contiguous_strides(
                        value.strides.get_or_insert_default(),
                        physical_shape,
                    )?;
                    let stable_shape = value.fixed_stride_shape.get_or_insert_default();
                    stable_shape.clear();
                    stable_shape.extend_from_slice(physical_shape);
                } else {
                    value.strides = None;
                    value.fixed_stride_shape = None;
                }
                value.ptr = ptr as usize;
                value.len = len;
                value.alignment = alignment;
                value.device = device;
            }
        }
        // If this run mixes logical-exposing and capacity-exposing device input
        // bindings that share a non-batch symbolic dimension (e.g., an input-only
        // binding and an output-aliasing binding sharing `past_tokens`), align the
        // capacity-exposing peers to their logical shape so `bind_symbols` does
        // not fail with `SymbolConflict`.
        if !plan_capacity
            && bindings
                .iter()
                .any(|b| b.binds_input() && b.exposes_logical_input_shape())
            && bindings
                .iter()
                .any(|b| b.binds_input() && !b.exposes_logical_input_shape())
        {
            let mut logical_symbols = std::collections::HashSet::new();
            for binding in bindings.iter() {
                if !binding.binds_input() || !binding.exposes_logical_input_shape() {
                    continue;
                }
                if let Some(&vid) = self.input_index.get(binding.input_name())
                    && let Some(Some(shape)) = self.value_shapes.get(&vid)
                {
                    for dim in shape.iter().skip(1) {
                        if let Dim::Symbolic(sym) = dim {
                            logical_symbols.insert(*sym);
                        }
                    }
                }
            }
            if !logical_symbols.is_empty() {
                for binding in bindings.iter() {
                    if !binding.binds_input() || binding.exposes_logical_input_shape() {
                        continue;
                    }
                    if let Some(&vid) = self.input_index.get(binding.input_name())
                        && !self
                            .input_binding_shape_policies
                            .get(&vid)
                            .is_some_and(|p| p.requires_physical_capacity)
                        && let Some(Some(shape)) = self.value_shapes.get(&vid)
                        && shape.iter().skip(1).any(|dim| {
                            matches!(dim, Dim::Symbolic(sym) if logical_symbols.contains(sym))
                        })
                        && let Some(value) = external.inputs.get_mut(&vid)
                    {
                        value.shape.clear();
                        value.shape.extend_from_slice(binding.logical_shape());
                    }
                }
            }
        }
        external.device_bindings = bindings;
        Ok(external)
    }
}

#[cfg(test)]
mod planned_workspace_node_tests {
    use super::*;
    use onnx_runtime_ir::{Node, NodeId};

    #[test]
    fn preparation_follows_selected_cpu_implementation_instead_of_op_names() {
        use onnx_runtime_ep_api::WorkspacePlanning;
        let mut cpu = CpuExecutionProvider::new().unwrap();
        cpu.initialize(&onnx_runtime_ep_api::EpConfig::default())
            .unwrap();
        for (domain, op_type, expected) in [
            ("", "Gemm", WorkspacePlanning::Metadata),
            ("ai.onnx", "Gemm", WorkspacePlanning::Metadata),
            (
                onnx_runtime_ir::RUNTIME_DOMAIN,
                "BlockQuantizedMatMul",
                WorkspacePlanning::Metadata,
            ),
            ("", "Add", WorkspacePlanning::None),
            ("", "If", WorkspacePlanning::None),
        ] {
            let mut graph = Graph::new();
            graph.set_opset_import(domain, 24);
            let mut node = Node::new(NodeId(0), op_type, Vec::new(), Vec::new());
            node.set_domain(domain);
            if op_type == "Add" {
                let a = graph.create_named_value(
                    "a",
                    DataType::Float32,
                    onnx_runtime_ir::static_shape([2, 2]),
                );
                let b = graph.create_named_value(
                    "b",
                    DataType::Float32,
                    onnx_runtime_ir::static_shape([2, 2]),
                );
                node.set_inputs(vec![Some(a), Some(b)]);
            }
            // Test registry declarations directly: capability may additionally
            // reject deliberately absent operand shapes/attributes.
            let registry = onnx_runtime_ep_cpu::kernels::build_cpu_registry().unwrap();
            assert_eq!(
                registry
                    .workspace_planning(op_type, domain, 24)
                    .unwrap_or(WorkspacePlanning::None),
                expected
            );
            if expected == WorkspacePlanning::None {
                assert_eq!(
                    workspace_planning_for_node(&cpu, &graph, &node, false, &graph),
                    expected
                );
            }
        }
    }

    #[test]
    fn same_lifetime_gemm_requirements_merge_as_one_peak_not_a_sum() {
        let requirement = WorkspaceRequirement {
            capacity: onnx_runtime_ep_api::CapacityRange::exact(32 * 1024 * 1024),
            alignment: 256,
            lifetime: WorkspaceLifetime::SessionPersistent,
        };
        let mut peak = WorkspaceRequirement::NONE;
        for _ in 0..4 {
            merge_workspace_peak(&mut peak, requirement);
        }
        assert_eq!(peak.capacity.minimum(), requirement.capacity.minimum());
    }
}

fn workspace_output_metadata(
    graph: &Graph,
    node: &Node,
    symbols: &impl WorkspaceSymbolBindings,
    external: Option<&ExternalBindings<'_>>,
) -> SmallVec<[OutputMetadata<'static>; 8]> {
    node.outputs()
        .iter()
        .enumerate()
        .map(|(index, slot)| {
            let Some(value) = slot else {
                return OutputMetadata::Absent;
            };
            let spec = graph.value(*value);
            match spec
                .tensor_shape()
                .and_then(|shape| symbols.resolve_shape(shape))
            {
                None => match external.and_then(|external| external.outputs.get(value)) {
                    // An exact binding fixes every valid output view. A logical
                    // prefix binding only fixes storage, so it cannot invent the
                    // still-unknown extent that the kernel will actually receive.
                    Some(bound) if !bound.accepts_subshape => OutputMetadata::Tensor {
                        dtype: bound.dtype,
                        shape: std::borrow::Cow::Owned(bound.shape.clone()),
                    },
                    _ => OutputMetadata::Unresolved {
                        dtype: spec.dtype(),
                    },
                },
                Some(shape) => {
                    let shape = external
                        .and_then(|external| {
                            super::dispatch::bound_kernel_output_shape(
                                node, index, *value, &shape, external,
                            )
                        })
                        .map_or(shape, <[usize]>::to_vec);
                    OutputMetadata::Tensor {
                        dtype: spec.dtype(),
                        shape: std::borrow::Cow::Owned(shape),
                    }
                }
            }
        })
        .collect()
}

#[cfg(test)]
mod output_workspace_metadata_tests {
    use super::*;
    use onnx_runtime_ir::static_shape;

    #[test]
    fn unknown_rank_exact_binding_and_logical_prefix_are_distinct() {
        let mut graph = Graph::new();
        let scalar = graph.create_value(DataType::Float32, static_shape([]));
        let unknown = graph.create_value(DataType::Float32, static_shape([]));
        graph.mark_value_shape_unknown(unknown);
        let mut node = Node::new(NodeId(0), "Probe", vec![], vec![scalar, unknown]);
        node.set_outputs(vec![Some(scalar), None, Some(unknown)]);
        let mut external = ExternalBindings::default();
        let facts = workspace_output_metadata(&graph, &node, &HashMap::new(), Some(&external));
        assert_eq!(
            facts.as_slice(),
            &[
                OutputMetadata::tensor(DataType::Float32, &[]),
                OutputMetadata::Absent,
                OutputMetadata::Unresolved {
                    dtype: DataType::Float32
                }
            ]
        );
        external.outputs.insert(
            unknown,
            ExternalValue {
                backing_source: None,
                dtype: DataType::Float32,
                shape: vec![3],
                accepts_subshape: false,
                strides: None,
                fixed_stride_shape: None,
                ptr: 0x1000,
                len: 12,
                alignment: 8,
                device: onnx_runtime_ir::DeviceId::cpu(),
            },
        );
        assert_eq!(
            workspace_output_metadata(&graph, &node, &HashMap::new(), Some(&external))[2],
            OutputMetadata::tensor(DataType::Float32, &[3])
        );
        external.outputs.get_mut(&unknown).unwrap().accepts_subshape = true;
        external
            .outputs
            .get_mut(&unknown)
            .unwrap()
            .fixed_stride_shape = Some(vec![3]);
        assert!(
            matches!(
                workspace_output_metadata(&graph, &node, &HashMap::new(), Some(&external))[2],
                OutputMetadata::Unresolved { .. }
            ),
            "storage bounds cannot invent the unknown logical view"
        );
    }
}

#[cfg(test)]
mod binding_capacity_shape_tests {
    use super::*;
    #[test]
    fn logical_exposure_preserves_static_axes_without_losing_symbolic_capacity() {
        let decl = [Dim::Symbolic(SymbolId(0)), Dim::Static(4)];
        let mut shape = Vec::new();
        refill_binding_capacity_shape("X", Some(&decl), &[3, 8], &[1, 4], true, &mut shape)
            .unwrap();
        assert_eq!(shape, [3, 4]);
        refill_binding_capacity_shape("X", Some(&decl), &[3, 8], &[1, 4], false, &mut shape)
            .unwrap();
        assert_eq!(shape, [3, 8]);
        refill_binding_capacity_shape("X", None, &[3, 8], &[1, 4], true, &mut shape).unwrap();
        assert_eq!(shape, [3, 8]);
        let symbolic = [Dim::Symbolic(SymbolId(0)), Dim::Symbolic(SymbolId(1))];
        refill_binding_capacity_shape("X", Some(&symbolic), &[3, 8], &[1, 4], true, &mut shape)
            .unwrap();
        assert_eq!(shape, [3, 8]);
        refill_binding_capacity_shape("X", Some(&decl), &[24], &[12], true, &mut shape).unwrap();
        assert_eq!(shape, [24]); // normal rank validation still owns rank mismatch
    }
    #[test]
    fn static_logical_and_capacity_mismatches_name_the_binding_axis_and_extents() {
        let decl = [Dim::Symbolic(SymbolId(0)), Dim::Static(4)];
        for (physical, logical) in [([3, 8], [1, 3]), ([3, 3], [1, 4])] {
            let text = refill_binding_capacity_shape(
                "X",
                Some(&decl),
                &physical,
                &logical,
                true,
                &mut Vec::new(),
            )
            .unwrap_err()
            .to_string();
            for detail in [
                "X",
                "axis 1",
                "extent 4",
                "logical",
                "physical",
                "model-compatible",
            ] {
                assert!(text.contains(detail), "{text}");
            }
        }
    }
}

#[cfg(test)]
mod workspace_symbol_dependency_tests {
    use super::*;
    use onnx_runtime_ir::static_shape;

    fn executor() -> Executor {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let input = graph.create_named_value("input", DataType::Float32, static_shape([1]));
        let output = graph.create_named_value("output", DataType::Float32, static_shape([1]));
        graph.add_input(input);
        graph.add_output(output);
        graph.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![Some(input)],
            vec![output],
        ));
        Executor::build(
            graph,
            Arc::new(WeightStore::new()),
            auto_detect_cpu_ep().unwrap(),
            None,
            None,
            &Default::default(),
        )
        .unwrap()
    }

    #[test]
    fn shape_expression_reads_follow_the_resolver_and_watch_missing_bindings() {
        let mut exec = executor();
        let rows = exec.graph.create_symbol(None);
        let unknown = exec.graph.create_symbol(None);
        let unrelated = exec.graph.create_symbol(None);
        let data =
            exec.graph
                .create_named_value("data", DataType::Float32, vec![Dim::Symbolic(rows)]);
        let ends = exec
            .graph
            .create_named_value("ends", DataType::Int64, static_shape([1]));
        exec.graph
            .insert_node(Node::new(NodeId(1), "Shape", vec![Some(data)], vec![ends]));
        let starts = exec
            .graph
            .create_named_value("starts", DataType::Int64, static_shape([1]));
        let mut constant = Node::new(NodeId(2), "Constant", vec![], vec![starts]);
        constant
            .attributes
            .insert("value_ints".into(), Attribute::Ints(vec![0]));
        exec.graph.insert_node(constant);
        let sliced = exec.graph.create_named_value(
            "sliced",
            DataType::Float32,
            vec![Dim::Symbolic(unknown)],
        );
        exec.graph.insert_node(Node::new(
            NodeId(3),
            "Slice",
            vec![Some(data), Some(starts), Some(ends)],
            vec![sliced],
        ));
        for value in [data, sliced] {
            exec.value_shapes
                .insert(value, exec.graph.value(value).tensor_shape().cloned());
        }
        for count in [8, 5] {
            let values = HashMap::from([(rows, count), (unrelated, 1024)]);
            let reads = std::cell::RefCell::new(WorkspaceDependencyRecorder::default());
            let symbols = RecordedWorkspaceSymbols::new(
                &values,
                &reads,
                WorkspaceSiteRegistration::Root {
                    plan_index: 0,
                    node: NodeId(0),
                },
            );
            assert_eq!(
                exec.exact_runtime_value_shape(sliced, &symbols, 0),
                Some(vec![count])
            );
            assert_eq!(
                reads.borrow().bindings(),
                HashMap::from([(unknown, None), (rows, Some(count))])
            );
        }
        let values = HashMap::from([(rows, 5), (unknown, 9)]);
        let reads = std::cell::RefCell::new(WorkspaceDependencyRecorder::default());
        let symbols = RecordedWorkspaceSymbols::new(
            &values,
            &reads,
            WorkspaceSiteRegistration::Root {
                plan_index: 0,
                node: NodeId(0),
            },
        );
        assert_eq!(
            exec.exact_runtime_value_shape(sliced, &symbols, 0),
            Some(vec![9])
        );
        assert_eq!(
            reads.borrow().bindings(),
            HashMap::from([(unknown, Some(9))])
        );
    }

    #[test]
    fn bounded_kv_fallback_watches_every_participant_but_exact_shapes_do_not() {
        let mut exec = executor();
        let axis = exec.graph.create_symbol(None);
        let first = exec.graph.create_symbol(None);
        let second = exec.graph.create_symbol(None);
        exec.capture_growing_symbols.extend([axis, first, second]);
        let input =
            exec.graph
                .create_named_value("bounded", DataType::Float32, vec![Dim::Symbolic(axis)]);
        exec.value_shapes
            .insert(input, exec.graph.value(input).tensor_shape().cloned());
        let node = Node::new(NodeId(10), "Identity", vec![Some(input)], vec![]);
        for capacity in [128, 192] {
            let values = HashMap::from([(first, 64), (second, capacity)]);
            let reads = std::cell::RefCell::new(WorkspaceDependencyRecorder::default());
            let symbols = RecordedWorkspaceSymbols::new(
                &values,
                &reads,
                WorkspaceSiteRegistration::Root {
                    plan_index: 0,
                    node: NodeId(0),
                },
            );
            assert!(
                matches!(exec.resolve_workspace_input_shape(input, &symbols, node.id(), &node, 0, WorkspaceCollectionPolicy::ReservationBounds).unwrap(), PlannedInputShape::Bounded { dims, .. } if dims == [capacity])
            );
            assert_eq!(
                reads.borrow().bindings(),
                HashMap::from([(axis, None), (first, Some(64)), (second, Some(capacity))])
            );
        }
        let values = HashMap::from([(axis, 7), (first, 64), (second, 192)]);
        let reads = std::cell::RefCell::new(WorkspaceDependencyRecorder::default());
        let symbols = RecordedWorkspaceSymbols::new(
            &values,
            &reads,
            WorkspaceSiteRegistration::Root {
                plan_index: 0,
                node: NodeId(0),
            },
        );
        assert_eq!(
            exec.resolve_workspace_input_shape(
                input,
                &symbols,
                node.id(),
                &node,
                0,
                WorkspaceCollectionPolicy::ReservationBounds
            )
            .unwrap(),
            PlannedInputShape::Exact(vec![7])
        );
        assert_eq!(reads.borrow().bindings(), HashMap::from([(axis, Some(7))]));
    }

    #[test]
    fn unresolved_output_symbols_are_dependencies_even_without_formal_inputs() {
        let mut graph = Graph::new();
        let axis = graph.create_symbol(None);
        let output =
            graph.create_named_value("output", DataType::Float32, vec![Dim::Symbolic(axis)]);
        let node = Node::new(NodeId(0), "Identity", vec![], vec![output]);
        for extent in [None, Some(3)] {
            let values = extent
                .map(|n| HashMap::from([(axis, n)]))
                .unwrap_or_default();
            let reads = std::cell::RefCell::new(WorkspaceDependencyRecorder::default());
            let symbols = RecordedWorkspaceSymbols::new(
                &values,
                &reads,
                WorkspaceSiteRegistration::Root {
                    plan_index: 0,
                    node: NodeId(0),
                },
            );
            let metadata = workspace_output_metadata(&graph, &node, &symbols, None);
            assert_eq!(reads.borrow().bindings(), HashMap::from([(axis, extent)]));
            match extent {
                None => assert!(matches!(metadata[0], OutputMetadata::Unresolved { .. })),
                Some(n) => assert!(
                    matches!(&metadata[0], OutputMetadata::Tensor { shape, .. } if shape.as_ref() == [n])
                ),
            }
        }
    }
}
