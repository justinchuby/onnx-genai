// Copyright (c) Microsoft Corporation. Licensed under the MIT License.
//! Value-oriented modeling, with task-only named ports and source parameters.
use crate::{MobiusError, Result, component::TensorBinding};
use onnx_runtime_ir::{
    AI_ONNX_DOMAIN, Attribute, DataType, Dim, Graph, Node, NodeId, Shape, SymbolConstraints,
    TensorData, ValueId, WeightRef,
};
use onnx_runtime_shape_inference::{
    DimExpr, InferenceRegistry, MergePolicy, NodeIo, ShapeData, SymbolInterner, TypeInfo,
};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    hash::{Hash, Hasher},
    sync::Arc,
};

fn invalid(detail: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("model graph construction: {detail}"))
}
const ONNX_OPSET: u64 = 29;
const INFERENCE_FLOOR: u32 = 0x8000_0000;
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub max_nodes: usize,
    pub max_inline_bytes: usize,
}
/// A graph-owned SSA edge. Identity cannot be forged or silently mixed across graphs.
#[derive(Clone, Debug)]
pub struct Value {
    origin: Arc<()>,
    id: ValueId,
}
impl PartialEq for Value {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id && Arc::ptr_eq(&self.origin, &other.origin)
    }
}
impl Eq for Value {}
/// Graph-independent original-source descriptor. Realize once per graph, not once per module call.
#[derive(Clone, Debug)]
pub struct Parameter(Arc<TensorBinding>);
impl Parameter {
    pub fn new(binding: TensorBinding) -> Self {
        Self(Arc::new(binding))
    }
    pub fn binding(&self) -> &TensorBinding {
        &self.0
    }
    /// Unpacked storage has no decoding transform: its logical dimensions must
    /// be the actual source dimensions. Packed formats intentionally differ.
    pub(crate) fn validate_geometry(&self) -> Result<()> {
        let binding = self.binding();
        if binding.packed_format.is_none() && binding.storage_shape != binding.logical_shape {
            return Err(invalid(format!(
                "unpacked parameter {:?} declares storage shape {:?} but logical shape {:?}; use the actual source dimensions or declare its real packed decoding format",
                binding.name, binding.storage_shape, binding.logical_shape
            )));
        }
        Ok(())
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Operator<'a> {
    pub domain: &'a str,
    pub name: &'a str,
    pub version: u64,
    pub outputs: usize,
}
impl<'a> Operator<'a> {
    pub fn onnx(name: &'a str) -> Self {
        Self {
            domain: "",
            name,
            version: ONNX_OPSET,
            outputs: 1,
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub enum Input<'a> {
    Value(&'a Value),
    Missing,
    I64(i64),
    F32(f32),
    Bool(bool),
    Ints(&'a [i64]),
    Tensor(&'a TensorData),
}
impl<'a> From<&'a Value> for Input<'a> {
    fn from(v: &'a Value) -> Self {
        Self::Value(v)
    }
}
impl From<i64> for Input<'_> {
    fn from(v: i64) -> Self {
        Self::I64(v)
    }
}
impl From<f32> for Input<'_> {
    fn from(v: f32) -> Self {
        Self::F32(v)
    }
}
/// Rust structs naturally compose modules; no reflection or string-based wiring.
pub trait Module {
    type Inputs;
    type Outputs;
    fn forward(&self, op: &mut OpBuilder<'_>, inputs: Self::Inputs) -> Result<Self::Outputs>;
}

pub struct GraphBuilder {
    graph: Graph,
    origin: Arc<()>,
    registry: InferenceRegistry,
    limits: Limits,
    facts: HashMap<ValueId, NodeIo>,
    parameters: BTreeMap<String, (TensorBinding, ValueId)>,
    constants: HashMap<u64, Vec<ValueId>>,
    memo_pairs: HashMap<(ValueId, Vec<u8>), (ValueId, ValueId)>,
    names: HashSet<String>,
    scope: Vec<String>,
    scope_counts: HashMap<String, usize>,
    node_names: HashSet<String>,
    dead_reshape_candidates: Vec<NodeId>,
    serial: usize,
    inline_bytes: usize,
    next_symbol: u32,
}
impl GraphBuilder {
    pub fn new(limits: Limits) -> Self {
        Self::with_registry(limits, InferenceRegistry::native_runtime_registry())
    }
    pub fn with_registry(limits: Limits, registry: InferenceRegistry) -> Self {
        let mut graph = Graph::new();
        graph.ir_version = Some(11);
        graph.set_opset_import(String::new(), ONNX_OPSET);
        Self {
            graph,
            origin: Arc::new(()),
            registry,
            limits,
            facts: HashMap::new(),
            parameters: BTreeMap::new(),
            constants: HashMap::new(),
            memo_pairs: HashMap::new(),
            names: HashSet::new(),
            scope: Vec::new(),
            scope_counts: HashMap::new(),
            node_names: HashSet::new(),
            dead_reshape_candidates: Vec::new(),
            serial: 0,
            inline_bytes: 0,
            next_symbol: INFERENCE_FLOOR,
        }
    }
    /// Set the logical ONNX graph name (`GraphProto.name`), e.g. the model identifier.
    pub fn set_name(&mut self, name: impl Into<String>) {
        self.graph.name = name.into();
    }
    /// Attach model-level metadata entries (`ModelProto.metadata_props`).
    pub fn set_model_metadata_props(&mut self, props: Vec<(String, String)>) {
        self.graph.model_metadata_props = props
            .into_iter()
            .map(|(key, value)| onnx_runtime_ir::onnx::StringStringEntryProto { key, value })
            .collect::<Vec<_>>()
            .into();
    }
    /// Intern a named dimension in this graph's canonical IR namespace.
    /// Returned Dim/SymbolId values are local IR facts, not graph-owned Value
    /// handles: remap another graph's named dimensions through this method.
    pub fn symbol(&mut self, name: &str) -> Result<Dim> {
        if name.is_empty() {
            return Err(invalid("symbol name must not be empty"));
        }
        if self.graph.symbol_constraints.len() >= INFERENCE_FLOOR as usize {
            return Err(invalid("too many declared symbols; reduce graph expansion"));
        }
        Ok(Dim::Symbolic(self.graph.intern_symbol(name)))
    }
    fn check(&self, value: &Value) -> Result<ValueId> {
        if !Arc::ptr_eq(&self.origin, &value.origin) || self.graph.try_value(value.id).is_none() {
            return Err(invalid(
                "value belongs to a different graph; realize the module parameters in this task graph and pass its own inputs",
            ));
        }
        Ok(value.id)
    }
    fn handle(&self, id: ValueId) -> Value {
        Value {
            origin: self.origin.clone(),
            id,
        }
    }
    fn vacant(&self, name: &str) -> Result<()> {
        if name.is_empty() || self.names.contains(name) {
            return Err(invalid(format!(
                "port/source name {name:?} is empty or already defined; use one unique task ABI name"
            )));
        }
        Ok(())
    }
    fn typed_source(&mut self, name: &str, dtype: DataType, shape: Shape) -> Result<Value> {
        self.vacant(name)?;
        if dtype == DataType::Undefined {
            return Err(invalid(format!(
                "source {name:?} needs its actual element type"
            )));
        }
        for dim in &shape {
            match dim {
                Dim::Static(n) if i64::try_from(*n).is_err() => {
                    return Err(invalid(format!(
                        "source {name:?} dimension {n} exceeds int64"
                    )));
                }
                Dim::Symbolic(id) if !self.graph.symbol_constraints.contains_key(id) => {
                    return Err(invalid(format!(
                        "source {name:?} uses an undeclared local IR symbol; obtain or remap its named dimension through this GraphBuilder"
                    )));
                }
                _ => {}
            }
        }
        let facts = NodeIo::typed(TypeInfo::new(
            dtype,
            shape.iter().copied().map(DimExpr::from).collect(),
        ));
        let id = self.graph.create_named_value(name, dtype, shape);
        self.names.insert(name.into());
        self.facts.insert(id, facts);
        Ok(self.handle(id))
    }
    /// Declare task IO using canonical Shape facts in this graph's local
    /// symbol namespace. Numeric SymbolIds from other graphs are not portable.
    pub fn input(&mut self, name: &str, dtype: DataType, shape: Shape) -> Result<Value> {
        let v = self.typed_source(name, dtype, shape)?;
        self.graph.add_input(v.id);
        Ok(v)
    }
    pub fn output(&mut self, name: &str, value: &Value) -> Result<()> {
        let id = self.check(value)?;
        self.vacant(name)?;
        // A produced SSA edge can become the task port directly: names do not
        // participate in wiring. Preserve source keys/input ports and allocate
        // an alias edge only when a value already has another public ABI name.
        let rename = self.graph.value(id).producer().is_some()
            && !self.graph.inputs().contains(&id)
            && !self.graph.initializers().contains_key(&id)
            && !self.graph.outputs().contains(&id);
        let out = if rename {
            id
        } else {
            let input = self.handle(id);
            self.ops().unary("Identity", &input)?.id
        };
        if let Some(previous) = self.graph.value(out).name.as_ref() {
            self.names.remove(previous);
        }
        self.names.insert(name.into());
        self.graph.value_mut(out).set_name(Some(name.into()));
        self.graph.add_output(out);
        Ok(())
    }
    pub fn ops(&mut self) -> OpBuilder<'_> {
        OpBuilder { builder: self }
    }
    fn auto_value(&mut self) -> ValueId {
        let name = loop {
            let name = format!("_mobius_v{}", self.serial);
            self.serial += 1;
            if !self.names.contains(&name) {
                break name;
            }
        };
        self.names.insert(name.clone());
        let id = self
            .graph
            .create_named_value(name, DataType::Undefined, vec![]);
        self.graph.mark_value_type_unknown(id);
        self.graph.mark_value_shape_unknown(id);
        id
    }
    fn register_interner(&mut self, interner: &SymbolInterner) {
        for &id in interner.fresh_symbols() {
            self.graph
                .symbol_constraints
                .entry(id)
                .or_insert_with(|| SymbolConstraints::new(id, None));
        }
        self.graph
            .symbol_unifications
            .extend_from_slice(interner.unifications());
        self.graph
            .symbol_derivations
            .extend_from_slice(interner.derivations());
        self.graph
            .symbol_opaque
            .extend_from_slice(interner.opaque());
    }
    fn prune_dead_reshapes(&mut self) {
        let mut candidates = std::mem::take(&mut self.dead_reshape_candidates);
        loop {
            let mut removed_any = false;
            candidates.retain(|&node_id| {
                let Some(node) = self.graph.try_node(node_id) else {
                    return false;
                };
                if !node.domain().is_empty() || node.op_type != "Reshape" {
                    return false;
                }
                let outputs: Vec<(ValueId, Option<String>)> = node
                    .output_values()
                    .map(|vid| (vid, self.graph.value(vid).name.clone()))
                    .collect();
                let is_dead = outputs.iter().all(|(vid, _)| {
                    self.graph.consumers(*vid).is_empty() && !self.graph.outputs().contains(vid)
                });
                if !is_dead {
                    return true;
                }
                self.graph.remove_node(node_id);
                for (vid, name) in outputs {
                    if self.graph.try_value(vid).is_none() {
                        self.facts.remove(&vid);
                        if let Some(name) = name {
                            self.names.remove(&name);
                        }
                    }
                }
                removed_any = true;
                false
            });
            if !removed_any || candidates.is_empty() {
                break;
            }
        }
    }
    pub fn finish(mut self) -> Result<Graph> {
        if self.graph.outputs().is_empty() {
            return Err(invalid(
                "task has no output ports; bind the actual outputs before finish",
            ));
        }
        self.prune_dead_reshapes();
        let mut interner = SymbolInterner::new(self.next_symbol);
        let mut ids = self.facts.keys().copied().collect::<Vec<_>>();
        ids.sort_unstable();
        for id in ids {
            let facts = &self.facts[&id];
            if let Some(ty) = &facts.type_info {
                let shape = ty.shape.iter().map(|d| interner.lower(d)).collect();
                self.graph.value_mut(id).set_tensor_facts(ty.dtype, shape);
            } else if let Some(onnx_runtime_shape_inference::ValueType::Tensor(t)) =
                &facts.value_type
            {
                self.graph.value_mut(id).set_dtype(t.dtype);
                self.graph.mark_value_type_known(id);
                if let Some(shape) = &t.shape {
                    let shape = shape.iter().map(|d| interner.lower(d)).collect();
                    self.graph.value_mut(id).set_tensor_facts(t.dtype, shape);
                }
            }
        }
        if interner
            .fresh_symbols()
            .windows(2)
            .any(|pair| pair[0].0 >= pair[1].0)
            || interner
                .fresh_symbols()
                .last()
                .is_some_and(|id| id.0 == u32::MAX)
        {
            return Err(invalid(
                "inference symbol space exhausted while lowering graph facts; reduce graph expansion",
            ));
        }
        self.register_interner(&interner);
        self.graph.inference_symbol_floor = Some(INFERENCE_FLOOR);
        self.graph.validate().map_err(|e| {
            invalid(format!(
                "constructed graph is invalid: {e:?}; correct the task ports or operator contracts"
            ))
        })?;
        Ok(self.graph)
    }
}

pub struct OpBuilder<'a> {
    builder: &'a mut GraphBuilder,
}
impl OpBuilder<'_> {
    /// Look up or emit a pure, deterministic pair of graph values anchored on
    /// `input` and keyed by `key` (which must encode every additional parameter
    /// that affects the computed outputs).
    pub(crate) fn memo_pair<F>(
        &mut self,
        input: &Value,
        key: Vec<u8>,
        build: F,
    ) -> Result<(Value, Value)>
    where
        F: FnOnce(&mut OpBuilder<'_>) -> Result<(Value, Value)>,
    {
        let input_id = self.builder.check(input)?;
        if let Some(&(a, b)) = self.builder.memo_pairs.get(&(input_id, key.clone())) {
            return Ok((self.builder.handle(a), self.builder.handle(b)));
        }
        let (va, vb) = build(self)?;
        let a = self.builder.check(&va)?;
        let b = self.builder.check(&vb)?;
        self.builder.memo_pairs.insert((input_id, key), (a, b));
        Ok((va, vb))
    }
}
struct Constant {
    tensor: TensorData,
    hash: u64,
    facts: NodeIo,
}
fn literal(input: Input<'_>, limit: usize) -> Result<Option<Constant>> {
    let (dtype, dims, bytes) = match input {
        Input::Value(_) | Input::Missing => return Ok(None),
        Input::I64(v) => (DataType::Int64, vec![], v.to_le_bytes().to_vec()),
        Input::F32(v) => (DataType::Float32, vec![], v.to_le_bytes().to_vec()),
        Input::Bool(v) => (DataType::Bool, vec![], vec![u8::from(v)]),
        Input::Ints(v) => {
            if v.len() > limit / 8 {
                return Err(invalid(
                    "shape literal exceeds inline byte limit; reduce construction size or increase that limit",
                ));
            }
            (
                DataType::Int64,
                vec![v.len()],
                v.iter().flat_map(|n| n.to_le_bytes()).collect(),
            )
        }
        Input::Tensor(t) => {
            if t.data.len() > limit {
                return Err(invalid(
                    "numeric constant exceeds inline byte limit; use a keyed Parameter for weights",
                ));
            }
            (t.dtype, t.dims.clone(), t.data.to_vec())
        }
    };
    let bits = dtype.bit_size();
    if bits == 0 {
        return Err(invalid(format!(
            "inline constant dtype {dtype:?} has no fixed-width representation; use a declared supported tensor"
        )));
    }
    let expected = dims
        .iter()
        .try_fold(1usize, |n, d| n.checked_mul(*d))
        .and_then(|n| n.checked_mul(bits))
        .and_then(|n| n.checked_add(7))
        .map(|n| n / 8);
    if expected != Some(bytes.len()) || dims.iter().any(|&d| i64::try_from(d).is_err()) {
        return Err(invalid(format!(
            "inline {dtype:?} constant dimensions {dims:?} do not match {} payload bytes",
            bytes.len()
        )));
    }
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    dtype.hash(&mut hasher);
    dims.hash(&mut hasher);
    bytes.hash(&mut hasher);
    let facts = NodeIo {
        type_info: Some(TypeInfo::new(
            dtype,
            dims.iter()
                .map(|&d| DimExpr::from(Dim::Static(d)))
                .collect(),
        )),
        shape_data: ShapeData::from_tensor(dtype, &dims, &bytes),
        value_type: None,
    };
    Ok(Some(Constant {
        tensor: TensorData::from_raw(dtype, dims, bytes),
        hash: hasher.finish(),
        facts,
    }))
}
fn equal(a: &TensorData, b: &TensorData) -> bool {
    a.dtype == b.dtype && a.dims == b.dims && a.data == b.data
}
impl OpBuilder<'_> {
    /// Fail closed before allocating large inline constant buffers that would
    /// exceed the configured `Limits::max_inline_bytes` ceiling.
    pub fn check_inline_budget(&self, needed_bytes: usize) -> Result<()> {
        if self
            .builder
            .inline_bytes
            .checked_add(needed_bytes)
            .is_none_or(|n| n > self.builder.limits.max_inline_bytes)
        {
            return Err(invalid(
                "planned inline constant allocation exceeds max_inline_bytes; reduce graph constants or increase the coarse limit",
            ));
        }
        Ok(())
    }
    /// Execute `f` with `segment` pushed onto the hierarchical node name scope
    /// (e.g., `/model/layers.0/self_attn/q_proj/Gemm`). Always pops on return.
    pub fn with_scope<T>(
        &mut self,
        segment: impl Into<String>,
        f: impl FnOnce(&mut OpBuilder<'_>) -> Result<T>,
    ) -> Result<T> {
        let segment = segment.into();
        let trimmed = segment.trim_matches('/');
        if trimmed.is_empty() {
            return f(self);
        }
        self.builder.scope.push(trimmed.to_owned());
        let result = f(self);
        self.builder.scope.pop();
        result
    }
    fn next_node_name(&mut self, op_type: &str) -> String {
        let base = if self.builder.scope.is_empty() {
            format!("/{op_type}")
        } else {
            format!("/{}/{op_type}", self.builder.scope.join("/"))
        };
        let count = self.builder.scope_counts.entry(base.clone()).or_insert(0);
        loop {
            let ordinal = *count;
            *count += 1;
            let candidate = if ordinal == 0 {
                base.clone()
            } else {
                format!("{base}_{ordinal}")
            };
            if self.builder.node_names.insert(candidate.clone()) {
                return candidate;
            }
        }
    }
    fn is_integer_shape_dtype(dtype: DataType) -> bool {
        dtype == DataType::Int64
    }
    /// Extract a rank-1 integer target shape vector from a `Reshape` shape operand
    /// when statically or symbolically known via `ShapeData`.
    fn reshape_target_elems(&self, shape_input: Input<'_>) -> Option<Vec<DimExpr>> {
        match shape_input {
            Input::Ints(dims) => Some(dims.iter().map(|&d| DimExpr::constant(d)).collect()),
            Input::Value(sv) => self
                .builder
                .facts
                .get(&sv.id)
                .filter(|f| {
                    f.type_info
                        .as_ref()
                        .is_some_and(|ty| Self::is_integer_shape_dtype(ty.dtype))
                })
                .and_then(|f| f.shape_data.as_ref())
                .filter(|sd| sd.dims.len() == 1 && sd.float_elems.is_none())
                .map(|sd| sd.elems.clone()),
            Input::Tensor(t) if Self::is_integer_shape_dtype(t.dtype) => {
                let expected_bytes = t
                    .dims
                    .iter()
                    .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                    .and_then(|elems| t.dtype.checked_storage_bytes(elems));
                if expected_bytes != Some(t.data.len()) {
                    return None;
                }
                ShapeData::from_tensor(t.dtype, &t.dims, &t.data)
                    .filter(|sd| sd.dims.len() == 1 && sd.float_elems.is_none())
                    .map(|sd| sd.elems)
            }
            _ => None,
        }
    }
    /// Returns true when reshaping `src_id` to `target` with `allowzero` is
    /// provably an identity transform under ONNX `Reshape` semantics.
    fn is_noop_reshape(&self, src_id: ValueId, target: &[DimExpr], allowzero: bool) -> bool {
        let Some(src_shape) = self
            .builder
            .facts
            .get(&src_id)
            .and_then(|f| f.type_info.as_ref())
            .map(|ty| ty.shape.as_slice())
        else {
            return false;
        };
        if src_shape.len() != target.len() {
            return false;
        }
        let mut neg_one_idx = None;
        for (idx, (src_dim, tgt_dim)) in src_shape.iter().zip(target.iter()).enumerate() {
            if tgt_dim == src_dim {
                continue;
            }
            if !allowzero && tgt_dim.as_const() == Some(0) {
                continue;
            }
            if tgt_dim.as_const() == Some(-1) {
                if neg_one_idx.is_some() {
                    return false;
                }
                neg_one_idx = Some(idx);
                continue;
            }
            return false;
        }
        if let Some(neg_idx) = neg_one_idx {
            // `-1` resolves uniquely to `src_shape[neg_idx]` without dividing by
            // zero only when every other dimension is provably strictly positive.
            for (idx, dim) in src_shape.iter().enumerate() {
                if idx != neg_idx && !dim.as_const().is_some_and(|c| c > 0) {
                    return false;
                }
            }
        }
        true
    }
    /// Returns true when an existing `Reshape` node is provably valid for every
    /// runtime shape admitted by its upstream input, so bypassing it cannot
    /// suppress a runtime shape-mismatch error.
    fn is_provably_valid_reshape(
        &self,
        prev_node_id: NodeId,
        upstream_id: ValueId,
        data_id: ValueId,
    ) -> bool {
        let Some(upstream_shape) = self
            .builder
            .facts
            .get(&upstream_id)
            .and_then(|f| f.type_info.as_ref())
            .map(|ty| ty.shape.as_slice())
        else {
            return false;
        };
        let Some(data_shape) = self
            .builder
            .facts
            .get(&data_id)
            .and_then(|f| f.type_info.as_ref())
            .map(|ty| ty.shape.as_slice())
        else {
            return false;
        };
        // Require the first reshape's target shape operand to be statically
        // tracked as known DimExpr elements (not an opaque runtime tensor).
        let prev_node = self.builder.graph.node(prev_node_id);
        let Some(Some(prev_shape_id)) = prev_node.inputs().get(1).copied() else {
            return false;
        };
        let Some(prev_target_elems) = self
            .builder
            .facts
            .get(&prev_shape_id)
            .filter(|f| {
                f.type_info
                    .as_ref()
                    .is_some_and(|ty| Self::is_integer_shape_dtype(ty.dtype))
            })
            .and_then(|f| f.shape_data.as_ref())
            .filter(|sd| sd.dims.len() == 1 && sd.float_elems.is_none())
            .map(|sd| sd.elems.as_slice())
        else {
            return false;
        };
        if prev_target_elems.len() != data_shape.len() {
            return false;
        }
        let prev_allowzero = prev_node
            .attr("allowzero")
            .and_then(|a| a.as_int())
            .is_some_and(|v| v != 0);
        // Check that `-1` (if any) appears at most once, all other resolved
        // dims are provably positive when `-1` is present (no divide by zero),
        // and `allowzero=0` cannot trigger an invalid or mismatched copy-axis
        // when a target element is `0` or a symbolic dim that may evaluate to `0`.
        let mut neg_one_idx = None;
        for (idx, elem) in prev_target_elems.iter().enumerate() {
            match elem.as_const() {
                Some(-1) => {
                    if neg_one_idx.is_some() {
                        return false;
                    }
                    neg_one_idx = Some(idx);
                }
                Some(c) if c < -1 => return false,
                Some(0) if !prev_allowzero && idx >= upstream_shape.len() => return false,
                None if !prev_allowzero && upstream_shape.get(idx) != Some(elem) => return false,
                _ => {}
            }
        }
        if let Some(neg_idx) = neg_one_idx {
            for (idx, dim) in data_shape.iter().enumerate() {
                if idx != neg_idx && !dim.as_const().is_some_and(|c| c > 0) {
                    return false;
                }
            }
        }
        // Verify that the element-count product of `upstream_shape` equals the
        // element-count product of `data_shape` symbolically (cancel identical
        // non-constant DimExprs and compare the remaining positive static products).
        let mut up_const: i128 = 1;
        let mut up_sym: Vec<&DimExpr> = Vec::new();
        for d in upstream_shape {
            if let Some(c) = d.as_const() {
                if c <= 0 {
                    return false;
                }
                up_const = match up_const.checked_mul(i128::from(c)) {
                    Some(v) => v,
                    None => return false,
                };
            } else {
                up_sym.push(d);
            }
        }
        let mut out_const: i128 = 1;
        let mut out_sym: Vec<&DimExpr> = Vec::new();
        for d in data_shape {
            if let Some(c) = d.as_const() {
                if c <= 0 {
                    return false;
                }
                out_const = match out_const.checked_mul(i128::from(c)) {
                    Some(v) => v,
                    None => return false,
                };
            } else {
                out_sym.push(d);
            }
        }
        if up_const != out_const || up_sym.len() != out_sym.len() {
            return false;
        }
        for sym in up_sym {
            let Some(pos) = out_sym.iter().position(|other| *other == sym) else {
                return false;
            };
            out_sym.swap_remove(pos);
        }
        out_sym.is_empty()
    }
    /// Try to collapse `Reshape(Reshape(upstream, s1), s2)` into a single
    /// `Reshape(upstream, s2')` without violating ONNX `allowzero=0` copy-dim
    /// semantics. Returns `(effective_data_id, optional_rewritten_static_shape,
    /// optional_dead_prev_reshape_node_id)`.
    fn try_bypass_prev_reshape(
        &self,
        data_id: ValueId,
        shape_input: Input<'_>,
        target_elems: Option<&[DimExpr]>,
        allowzero: bool,
    ) -> (ValueId, Option<Vec<i64>>, Option<NodeId>) {
        let Some(prev_node_id) = self.builder.graph.value(data_id).producer() else {
            return (data_id, None, None);
        };
        let prev_node = self.builder.graph.node(prev_node_id);
        if !prev_node.domain().is_empty() || prev_node.op_type != "Reshape" {
            return (data_id, None, None);
        }
        let Some(Some(upstream_id)) = prev_node.inputs().first().copied() else {
            return (data_id, None, None);
        };
        if !self.is_provably_valid_reshape(prev_node_id, upstream_id, data_id) {
            return (data_id, None, None);
        }
        let dead_candidate = (prev_node.outputs().len() == 1).then_some(prev_node_id);

        if allowzero {
            return (upstream_id, None, dead_candidate);
        }
        let Some(elems) = target_elems else {
            return (data_id, None, None);
        };
        let data_shape = self
            .builder
            .facts
            .get(&data_id)
            .and_then(|f| f.type_info.as_ref())
            .map(|ty| ty.shape.as_slice());
        let upstream_shape = self
            .builder
            .facts
            .get(&upstream_id)
            .and_then(|f| f.type_info.as_ref())
            .map(|ty| ty.shape.as_slice());

        // Check whether every target element is guaranteed safe when re-rooted
        // onto `upstream_id` under `allowzero == false`.
        let mut needs_rewrite = false;
        for (axis, elem) in elems.iter().enumerate() {
            match elem.as_const() {
                Some(0) => {
                    let same_dim = matches!(
                        (data_shape.and_then(|s| s.get(axis)), upstream_shape.and_then(|s| s.get(axis))),
                        (Some(d), Some(u)) if d == u
                    );
                    if same_dim {
                        continue;
                    }
                    let concrete_pos = data_shape
                        .and_then(|s| s.get(axis))
                        .and_then(DimExpr::as_const)
                        .is_some_and(|c| c > 0);
                    if concrete_pos {
                        needs_rewrite = true;
                    } else {
                        return (data_id, None, None);
                    }
                }
                Some(_) => {}
                None => {
                    // A symbolic/computed dim could evaluate to 0 at runtime
                    // (e.g., past_seq == 0), triggering copy-dim semantics on
                    // `upstream[axis]` instead of `data[axis]`. Only bypass
                    // when `upstream[axis]` provably equals `data[axis]`.
                    let same_dim = matches!(
                        (data_shape.and_then(|s| s.get(axis)), upstream_shape.and_then(|s| s.get(axis))),
                        (Some(d), Some(u)) if d == u
                    );
                    if !same_dim {
                        return (data_id, None, None);
                    }
                }
            }
        }
        if !needs_rewrite {
            return (upstream_id, None, dead_candidate);
        }
        // Only rewrite when the shape input is entirely static constants.
        let static_shape = match shape_input {
            Input::Ints(s) => Some(s.to_vec()),
            Input::Tensor(_) | Input::Value(_) => elems
                .iter()
                .map(DimExpr::as_const)
                .collect::<Option<Vec<_>>>(),
            _ => None,
        };
        let Some(mut rewritten) = static_shape else {
            return (data_id, None, None);
        };
        let Some(data_shape) = data_shape else {
            return (data_id, None, None);
        };
        for (axis, dim) in rewritten.iter_mut().enumerate() {
            if *dim == 0
                && let Some(c) = data_shape.get(axis).and_then(DimExpr::as_const)
                && c > 0
            {
                *dim = c;
            }
        }
        (upstream_id, Some(rewritten), dead_candidate)
    }
    pub fn type_info(&self, value: &Value) -> Result<Option<&TypeInfo>> {
        let id = self.builder.check(value)?;
        Ok(self
            .builder
            .facts
            .get(&id)
            .and_then(|v| v.type_info.as_ref()))
    }
    pub fn parameter(&mut self, parameter: &Parameter) -> Result<Value> {
        let t = parameter.binding();
        if let Some((old, id)) = self.builder.parameters.get(&t.name) {
            if old.storage_dtype != t.storage_dtype
                || old.storage_shape != t.storage_shape
                || old.logical_shape != t.logical_shape
                || old.packed_format != t.packed_format
            {
                return Err(invalid(format!(
                    "parameter source {:?} was already registered with different storage/logical geometry; retain one actual source descriptor",
                    t.name
                )));
            }
            return Ok(self.builder.handle(*id));
        }
        parameter.validate_geometry()?;
        if t.storage_shape.contains(&0) {
            return Err(invalid(format!(
                "parameter {:?} has an empty storage dimension; supply its actual source extent",
                t.name
            )));
        }
        let value = self.builder.typed_source(
            &t.name,
            t.storage_dtype,
            t.storage_shape.iter().copied().map(Into::into).collect(),
        )?;
        self.builder.graph.set_initializer(
            value.id,
            WeightRef::Unresolved {
                dtype: t.storage_dtype,
                dims: t.storage_shape.clone(),
            },
        );
        self.builder
            .parameters
            .insert(t.name.clone(), (t.clone(), value.id));
        Ok(value)
    }
    fn existing_constant(&self, c: &Constant) -> Option<ValueId> {
        self.builder.constants.get(&c.hash)?.iter().copied().find(|id|matches!(self.builder.graph.initializers().get(id),Some(WeightRef::Inline(t)) if equal(t,&c.tensor)))
    }
    fn commit_constant(&mut self, c: Constant) -> ValueId {
        let id = self.builder.auto_value();
        self.builder.inline_bytes += c.tensor.data.len();
        self.builder.facts.insert(id, c.facts);
        self.builder
            .graph
            .set_initializer(id, WeightRef::Inline(Arc::new(c.tensor)));
        self.builder.constants.entry(c.hash).or_default().push(id);
        id
    }
    pub fn constant(&mut self, tensor: &TensorData) -> Result<Value> {
        let c = literal(Input::Tensor(tensor), self.builder.limits.max_inline_bytes)?
            .expect("tensor literal");
        if let Some(id) = self.existing_constant(&c) {
            return Ok(self.builder.handle(id));
        }
        if self
            .builder
            .inline_bytes
            .checked_add(c.tensor.data.len())
            .is_none_or(|n| n > self.builder.limits.max_inline_bytes)
        {
            return Err(invalid(
                "aggregate numeric constants exceed inline byte limit; increase that coarse limit or use original keyed weights",
            ));
        }
        let id = self.commit_constant(c);
        Ok(self.builder.handle(id))
    }
    pub fn op(
        &mut self,
        operator: Operator<'_>,
        inputs: &[Input<'_>],
        attributes: &[(&str, Attribute)],
    ) -> Result<Value> {
        if operator.outputs != 1 {
            return Err(invalid(format!(
                "{}::{} declares {} outputs; use op_multi",
                operator.domain, operator.name, operator.outputs
            )));
        }
        Ok(self.op_multi(operator, inputs, attributes)?.remove(0))
    }
    pub fn op_multi(
        &mut self,
        mut operator: Operator<'_>,
        inputs: &[Input<'_>],
        attributes: &[(&str, Attribute)],
    ) -> Result<Vec<Value>> {
        if matches!(operator.domain, "" | AI_ONNX_DOMAIN) {
            if operator.version != ONNX_OPSET {
                return Err(invalid(format!(
                    "Mobius emits ONNX opset {ONNX_OPSET}; use Operator::onnx for {} instead of requesting opset {}",
                    operator.name, operator.version
                )));
            }
            operator.domain = "";
        }
        // Trailing absent operands have the same ONNX meaning as omission.
        // Keep interior holes, whose positions distinguish optional inputs.
        let present = inputs
            .iter()
            .rposition(|input| !matches!(input, Input::Missing))
            .map_or(0, |index| index + 1);
        let inputs = &inputs[..present];
        // Validate all foreign handles before promoting any literal or mutating SSA.
        for input in inputs {
            if let Input::Value(value) = input {
                self.builder.check(value)?;
            }
        }
        // Eliminate no-op Reshapes and collapse consecutive Reshape(Reshape(a, s1), s2)
        // when ONNX allowzero/copy-dim semantics remain provably identical.
        // Validate bounds, operator registry contract, and attribute uniqueness
        // before any no-op Reshape fold so invalid operator calls can never slip
        // through unvalidated.
        if self.builder.graph.num_nodes() >= self.builder.limits.max_nodes
            || operator.outputs == 0
            || operator.outputs > u32::MAX as usize
        {
            return Err(invalid(format!(
                "{}::{} exceeds node/output construction bounds; reduce graph expansion or correct output arity",
                operator.domain, operator.name
            )));
        }
        if operator.version == 0
            || self
                .builder
                .registry
                .get(operator.domain, operator.name, operator.version)
                .is_none()
        {
            return Err(invalid(format!(
                "no canonical inference contract for {}::{} at opset {}; register its real contract instead of guessing output type/shape",
                operator.domain, operator.name, operator.version
            )));
        }
        let mut reshape_override: Option<(ValueId, Option<Vec<i64>>, Option<NodeId>)> = None;
        if operator.domain.is_empty()
            && operator.name == "Reshape"
            && operator.outputs == 1
            && inputs.len() == 2
            && let Input::Value(data_val) = inputs[0]
        {
            let mut allowzero = false;
            let mut seen_allowzero = false;
            let mut attrs_ok = true;
            for &(attr_name, ref attr_val) in attributes {
                if attr_name == "allowzero" {
                    if seen_allowzero {
                        attrs_ok = false;
                        break;
                    }
                    seen_allowzero = true;
                    match attr_val {
                        Attribute::Int(0) => allowzero = false,
                        Attribute::Int(1) => allowzero = true,
                        _ => attrs_ok = false,
                    }
                } else {
                    attrs_ok = false;
                }
            }
            if attrs_ok {
                let target_elems = self.reshape_target_elems(inputs[1]);
                let (effective_data_id, rewritten_shape, dead_prev) = self.try_bypass_prev_reshape(
                    data_val.id,
                    inputs[1],
                    target_elems.as_deref(),
                    allowzero,
                );
                let effective_target: Option<Vec<DimExpr>> = match &rewritten_shape {
                    Some(dims) => Some(dims.iter().map(|&d| DimExpr::constant(d)).collect()),
                    None => target_elems,
                };
                if let Some(ref elems) = effective_target
                    && self.is_noop_reshape(effective_data_id, elems, allowzero)
                {
                    if let Some(prev_id) = dead_prev {
                        self.builder.dead_reshape_candidates.push(prev_id);
                    }
                    return Ok(vec![self.builder.handle(effective_data_id)]);
                }
                if effective_data_id != data_val.id || rewritten_shape.is_some() {
                    reshape_override = Some((effective_data_id, rewritten_shape, dead_prev));
                }
            }
        }
        let dead_prev_reshape = reshape_override.as_ref().and_then(|(_, _, dead)| *dead);
        let mut node = Node::new(
            NodeId(0),
            operator.name,
            vec![],
            (0..operator.outputs).map(|i| ValueId(i as u32)).collect(),
        );
        node.set_domain(operator.domain);
        node.version = Some(i64::try_from(operator.version).map_err(|_| {
            invalid(format!(
                "operator {:?} opset {} exceeds the IR version range",
                operator.name, operator.version
            ))
        })?);
        for (name, value) in attributes {
            if node
                .attributes
                .insert((*name).into(), value.clone())
                .is_some()
            {
                return Err(invalid(format!(
                    "{} has duplicate attribute {name:?}",
                    operator.name
                )));
            }
        }
        enum Slot {
            Missing,
            Existing(ValueId),
            New(usize),
        }
        let mut constants: Vec<Constant> = vec![];
        let mut slots = vec![];
        let mut infos = vec![];
        let b = &self.builder;
        let mut bytes = b.inline_bytes;
        for (slot_idx, &orig_input) in inputs.iter().enumerate() {
            if slot_idx == 0
                && let Some((effective_data_id, _, _)) = reshape_override.as_ref()
            {
                slots.push(Slot::Existing(*effective_data_id));
                infos.push(b.facts[effective_data_id].clone());
                continue;
            }
            let input = if slot_idx == 1
                && let Some((_, Some(rewritten_dims), _)) = reshape_override.as_ref()
            {
                Input::Ints(rewritten_dims.as_slice())
            } else {
                orig_input
            };
            match input {
                Input::Value(value) => {
                    slots.push(Slot::Existing(value.id));
                    infos.push(b.facts[&value.id].clone());
                }
                Input::Missing => {
                    slots.push(Slot::Missing);
                    infos.push(NodeIo::default());
                }
                _ => {
                    let c = literal(input, b.limits.max_inline_bytes)?.expect("literal input");
                    infos.push(c.facts.clone());
                    if let Some(id) = self.existing_constant(&c) {
                        slots.push(Slot::Existing(id));
                    } else if let Some(index) = constants
                        .iter()
                        .position(|old| equal(&old.tensor, &c.tensor))
                    {
                        slots.push(Slot::New(index));
                    } else {
                        bytes=bytes.checked_add(c.tensor.data.len()).filter(|&n|n<=b.limits.max_inline_bytes).ok_or_else(||invalid("aggregate numeric constants exceed inline byte limit; reduce graph constants or increase the coarse limit"))?;
                        slots.push(Slot::New(constants.len()));
                        constants.push(c);
                    }
                }
            }
        }
        node.set_inputs(
            slots
                .iter()
                .map(|s| match s {
                    Slot::Missing => None,
                    _ => Some(ValueId(0)),
                })
                .collect(),
        );
        let mut interner = SymbolInterner::new(b.next_symbol);
        let inferred=b.registry.infer_node(&node,b.graph.opset_imports(),infos,MergePolicy::Strict,&mut interner).map_err(|e|invalid(format!("{}::{} inference rejected inputs: {e}; correct input geometry/type or operator attributes",operator.domain,operator.name)))?;
        if inferred.len() != operator.outputs {
            return Err(invalid(format!(
                "canonical {} contract returned wrong output arity",
                operator.name
            )));
        }
        if inferred.iter().any(|v|matches!(&v.value_type,Some(t) if !matches!(t,onnx_runtime_shape_inference::ValueType::Tensor(_)))){return Err(invalid(format!("{} produces a container; this tensor modeling builder requires an explicit container-capable task contract",operator.name)));}
        if interner
            .fresh_symbols()
            .windows(2)
            .any(|pair| pair[0].0 >= pair[1].0)
        {
            return Err(invalid(
                "inference symbol space exhausted; reduce graph expansion",
            ));
        }
        let next = match interner.fresh_symbols().last() {
            Some(id) => id.0.checked_add(1).ok_or_else(|| {
                invalid("inference symbol space exhausted; reduce graph expansion")
            })?,
            None => b.next_symbol,
        };
        // Every ordinary Result path has finished. Commit one cold operation.
        node.name = self.next_node_name(operator.name);
        let constant_ids = constants
            .into_iter()
            .map(|c| self.commit_constant(c))
            .collect::<Vec<_>>();
        node.set_inputs(
            slots
                .into_iter()
                .map(|s| match s {
                    Slot::Missing => None,
                    Slot::Existing(id) => Some(id),
                    Slot::New(i) => Some(constant_ids[i]),
                })
                .collect(),
        );
        let mut handles = vec![];
        node.set_outputs(Vec::new());
        for facts in inferred {
            let id = self.builder.auto_value();
            self.builder.facts.insert(id, facts);
            node.push_output(Some(id));
            handles.push(self.builder.handle(id));
        }
        let imported = self
            .builder
            .graph
            .ensure_opset_import(operator.domain, operator.version);
        *imported = (*imported).max(operator.version);
        self.builder.graph.insert_node(node);
        if let Some(prev_id) = dead_prev_reshape {
            self.builder.dead_reshape_candidates.push(prev_id);
        }
        self.builder.next_symbol = next;
        self.builder.register_interner(&interner);
        Ok(handles)
    }
    pub fn onnx(
        &mut self,
        name: &str,
        inputs: &[Input<'_>],
        attributes: &[(&str, Attribute)],
    ) -> Result<Value> {
        self.op(Operator::onnx(name), inputs, attributes)
    }
    pub fn onnx_multi(
        &mut self,
        name: &str,
        outputs: usize,
        inputs: &[Input<'_>],
        attributes: &[(&str, Attribute)],
    ) -> Result<Vec<Value>> {
        self.op_multi(
            Operator {
                domain: "",
                name,
                version: ONNX_OPSET,
                outputs,
            },
            inputs,
            attributes,
        )
    }
    pub fn unary(&mut self, name: &str, x: &Value) -> Result<Value> {
        self.op(Operator::onnx(name), &[x.into()], &[])
    }
    pub fn add(&mut self, x: &Value, y: &Value) -> Result<Value> {
        self.op(Operator::onnx("Add"), &[x.into(), y.into()], &[])
    }
    pub fn sub(&mut self, x: &Value, y: &Value) -> Result<Value> {
        self.op(Operator::onnx("Sub"), &[x.into(), y.into()], &[])
    }
    pub fn mul(&mut self, x: &Value, y: &Value) -> Result<Value> {
        self.op(Operator::onnx("Mul"), &[x.into(), y.into()], &[])
    }
    pub fn div(&mut self, x: &Value, y: &Value) -> Result<Value> {
        self.op(Operator::onnx("Div"), &[x.into(), y.into()], &[])
    }
    pub fn matmul(&mut self, x: &Value, y: &Value) -> Result<Value> {
        self.op(Operator::onnx("MatMul"), &[x.into(), y.into()], &[])
    }
    /// Project through a matrix stored as [output, input].
    pub fn matmul_transposed_rhs(&mut self, x: &Value, weight: &Value) -> Result<Value> {
        self.op(
            Operator::onnx("Gemm"),
            &[x.into(), weight.into()],
            &[("transB", Attribute::Int(1))],
        )
    }

    pub fn transpose(&mut self, x: &Value, permutation: &[i64]) -> Result<Value> {
        self.op(
            Operator::onnx("Transpose"),
            &[x.into()],
            &[("perm", Attribute::Ints(permutation.into()))],
        )
    }
    pub fn reshape(&mut self, x: &Value, shape: &Value) -> Result<Value> {
        self.op(Operator::onnx("Reshape"), &[x.into(), shape.into()], &[])
    }
    pub fn reshape_to(&mut self, x: &Value, shape: &[i64]) -> Result<Value> {
        self.op(
            Operator::onnx("Reshape"),
            &[x.into(), Input::Ints(shape)],
            &[],
        )
    }
    pub fn cast(&mut self, x: &Value, dtype: DataType) -> Result<Value> {
        if dtype == DataType::Float32 && self.type_info(x)?.is_some_and(|info| info.dtype == dtype)
        {
            return Ok(x.clone());
        }
        self.op(
            Operator::onnx("Cast"),
            &[x.into()],
            &[("to", Attribute::Int(i64::from(dtype.to_onnx())))],
        )
    }
    pub fn shape(&mut self, x: &Value) -> Result<Value> {
        self.unary("Shape", x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn builder() -> GraphBuilder {
        GraphBuilder::new(Limits {
            max_nodes: 64,
            max_inline_bytes: 4096,
        })
    }
    #[test]
    fn known_f32_cast_reuses_edge_and_preserves_narrowing_round_trip() -> Result<()> {
        let mut graph = builder();
        let x = graph.input("x", DataType::Float32, vec![3.into()])?;
        let mut op = graph.ops();
        assert_eq!(op.cast(&x, DataType::Float32)?, x);

        let narrow = op.cast(&x, DataType::BFloat16)?;
        let widened = op.cast(&narrow, DataType::Float32)?;
        assert_ne!(widened, x);
        assert_eq!(op.type_info(&narrow)?.unwrap().dtype, DataType::BFloat16);
        assert_eq!(op.type_info(&widened)?.unwrap().dtype, DataType::Float32);
        assert_eq!(graph.graph.num_nodes(), 2);
        Ok(())
    }

    struct Linear {
        weight: Parameter,
    }
    impl Module for Linear {
        type Inputs = Value;
        type Outputs = Value;
        fn forward(&self, op: &mut OpBuilder<'_>, x: Value) -> Result<Value> {
            let weight = op.parameter(&self.weight)?;
            let wt = op.transpose(&weight, &[1, 0])?;
            op.matmul(&x, &wt)
        }
    }
    fn linear() -> Linear {
        Linear {
            weight: Parameter::new(TensorBinding {
                name: "actual source/weight".into(),
                storage_dtype: DataType::Float32,
                storage_shape: vec![3, 2],
                logical_shape: vec![3, 2],
                packed_format: None,
            }),
        }
    }
    #[test]
    fn dynamic_pad_keeps_unpadded_batch_and_channel_and_query_reshape_relations() -> Result<()> {
        let mut graph = builder();
        let sequence = graph.symbol("sequence")?;
        let queries = graph.symbol("queries")?;
        let x = graph.input("x", DataType::Float32, vec![1.into(), sequence, 3.into()])?;
        let scores = graph.input(
            "scores",
            DataType::Float32,
            vec![1.into(), queries, 4.into()],
        )?;
        let result = {
            let mut op = graph.ops();
            let shape = op.shape(&x)?;
            let length = op.onnx(
                "Gather",
                &[(&shape).into(), Input::Ints(&[1])],
                &[("axis", Attribute::Int(0))],
            )?;
            let capacity = op.onnx("Max", &[(&length).into(), Input::I64(9)], &[])?;
            let pad = op.sub(&capacity, &length)?;
            let pads = op.onnx(
                "Concat",
                &[Input::Ints(&[0, 0, 0, 0]), (&pad).into(), Input::Ints(&[0])],
                &[("axis", Attribute::Int(0))],
            )?;
            let padded = op.onnx("Pad", &[(&x).into(), (&pads).into()], &[])?;
            let facts = op.type_info(&padded)?.unwrap();
            assert_eq!(facts.dtype, DataType::Float32);
            assert_eq!(facts.shape[0].as_const(), Some(1));
            assert_eq!(facts.shape[2].as_const(), Some(3));
            let scores_shape = op.shape(&scores)?;
            let query_shape = op.onnx(
                "Slice",
                &[(&scores_shape).into(), Input::Ints(&[0]), Input::Ints(&[2])],
                &[],
            )?;
            let counts = op.onnx("ConstantOfShape", &[(&query_shape).into()], &[])?;
            let counts = op.reshape(&counts, &query_shape)?;
            let shape = op.type_info(&counts)?.unwrap().shape.clone();
            assert_eq!(shape, op.type_info(&scores)?.unwrap().shape[..2]);
            padded
        };
        graph.output("output", &result)?;
        graph.finish()?;
        Ok(())
    }

    #[test]
    fn automatic_facts_preserve_partial_shape_through_symbolic_ceil_div_and_module() -> Result<()> {
        let mut graph = builder();
        let sequence = graph.symbol("sequence")?;
        let x = graph.input("x", DataType::Float32, vec![2.into(), sequence, 3.into()])?;
        let result = {
            let mut op = graph.ops();
            let shape = op.shape(&x)?;
            let time = op.onnx(
                "Gather",
                &[(&shape).into(), Input::Ints(&[1])],
                &[("axis", Attribute::Int(0))],
            )?;
            let rounded = op.onnx("Add", &[(&time).into(), Input::I64(2)], &[])?;
            let groups = op.onnx("Div", &[(&rounded).into(), Input::I64(3)], &[])?;
            let target = op.onnx(
                "Concat",
                &[Input::Ints(&[2]), (&groups).into(), Input::Ints(&[3, 3])],
                &[("axis", Attribute::Int(0))],
            )?;
            let zeros = op.onnx("ConstantOfShape", &[(&target).into()], &[])?;
            let facts = op
                .type_info(&zeros)?
                .expect("canonical partial rank and dtype");
            assert_eq!(facts.dtype, DataType::Float32);
            assert_eq!(facts.rank(), 4);
            assert_eq!(facts.shape[0].as_const(), Some(2));
            assert!(facts.shape[1].as_const().is_none());
            assert_eq!(facts.shape[2].as_const(), Some(3));
            assert_eq!(facts.shape[3].as_const(), Some(3));
            let flat = op.reshape_to(&zeros, &[0, -1, 3])?;
            let module = Linear {
                weight: Parameter::new(TensorBinding {
                    name: "actual source/dynamic-shape-weight".into(),
                    storage_dtype: DataType::Float32,
                    storage_shape: vec![4, 3],
                    logical_shape: vec![4, 3],
                    packed_format: None,
                }),
            };
            let result = module.forward(&mut op, flat)?;
            let facts = op.type_info(&result)?.expect("module output retains facts");
            assert_eq!(facts.dtype, DataType::Float32);
            assert_eq!(facts.rank(), 3);
            assert_eq!(facts.shape[2].as_const(), Some(4));
            result
        };
        graph.output("output", &result)?;
        graph.finish()?;
        Ok(())
    }

    #[test]
    fn module_reuses_parameters_but_not_ssa_and_can_lower_into_another_graph() -> Result<()> {
        let module = linear();
        for _ in 0..2 {
            let mut graph = builder();
            let x = graph.input("x", DataType::Float32, vec![2.into(), 2.into()])?;
            let a = module.forward(&mut graph.ops(), x.clone())?;
            let b = module.forward(&mut graph.ops(), x)?;
            assert_ne!(a, b);
            graph.output("a", &a)?;
            graph.output("b", &b)?;
            let graph = graph.finish()?;
            assert_eq!(graph.initializers().len(), 1);
            assert_eq!(graph.outputs().len(), 2);
            for &out in graph.outputs() {
                assert_eq!(
                    graph.value(out).tensor_shape(),
                    Some(&vec![2.into(), 3.into()])
                );
            }
            let names = graph
                .values()
                .iter()
                .filter_map(|(_, v)| v.name.as_deref())
                .collect::<HashSet<_>>();
            assert_eq!(names.len(), graph.num_values());
            assert_eq!(
                graph
                    .nodes()
                    .iter()
                    .map(|(_, n)| n.name.as_str())
                    .collect::<HashSet<_>>()
                    .len(),
                graph.num_nodes()
            );
        }
        Ok(())
    }
    #[test]
    fn canonical_shape_data_flows_across_multiple_ops_without_manual_output_facts() -> Result<()> {
        let mut graph = builder();
        let x = graph.input("x", DataType::Float32, vec![2.into(), 3.into()])?;
        let mut op = graph.ops();
        let shape = op.shape(&x)?;
        let first = op.onnx(
            "Gather",
            &[(&shape).into(), Input::I64(0)],
            &[("axis", Attribute::Int(0))],
        )?;
        let column = op.onnx("Unsqueeze", &[(&first).into(), Input::Ints(&[0])], &[])?;
        let target = op.onnx(
            "Concat",
            &[(&column).into(), Input::Ints(&[3])],
            &[("axis", Attribute::Int(0))],
        )?;
        let flat = op.reshape_to(&x, &[-1])?;
        let restored = op.reshape(&flat, &target)?;
        assert_eq!(
            op.type_info(&restored)?.unwrap().shape,
            vec![DimExpr::from(Dim::Static(2)), DimExpr::from(Dim::Static(3))]
        );
        graph.output("restored", &restored)?;
        let graph = graph.finish()?;
        assert_eq!(
            graph.value(graph.outputs()[0]).tensor_shape(),
            Some(&vec![2.into(), 3.into()])
        );
        Ok(())
    }
    #[test]
    fn constants_deduplicate_by_exact_bits_and_inference_failure_does_not_commit() -> Result<()> {
        let mut graph = builder();
        let x = graph.input("x", DataType::Float32, vec![2.into(), 3.into()])?;
        let bad = TensorData::from_raw(DataType::Float32, vec![4], vec![0; 16]);
        assert!(
            graph
                .ops()
                .onnx("Add", &[(&x).into(), Input::Tensor(&bad)], &[])
                .is_err()
        );
        assert_eq!(graph.graph.num_nodes(), 0);
        assert_eq!(graph.inline_bytes, 0);
        assert!(graph.graph.initializers().is_empty());
        let mut op = graph.ops();
        let a = op.onnx("Add", &[(&x).into(), Input::F32(1.)], &[])?;
        let b = op.onnx("Add", &[(&a).into(), Input::F32(1.)], &[])?;
        let positive = TensorData::from_raw(DataType::Float32, vec![], 0f32.to_le_bytes().to_vec());
        let negative =
            TensorData::from_raw(DataType::Float32, vec![], (-0f32).to_le_bytes().to_vec());
        assert_ne!(op.constant(&positive)?, op.constant(&negative)?);
        graph.output("out", &b)?;
        let graph = graph.finish()?;
        assert_eq!(graph.initializers().len(), 3);
        Ok(())
    }
    #[test]
    fn standard_operators_use_the_fixed_onnx_opset() -> Result<()> {
        let mut builder = GraphBuilder::new(Limits {
            max_nodes: 1,
            max_inline_bytes: 0,
        });
        let x = builder.input("x", DataType::Float32, vec![2.into()])?;
        let wrong = Operator {
            domain: AI_ONNX_DOMAIN,
            version: ONNX_OPSET - 1,
            ..Operator::onnx("Neg")
        };
        assert!(builder.ops().op(wrong, &[(&x).into()], &[]).is_err());
        let y = builder.ops().onnx("Neg", &[(&x).into()], &[])?;
        builder.output("y", &y)?;
        let graph = builder.finish()?;
        assert_eq!(graph.opset_imports().len(), 1);
        assert_eq!(graph.opset_imports().get(""), Some(&ONNX_OPSET));
        assert_eq!(
            graph.nodes().values().next().unwrap().version,
            Some(ONNX_OPSET as i64)
        );
        Ok(())
    }

    #[test]
    fn foreign_values_and_unknown_ops_refuse_before_promotion_then_healthy_retry() -> Result<()> {
        let mut first = builder();
        let x = first.input("x", DataType::Float32, vec![2.into()])?;
        let mut second = builder();
        let y = second.input("x", DataType::Float32, vec![2.into()])?;
        assert!(
            second
                .ops()
                .onnx("Add", &[Input::F32(9.), (&x).into()], &[])
                .unwrap_err()
                .to_string()
                .contains("different graph")
        );
        assert!(
            second
                .ops()
                .onnx("DoesNotExist", &[Input::F32(9.)], &[])
                .unwrap_err()
                .to_string()
                .contains("canonical inference")
        );
        assert_eq!(second.graph.num_nodes(), 0);
        assert!(second.graph.initializers().is_empty());
        let out = second.ops().add(&y, &y)?;
        second.output("out", &out)?;
        second.finish()?;
        Ok(())
    }
    #[test]
    fn optional_input_slots_and_multiple_outputs_preserve_canonical_types() -> Result<()> {
        let mut graph = builder();
        let x = graph.input("x", DataType::Float32, vec![2.into(), 7.into()])?;
        let mut op = graph.ops();
        let top = op.onnx_multi(
            "TopK",
            2,
            &[(&x).into(), Input::Ints(&[3])],
            &[("axis", Attribute::Int(-1))],
        )?;
        assert_eq!(op.type_info(&top[0])?.unwrap().dtype, DataType::Float32);
        assert_eq!(op.type_info(&top[1])?.unwrap().dtype, DataType::Int64);
        let dropout = op.onnx_multi(
            "Dropout",
            2,
            &[(&top[0]).into(), Input::Missing, Input::Bool(false)],
            &[],
        )?;
        assert_eq!(op.type_info(&dropout[1])?.unwrap().dtype, DataType::Bool);
        graph.output("values", &dropout[0])?;
        graph.output("indices", &top[1])?;
        let graph = graph.finish()?;
        let node = graph
            .nodes()
            .iter()
            .find(|(_, n)| n.op_type == "Dropout")
            .unwrap()
            .1;
        assert_eq!(node.inputs().len(), 3);
        assert!(node.inputs()[1].is_none());
        Ok(())
    }
    #[test]
    fn trailing_optional_operands_are_omitted_without_changing_interior_slots() -> Result<()> {
        let mut graph = builder();
        let x = graph.input(
            "x",
            DataType::Float32,
            vec![1.into(), 1.into(), 4.into(), 4.into()],
        )?;
        let w = graph.input(
            "w",
            DataType::Float32,
            vec![1.into(), 1.into(), 2.into(), 2.into()],
        )?;
        let y = graph
            .ops()
            .onnx("Conv", &[(&x).into(), (&w).into(), Input::Missing], &[])?;
        graph.output("y", &y)?;
        let graph = graph.finish()?;
        let node = graph.nodes().iter().next().unwrap().1;
        assert_eq!(
            node.inputs().len(),
            2,
            "no dummy runtime tensor for absent bias"
        );
        assert!(node.inputs().iter().all(Option::is_some));
        Ok(())
    }
    #[test]
    fn parameter_key_geometry_conflict_refuses_without_replacing_original() -> Result<()> {
        let module = linear();
        let mut graph = builder();
        let first = graph.ops().parameter(&module.weight)?;
        let mut conflicting = module.weight.binding().clone();
        conflicting.storage_shape = vec![2, 3];
        assert!(
            graph
                .ops()
                .parameter(&Parameter::new(conflicting))
                .unwrap_err()
                .to_string()
                .contains("different storage/logical geometry")
        );
        assert_eq!(graph.ops().parameter(&module.weight)?, first);
        graph.output("weight", &first)?;
        assert_eq!(graph.finish()?.initializers().len(), 1);
        Ok(())
    }
    #[test]
    fn packed_parameter_registration_preserves_distinct_source_and_decoded_geometry() -> Result<()>
    {
        let mut graph = builder();
        let parameter = Parameter::new(TensorBinding {
            name: "original.packed".into(),
            storage_dtype: DataType::Uint8,
            storage_shape: vec![18],
            logical_shape: vec![1, 32],
            packed_format: Some("Q4_0".into()),
        });
        let value = graph.ops().parameter(&parameter)?;
        graph.output("raw", &value)?;
        let graph = graph.finish()?;
        let weight = graph.initializers().values().next().unwrap();
        assert!(
            matches!(weight, WeightRef::Unresolved { dtype: DataType::Uint8, dims } if dims == &[18])
        );
        Ok(())
    }
    #[test]
    fn explicit_registry_contract_and_unknown_rank_remain_honest() -> Result<()> {
        fn contract(
            _: &mut onnx_runtime_shape_inference::InferenceContext,
        ) -> std::result::Result<(), onnx_runtime_shape_inference::ShapeInferError> {
            Ok(())
        }
        let mut registry = InferenceRegistry::default_registry();
        registry.register("example.contract", "UnknownRank", 1, contract);
        let mut graph = GraphBuilder::with_registry(
            Limits {
                max_nodes: 8,
                max_inline_bytes: 32,
            },
            registry,
        );
        let x = graph.input("x", DataType::Float32, vec![2.into()])?;
        let out = graph.ops().op(
            Operator {
                domain: "example.contract",
                name: "UnknownRank",
                version: 1,
                outputs: 1,
            },
            &[(&x).into()],
            &[],
        )?;
        assert!(graph.ops().type_info(&out)?.is_none());
        graph.output("out", &out)?;
        let graph = graph.finish()?;
        let out = graph.value(graph.outputs()[0]);
        assert!(out.tensor_shape().is_none());
        assert!(out.tensor_dtype().is_none());
        Ok(())
    }
    #[test]
    fn coarse_inline_limit_rejects_atomic_operation_and_allows_valid_retry() -> Result<()> {
        let mut graph = GraphBuilder::new(Limits {
            max_nodes: 8,
            max_inline_bytes: 4,
        });
        let x = graph.input("x", DataType::Float32, vec![2.into()])?;
        assert!(
            graph
                .ops()
                .onnx("Clip", &[(&x).into(), Input::F32(0.), Input::F32(1.)], &[])
                .is_err()
        );
        assert_eq!(graph.inline_bytes, 0);
        assert_eq!(graph.graph.num_nodes(), 0);
        let out = graph
            .ops()
            .onnx("Clip", &[(&x).into(), Input::F32(0.)], &[])?;
        graph.output("out", &out)?;
        assert_eq!(graph.finish()?.initializers().len(), 1);
        Ok(())
    }
    #[test]
    fn task_kv_output_keeps_actual_attention_producer_and_aliases_only_second_name() -> Result<()> {
        let mut task = builder();
        let q = task.input(
            "q",
            DataType::Float32,
            vec![1.into(), 2.into(), 3.into(), 4.into()],
        )?;
        let k = task.input(
            "k",
            DataType::Float32,
            vec![1.into(), 1.into(), 3.into(), 4.into()],
        )?;
        let v = task.input(
            "v",
            DataType::Float32,
            vec![1.into(), 1.into(), 3.into(), 4.into()],
        )?;
        let past_k = task.input(
            "past.key",
            DataType::Float32,
            vec![1.into(), 1.into(), 2.into(), 4.into()],
        )?;
        let past_v = task.input(
            "past.value",
            DataType::Float32,
            vec![1.into(), 1.into(), 2.into(), 4.into()],
        )?;
        let outputs = task.ops().onnx_multi(
            "Attention",
            3,
            &[
                (&q).into(),
                (&k).into(),
                (&v).into(),
                Input::Missing,
                (&past_k).into(),
                (&past_v).into(),
            ],
            &[
                ("q_num_heads", Attribute::Int(2)),
                ("kv_num_heads", Attribute::Int(1)),
                ("is_causal", Attribute::Int(1)),
            ],
        )?;
        let producer = task.graph.value(outputs[1].id).producer().unwrap();
        task.output("present.key", &outputs[1])?;
        task.output("present.value", &outputs[2])?;
        task.output("key.alias", &outputs[1])?;
        let graph = task.finish()?;
        assert_eq!(graph.outputs()[0], outputs[1].id);
        assert_eq!(graph.outputs()[1], outputs[2].id);
        assert_eq!(graph.value(graph.outputs()[0]).producer(), Some(producer));
        assert_eq!(graph.value(graph.outputs()[1]).producer(), Some(producer));
        let attention = graph.node(producer);
        assert_eq!(attention.op_type, "Attention");
        assert_eq!(attention.outputs()[1], Some(outputs[1].id));
        assert_eq!(attention.outputs()[2], Some(outputs[2].id));
        let alias = graph.node(graph.value(graph.outputs()[2]).producer().unwrap());
        assert_eq!(alias.op_type, "Identity");
        assert_eq!(alias.inputs(), vec![Some(outputs[1].id)]);
        assert_eq!(
            graph.value(outputs[1].id).name.as_deref(),
            Some("present.key")
        );
        Ok(())
    }
    #[test]
    fn task_output_preserves_input_parameter_names_and_rejects_foreign_or_duplicate_ports()
    -> Result<()> {
        let mut task = builder();
        let input = task.input("source.input", DataType::Float32, vec![2.into()])?;
        let parameter = linear().weight;
        let weight = task.ops().parameter(&parameter)?;
        task.output("input.alias", &input)?;
        task.output("weight.alias", &weight)?;
        let mut foreign_task = builder();
        let foreign = foreign_task.input("foreign", DataType::Float32, vec![2.into()])?;
        let before_outputs = task.graph.outputs().to_vec();
        let before_names = task.names.clone();
        assert!(
            task.output("foreign.alias", &foreign)
                .unwrap_err()
                .to_string()
                .contains("different graph")
        );
        assert!(task.output("input.alias", &input).is_err());
        assert_eq!(task.graph.outputs(), before_outputs);
        assert_eq!(task.names, before_names);
        let graph = task.finish()?;
        assert_eq!(graph.value(input.id).name.as_deref(), Some("source.input"));
        assert_eq!(
            graph.value(weight.id).name.as_deref(),
            Some(parameter.binding().name.as_str())
        );
        assert!(graph.inputs().contains(&input.id));
        assert!(graph.initializers().contains_key(&weight.id));
        for (output, original) in graph.outputs().iter().zip([input.id, weight.id]) {
            let alias = graph.node(graph.value(*output).producer().unwrap());
            assert_eq!(alias.op_type, "Identity");
            assert_eq!(alias.inputs(), vec![Some(original)]);
        }
        Ok(())
    }

    #[test]
    fn consecutive_and_noop_reshapes_are_folded_soundly() -> Result<()> {
        let mut graph = builder();
        let x = graph.input("x", DataType::Float32, vec![2.into(), 3.into(), 4.into()])?;
        let mut op = graph.ops();
        // No-op reshape returns the original SSA value without emitting a node.
        let same = op.reshape_to(&x, &[2, 3, 4])?;
        assert_eq!(same, x);
        let copy_same = op.reshape_to(&x, &[0, 0, -1])?;
        assert_eq!(copy_same, x);
        // Consecutive reshape collapses into a single Reshape from x, and removes the dead intermediate.
        let mid = op.reshape_to(&x, &[6, 4])?;
        let final_r = op.reshape_to(&mid, &[0, 2, 2])?;
        assert_eq!(
            op.type_info(&final_r)?.unwrap().shape,
            vec![
                DimExpr::constant(6),
                DimExpr::constant(2),
                DimExpr::constant(2),
            ]
        );
        // Reshaping back to x's exact shape eliminates both reshapes and returns x directly.
        let round_trip = op.reshape_to(&final_r, &[2, 3, 4])?;
        assert_eq!(round_trip, x);
        // A non-identity consecutive chain emits exactly one Reshape node.
        let step1 = op.reshape_to(&x, &[6, 4])?;
        let step2 = op.reshape_to(&step1, &[3, 8])?;
        graph.output("y", &step2)?;
        let g = graph.finish()?;
        let reshapes: Vec<_> = g
            .nodes()
            .values()
            .filter(|n| n.op_type == "Reshape")
            .collect();
        assert_eq!(reshapes.len(), 1);
        assert_eq!(reshapes[0].inputs()[0], Some(x.id));
        Ok(())
    }

    #[test]
    fn namescoped_nodes_graph_name_and_metadata_props_are_preserved() -> Result<()> {
        let mut graph = builder();
        graph.set_name("Qwen3-8B-Q4_K_M");
        graph.set_model_metadata_props(vec![
            ("ai.ggml.gguf.general.file_type".into(), "15".into()),
            (
                "ai.ggml.gguf.general.quantization_version".into(),
                "2".into(),
            ),
        ]);
        let x = graph.input("x", DataType::Float32, vec![2.into(), 3.into()])?;
        let y = {
            let mut op = graph.ops();
            op.with_scope("model", |op| {
                op.with_scope("layers.0", |op| {
                    op.with_scope("self_attn", |op| {
                        let a = op.add(&x, &x)?;
                        op.add(&a, &x)
                    })
                })
            })?
        };
        graph.output("y", &y)?;
        let g = graph.finish()?;
        assert_eq!(g.name, "Qwen3-8B-Q4_K_M");
        assert_eq!(g.model_metadata_props.len(), 2);
        let names: Vec<&str> = g.nodes().values().map(|n| n.name.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "/model/layers.0/self_attn/Add",
                "/model/layers.0/self_attn/Add_1",
            ]
        );
        Ok(())
    }

    #[test]
    fn reshape_folding_preserves_unproven_zero_and_invalid_intermediate_reshapes() -> Result<()> {
        let mut graph = builder();
        let t = graph.symbol("T")?;
        let sym = graph.input("sym", DataType::Float32, vec![t, 4.into()])?;
        let mut op = graph.ops();
        // Other dim is static 4 > 0, so [-1, 4] is provably identity even when T == 0.
        let safe_noop = op.reshape_to(&sym, &[-1, 4])?;
        assert_eq!(safe_noop, sym);
        // Other dim is symbolic T (copied via 0), which could be 0 at runtime,
        // making [0, -1] an invalid divide-by-zero reshape — must NOT fold away.
        let risky_neg1 = op.reshape_to(&sym, &[0, -1])?;
        assert_ne!(
            risky_neg1, sym,
            "[0, -1] with unproven-nonzero symbolic dim T must not fold as a no-op"
        );
        // An intermediate reshape [T, 4] -> [2, 6] is only valid at runtime if T == 3;
        // bypassing it when followed by [-1, 4] would erase the runtime T == 3 check!
        let checked_mid = op.reshape_to(&sym, &[2, 6])?;
        let after_checked = op.reshape_to(&checked_mid, &[-1, 4])?;
        assert_ne!(
            after_checked, sym,
            "unproven intermediate Reshape [2, 6] must not be bypassed"
        );
        graph.output("sym_out", &risky_neg1)?;
        graph.output("checked_out", &after_checked)?;
        let g = graph.finish()?;
        let reshapes: Vec<_> = g
            .nodes()
            .values()
            .filter(|n| n.op_type == "Reshape")
            .collect();
        // Must keep risky_neg1, checked_mid, AND after_checked (3 Reshape nodes total).
        assert_eq!(
            reshapes.len(),
            3,
            "risky [0,-1] and unproven intermediate Reshape [2,6] must not be folded"
        );
        Ok(())
    }

    #[test]
    fn reshape_folding_preserves_zero_dim_allowzero_false_copy_semantics() -> Result<()> {
        // `[N, 2] -> [2, N] -> [1, -1]` with default `allowzero=0`: when `N == 0`,
        // the intermediate `[2, N]` copies `upstream[1] == 2` into axis 1, making
        // `[2, 2]` (4 elements != 0) a runtime error. Folding `[2, N]` away would
        // silently accept `N == 0`, so both Reshape nodes must be preserved.
        let mut graph = builder();
        let n_sym = graph.symbol("N")?;
        let x = graph.input("x", DataType::Float32, vec![n_sym, 2.into()])?;
        let mut op = graph.ops();
        let shape_x = op.shape(&x)?;
        let n_dim = op.onnx(
            "Gather",
            &[(&shape_x).into(), Input::I64(0)],
            &[("axis", Attribute::Int(0))],
        )?;
        let n_1d = op.onnx("Unsqueeze", &[(&n_dim).into(), Input::Ints(&[0])], &[])?;
        let target_2n = op.onnx(
            "Concat",
            &[Input::Ints(&[2]), (&n_1d).into()],
            &[("axis", Attribute::Int(0))],
        )?;
        let mid = op.reshape(&x, &target_2n)?;
        let out = op.reshape_to(&mid, &[1, -1])?;
        graph.output("out", &out)?;
        let g = graph.finish()?;
        let reshapes: Vec<_> = g
            .nodes()
            .values()
            .filter(|n| n.op_type == "Reshape")
            .collect();
        assert_eq!(
            reshapes.len(),
            2,
            "[N, 2] -> [2, N] -> [1, -1] (allowzero=0) must NOT fold away intermediate Reshape"
        );
        assert_eq!(reshapes[0].inputs()[0], Some(x.id));
        assert_eq!(reshapes[1].inputs()[0], Some(mid.id));
        Ok(())
    }

    #[test]
    fn reshape_folding_rejects_bool_shape_and_duplicate_allowzero_attribute() -> Result<()> {
        // 1. A Bool shape operand `[true, true]` (shape [2]) must never be treated as
        // an integer target shape `[1, 1]` and folded away as a no-op!
        let mut graph = builder();
        let x = graph.input("x", DataType::Float32, vec![1.into(), 1.into()])?;
        let bool_shape = graph.ops().constant(&TensorData::from_raw(
            DataType::Bool,
            vec![2],
            vec![1u8, 1u8],
        ))?;
        if let Ok(out) = graph
            .ops()
            .onnx("Reshape", &[(&x).into(), (&bool_shape).into()], &[])
        {
            assert_ne!(
                out.id, x.id,
                "Reshape with Bool shape operand must not be folded away as a no-op"
            );
            assert_eq!(
                graph
                    .graph
                    .nodes()
                    .values()
                    .filter(|n| n.op_type == "Reshape")
                    .count(),
                1,
                "Reshape with Bool shape operand must remain in the graph"
            );
        }

        // 2. Duplicate `allowzero` attributes must fail validation rather than folding.
        let mut graph2 = builder();
        let x2 = graph2.input("x", DataType::Float32, vec![2.into(), 3.into()])?;
        assert!(
            graph2
                .ops()
                .onnx(
                    "Reshape",
                    &[(&x2).into(), Input::Ints(&[2, 3])],
                    &[
                        ("allowzero", Attribute::Int(0)),
                        ("allowzero", Attribute::Int(1)),
                    ],
                )
                .is_err(),
            "Reshape with duplicate allowzero attributes must be rejected rather than folded"
        );

        // 3. Malformed inline INT64 shape literal (extra trailing bytes) must be rejected
        // rather than folded away as a no-op before literal validation runs.
        let mut graph3 = builder();
        let x3 = graph3.input("x", DataType::Float32, vec![2.into(), 3.into()])?;
        let mut bad_bytes = Vec::with_capacity(20);
        bad_bytes.extend_from_slice(&2i64.to_le_bytes());
        bad_bytes.extend_from_slice(&3i64.to_le_bytes());
        bad_bytes.extend_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD]);
        let bad_shape = TensorData::from_raw(DataType::Int64, vec![2], bad_bytes);
        assert!(
            graph3
                .ops()
                .onnx("Reshape", &[(&x3).into(), Input::Tensor(&bad_shape)], &[])
                .is_err(),
            "Reshape with malformed INT64 literal byte length must be rejected rather than folded"
        );
        Ok(())
    }
}
