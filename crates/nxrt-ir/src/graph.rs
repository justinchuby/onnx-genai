//! The mutable graph model: node/value arenas, edge-consistent mutation,
//! topological ordering, and validation (see `docs/architecture/ORT2.md` §3.3 and §3.5).

use std::collections::{BinaryHeap, HashMap, HashSet};
use std::sync::Arc;

use crate::arena::Arena;
use crate::dtype::DataType;
use crate::error::GraphError;
use crate::node::{Node, NodeId, NodeMut};
use crate::onnx::FunctionProto;
use crate::shape::{Dim, Shape, SymbolConstraints, SymbolId};
use crate::tensor::WeightRef;
use crate::value::{Value, ValueId, ValueMut};

/// A computation graph in SSA form.
///
/// Nodes and values live in [`Arena`]s keyed by [`NodeId`] / [`ValueId`]. The
/// mutation API keeps producer/consumer edges consistent, so optimization
/// passes can rewrite the graph and then [`Graph::validate`] it.
#[derive(Clone, Debug, Default)]
pub struct Graph {
    /// Logical graph identifier (`GraphProto.name`).
    pub name: String,
    /// Model IR version, inherited by nested bodies; `None` for graphs built
    /// without a ModelProto. IR versions before 4 forbid initializer overrides.
    pub ir_version: Option<i64>,
    /// Original model-level custom properties, in source order. Graph-backed
    /// compilers retain these through extraction; nested ABI scopes inherit them.
    pub model_metadata_props: Arc<[crate::onnx::StringStringEntryProto]>,
    nodes: Arena<NodeId, Node>,
    /// Allocated on the first required artifact. Graph clones retain the same
    /// issuer; an independently assembled graph cannot adopt an existing one.
    runtime_artifact_issuer: Option<Arc<()>>,
    values: Arena<ValueId, Value>,
    /// Graph inputs, in order. These have no producer.
    inputs: Vec<ValueId>,
    /// Graph outputs, in order.
    outputs: Vec<ValueId>,
    /// Dense initializer defaults, keyed by the value they populate. An
    /// initializer that is also a graph input is overridable in IR >= 4.
    initializers: HashMap<ValueId, WeightRef>,
    /// Sparse initializer declarations, keyed by their `values.name` identity.
    /// Kept in the canonical ONNX representation, including external payload
    /// descriptors. They are never silently densified or treated as missing.
    sparse_initializers: HashMap<ValueId, crate::onnx::SparseTensorProto>,
    /// Constraints on symbolic dimensions.
    pub symbol_constraints: HashMap<SymbolId, SymbolConstraints>,
    /// Proven symbol equalities as `(loser, winner)` substitutions, such as
    /// `InferenceContext::equal_dim` for Concat's non-concatenated axes.
    /// Broadcasting distinct unknown dimensions does not prove equality: one
    /// side may be 1, so that case records a derived dependency instead.
    ///
    /// Inference populates this record for consumers that need the full
    /// equivalence class (including capture eligibility); consumers must not
    /// reconstruct equivalences from coincidentally equal runtime extents.
    pub symbol_unifications: Vec<(SymbolId, SymbolId)>,
    /// Directed symbol provenance edges `(derived, source)` recorded when shape
    /// inference interns a *derived* dimension expression (e.g. `seq_kv * 8` from
    /// `Reshape([-1])` or `Flatten`) to a fresh [`SymbolId`]
    /// (`nxrt-shape-inference`'s `SymbolInterner::lower`): the `derived`
    /// symbol depends on each `source` symbol its expression was built from.
    ///
    /// Together with [`symbol_unifications`](Self::symbol_unifications) this is
    /// the *complete-by-construction* symbol-lineage record: every path by which
    /// an inference-minted symbol acquires a dependency on a graph symbol funnels
    /// through either proven equality or expression/broadcast derivation. Consumers that must reason about a symbol's full
    /// dependency set — e.g. the CUDA-graph capture-eligibility classifier, which
    /// closes its growing/pinned set over these edges — read it instead of
    /// re-deriving inference's lineage per op. It never affects an inferred dim.
    pub symbol_derivations: Vec<(SymbolId, SymbolId)>,
    /// Symbols shape inference minted for a genuinely *unknowable* extent — an
    /// arithmetic overflow degrade or a nonsensical negative extent — from which
    /// no source symbol could be recovered (`SymbolInterner::lower`). A
    /// conservative consumer (the capture classifier) treats these as
    /// disqualifying (eager), never as constant/pinned.
    pub symbol_opaque: Vec<SymbolId>,
    /// Boundary axes the caller declares can vary across invocations.
    /// Runtime-only shape facts, not serialized ONNX semantics.
    varying_boundary_extents: HashMap<String, HashSet<usize>>,
    /// The floor id at/above which every symbol was minted by shape inference
    /// (an anonymous/derived/data-dependent symbol); ids below it are
    /// graph-declared roots (`batch`, `seq`, KV length, heads, …). Set by
    /// `infer_graph`; `None` before inference runs. The fail-safe capture
    /// classifier uses it to distinguish a provably-rooted symbol from an
    /// inference-minted (potentially-unknown) one.
    pub inference_symbol_floor: Option<u32>,
    /// Imported opsets: canonical domain → version.
    opset_imports: HashMap<String, u64>,
    /// Graph-valued bodies keyed by owner and typed attribute/list location.
    subgraphs: HashMap<(NodeId, GraphAttribute), Graph>,
    /// Model-local functions keyed by canonical `(domain, name, overload)`.
    pub model_functions: HashMap<ModelFunctionKey, ModelFunction>,

    next_symbol: u32,
    symbol_names: HashMap<String, SymbolId>,
}

/// A graph-valued attribute location. Literal names and ordered `GRAPHS`
/// positions are separate: `single("bodies[0]")` cannot alias `element("bodies", 0)`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct GraphAttribute {
    pub name: String,
    pub index: Option<usize>,
}

impl GraphAttribute {
    pub fn single(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            index: None,
        }
    }

    pub fn element(name: impl Into<String>, index: usize) -> Self {
        Self {
            name: name.into(),
            index: Some(index),
        }
    }
}

impl From<String> for GraphAttribute {
    fn from(name: String) -> Self {
        Self::single(name)
    }
}

impl From<&str> for GraphAttribute {
    fn from(name: &str) -> Self {
        Self::single(name)
    }
}

impl std::fmt::Display for GraphAttribute {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.index {
            Some(index) => write!(f, "{}[{index}]", self.name),
            None => self.name.fmt(f),
        }
    }
}

/// Canonical identity of a model-local ONNX function.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ModelFunctionKey {
    pub domain: String,
    pub name: String,
    pub overload: String,
}

impl ModelFunctionKey {
    pub fn new(
        domain: impl AsRef<str>,
        name: impl Into<String>,
        overload: impl Into<String>,
    ) -> Self {
        Self {
            domain: crate::normalize_domain(domain.as_ref()).to_string(),
            name: name.into(),
            overload: overload.into(),
        }
    }

    pub fn from_node(node: &Node) -> Self {
        Self::new(&node.domain, node.op_type.clone(), node.overload.clone())
    }

    pub fn from_function(function: &FunctionProto) -> Self {
        Self::new(
            &function.domain,
            function.name.clone(),
            function.overload.clone(),
        )
    }
}

/// Whether a FunctionProto refers to a model-local operator in its enclosing
/// model catalog, including calls nested inside graph attributes.
pub fn function_has_local_calls(
    function: &FunctionProto,
    mut contains: impl FnMut(&str, &str, &str) -> bool,
) -> bool {
    fn visit(
        nodes: &[crate::onnx::NodeProto],
        contains: &mut impl FnMut(&str, &str, &str) -> bool,
    ) -> bool {
        nodes.iter().any(|node| {
            contains(
                crate::normalize_domain(&node.domain),
                &node.op_type,
                &node.overload,
            ) || node.attribute.iter().any(|attribute| {
                attribute
                    .g
                    .as_ref()
                    .is_some_and(|graph| visit(&graph.node, contains))
                    || attribute
                        .graphs
                        .iter()
                        .any(|graph| visit(&graph.node, contains))
            })
        })
    }
    visit(&function.node, &mut contains)
}

/// A model-local ONNX function body converted into IR for late legalization.
#[derive(Clone, Debug)]
pub struct ModelFunction {
    /// Canonical source declaration. This retains overload identity, formal and
    /// default attributes, function-local opset imports, documentation, value
    /// information, and metadata without projecting them into a lossy parallel
    /// descriptor model.
    pub declaration: FunctionProto,
    /// Executable IR form of [`Self::declaration`]'s node body.
    pub body: Graph,
}

impl ModelFunction {
    pub fn key(&self) -> ModelFunctionKey {
        ModelFunctionKey::from_function(&self.declaration)
    }
}

/// Upper bound on a plausible opset version.
///
/// ONNX is at 24 and gains roughly one per release, so anything past this is
/// not a version but a corrupted or misinterpreted value. Bounding it here
/// means every consumer agrees on which versions are usable, rather than each
/// discovering its own limit when converting to a narrower integer.
impl Graph {
    /// Record a named boundary axis that can vary between invocations.
    /// Keep the port and axis rather than its current symbol: inference can
    /// replace a symbolic dimension or discover a previously unknown rank.
    pub fn declare_varying_boundary_extent(&mut self, port: impl Into<String>, axis: usize) {
        self.varying_boundary_extents
            .entry(port.into())
            .or_default()
            .insert(axis);
    }

    /// Resolve declared axes against the current graph boundary. Fixed and
    /// unresolved axes contribute no symbol.
    pub fn varying_extent_symbols(&self) -> impl Iterator<Item = SymbolId> + '_ {
        (!self.varying_boundary_extents.is_empty())
            .then(|| self.inputs.iter().chain(&self.outputs))
            .into_iter()
            .flatten()
            .filter_map(|&id| {
                let value = self.value(id);
                let axes = self.varying_boundary_extents.get(value.name.as_deref()?)?;
                Some((value.tensor_shape()?, axes))
            })
            .flat_map(|(shape, axes)| {
                axes.iter().filter_map(|&axis| match shape.get(axis) {
                    Some(Dim::Symbolic(symbol)) => Some(*symbol),
                    _ => None,
                })
            })
    }

    /// An empty graph.
    pub fn new() -> Self {
        Self::default()
    }

    /// Refresh derived specialization tags against the effective ONNX
    /// model-function catalog in each graph scope. Unverified functions keep
    /// their ordinary semantics, regardless of how the graph was produced.
    pub fn refresh_model_function_specializations(&mut self) {
        crate::gguf_functions::stamp_verified_in_graph(self);
    }

    // === Query API ===

    /// The opset version governing `node`, or `None` if neither the node nor
    /// this graph names one.
    ///
    /// One owner for this decision, because three callers previously made it
    /// separately and could disagree about the same node: shape inference,
    /// native dispatch, and the plugin ABI, which converted to a narrower
    /// integer and so rejected versions the others accepted.
    ///
    /// A node-local [`Node::version`] wins when it is a usable version. Values
    /// that cannot be one — negative, zero, or beyond what any opset could
    /// plausibly reach — are ignored rather than trusted, since a node claiming
    /// them describes IR that is already wrong and the graph's own import is the
    /// better answer.
    pub fn effective_opset(&self, node: &Node) -> Option<u64> {
        node.local_opset()
            .or_else(|| self.opset_imports.get(node.domain.as_str()).copied())
    }

    /// Read-only view of the node arena.
    #[inline]
    pub fn nodes(&self) -> &Arena<NodeId, Node> {
        &self.nodes
    }

    /// Read-only view of the value arena.
    #[inline]
    pub fn values(&self) -> &Arena<ValueId, Value> {
        &self.values
    }

    /// Read-only view of imported opsets (`canonical domain -> version`).
    #[inline]
    pub fn opset_imports(&self) -> &HashMap<String, u64> {
        &self.opset_imports
    }

    /// Look up the imported opset version for `domain` (canonicalizing
    /// `"ai.onnx"` to `""`).
    #[inline]
    pub fn opset_import(&self, domain: &str) -> Option<u64> {
        self.opset_imports
            .get(crate::normalize_domain(domain))
            .copied()
    }

    /// Read-only view of indexed control-flow subgraphs.
    #[inline]
    pub fn subgraphs(&self) -> &HashMap<(NodeId, GraphAttribute), Graph> {
        &self.subgraphs
    }

    /// Look up an indexed subgraph by owning node and attribute location.
    #[inline]
    pub fn subgraph(&self, owner: NodeId, attribute: &GraphAttribute) -> Option<&Graph> {
        self.subgraphs.get(&(owner, attribute.clone()))
    }

    /// Borrow a node. Panics if `id` is not live; use
    /// [`Graph::try_node`] for a checked lookup.
    #[inline]
    pub fn node(&self, id: NodeId) -> &Node {
        self.nodes.get(id).expect("node id not live in graph")
    }

    /// Mutably borrow a live node's metadata via [`NodeMut`]. Panics if `id`
    /// is not live.
    #[inline]
    pub fn node_mut(&mut self, id: NodeId) -> NodeMut<'_> {
        NodeMut::new(self.nodes.get_mut(id).expect("node id not live in graph"))
    }

    /// Checked mutable metadata borrow of a live node.
    #[inline]
    pub fn try_node_mut(&mut self, id: NodeId) -> Option<NodeMut<'_>> {
        self.nodes.get_mut(id).map(NodeMut::new)
    }

    /// Iterate mutably over live nodes' metadata via [`NodeMut`].
    #[inline]
    pub fn nodes_mut(&mut self) -> impl Iterator<Item = NodeMut<'_>> + '_ {
        self.nodes.values_mut().map(NodeMut::new)
    }

    /// Iterate mutably over `(NodeId, NodeMut)` pairs for all live nodes.
    #[inline]
    pub fn nodes_iter_mut(&mut self) -> impl Iterator<Item = (NodeId, NodeMut<'_>)> + '_ {
        self.nodes
            .iter_mut()
            .map(|(id, node)| (id, NodeMut::new(node)))
    }

    /// Checked node lookup.
    #[inline]
    pub fn try_node(&self, id: NodeId) -> Option<&Node> {
        self.nodes.get(id)
    }

    /// Borrow a value. Panics if `id` is not live; use
    /// [`Graph::try_value`] for a checked lookup.
    #[inline]
    pub fn value(&self, id: ValueId) -> &Value {
        self.values.get(id).expect("value id not live in graph")
    }

    /// Crate-private raw mutable borrow for internal edge/flag maintenance.
    #[inline]
    fn value_raw_mut(&mut self, id: ValueId) -> &mut Value {
        self.values.get_mut(id).expect("value id not live in graph")
    }

    /// Mutably borrow a live value's metadata and facts via [`ValueMut`].
    /// Panics if `id` is not live.
    #[inline]
    pub fn value_mut(&mut self, id: ValueId) -> ValueMut<'_> {
        ValueMut::new(self.value_raw_mut(id))
    }

    /// Checked mutable value metadata/fact lookup via [`ValueMut`].
    #[inline]
    pub fn try_value_mut(&mut self, id: ValueId) -> Option<ValueMut<'_>> {
        self.values.get_mut(id).map(ValueMut::new)
    }

    /// Iterate mutably over live values via [`ValueMut`].
    #[inline]
    pub fn values_mut(&mut self) -> impl Iterator<Item = ValueMut<'_>> + '_ {
        self.values.values_mut().map(ValueMut::new)
    }

    /// Iterate mutably over `(ValueId, ValueMut)` pairs for all live values.
    #[inline]
    pub fn values_iter_mut(&mut self) -> impl Iterator<Item = (ValueId, ValueMut<'_>)> + '_ {
        self.values
            .iter_mut()
            .map(|(id, value)| (id, ValueMut::new(value)))
    }

    /// Checked value lookup.
    #[inline]
    pub fn try_value(&self, id: ValueId) -> Option<&Value> {
        self.values.get(id)
    }

    /// Set the opset import for `domain` (canonicalizing `"ai.onnx"` to `""`).
    pub fn set_opset_import(&mut self, domain: impl AsRef<str>, version: u64) -> Option<u64> {
        let key = crate::normalize_domain(domain.as_ref()).to_owned();
        self.opset_imports.insert(key, version)
    }

    /// Ensure an opset import exists for `domain` (canonicalizing `"ai.onnx"`
    /// to `""`), inserting `version` if absent.
    pub fn ensure_opset_import(&mut self, domain: impl AsRef<str>, version: u64) -> &mut u64 {
        let key = crate::normalize_domain(domain.as_ref()).to_owned();
        self.opset_imports.entry(key).or_insert(version)
    }

    /// Remove an opset import for `domain` (canonicalizing `"ai.onnx"` to `""`).
    pub fn remove_opset_import(&mut self, domain: &str) -> Option<u64> {
        self.opset_imports.remove(crate::normalize_domain(domain))
    }

    /// Replace the graph's opset-import table, canonicalizing domain keys.
    pub fn set_opset_imports(&mut self, imports: HashMap<String, u64>) {
        self.opset_imports.clear();
        for (domain, version) in imports {
            let canonical = crate::normalize_domain(&domain);
            let entry = self
                .opset_imports
                .entry(canonical.to_owned())
                .or_insert(version);
            *entry = (*entry).max(version);
        }
    }

    /// Remove all opset imports.
    pub fn clear_opset_imports(&mut self) {
        self.opset_imports.clear();
    }

    /// Attach an indexed subgraph to a live owning node.
    ///
    /// # Panics
    /// Panics if `owner` is not live in this graph.
    pub fn set_subgraph(
        &mut self,
        owner: NodeId,
        attribute: impl Into<GraphAttribute>,
        body: Graph,
    ) -> Option<Graph> {
        assert!(
            self.nodes.contains(owner),
            "set_subgraph: owner node {owner:?} not live in graph"
        );
        self.subgraphs.insert((owner, attribute.into()), body)
    }

    /// Remove an indexed subgraph by owning node and attribute location.
    pub fn remove_subgraph(&mut self, owner: NodeId, attribute: &GraphAttribute) -> Option<Graph> {
        self.subgraphs.remove(&(owner, attribute.clone()))
    }

    /// Retain only indexed subgraphs matching `keep`.
    pub fn retain_subgraphs(
        &mut self,
        keep: impl FnMut(&(NodeId, GraphAttribute), &mut Graph) -> bool,
    ) {
        self.subgraphs.retain(keep);
    }

    /// Remove all indexed subgraphs.
    pub fn clear_subgraphs(&mut self) {
        self.subgraphs.clear();
    }

    /// Mutably borrow an indexed subgraph in place.
    #[inline]
    pub fn subgraph_mut(
        &mut self,
        owner: NodeId,
        attribute: &GraphAttribute,
    ) -> Option<&mut Graph> {
        self.subgraphs.get_mut(&(owner, attribute.clone()))
    }

    /// Iterate mutably over existing indexed subgraphs with their keys.
    #[inline]
    pub fn subgraphs_mut(
        &mut self,
    ) -> impl Iterator<Item = (&(NodeId, GraphAttribute), &mut Graph)> + '_ {
        self.subgraphs.iter_mut()
    }

    /// Iterate mutably over existing indexed subgraph bodies.
    #[inline]
    pub fn subgraph_values_mut(&mut self) -> impl Iterator<Item = &mut Graph> + '_ {
        self.subgraphs.values_mut()
    }

    /// Remove a value from the arena directly (crate-internal, e.g. region
    /// isolation after all edges and boundary lists have been detached).
    pub(crate) fn remove_value_raw(&mut self, id: ValueId) -> Option<Value> {
        self.values.remove(id)
    }

    /// Consuming input slots sorted by `(NodeId, input_index)`.
    pub fn uses(&self, value: ValueId) -> Vec<(NodeId, u32)> {
        self.value(value).consumers.uses()
    }

    /// Distinct consumer nodes sorted by ascending [`NodeId`].
    pub fn consumers(&self, value: ValueId) -> Vec<NodeId> {
        self.value(value).consumers.nodes()
    }

    /// Number of consuming input slots.
    pub fn num_uses(&self, value: ValueId) -> usize {
        self.value(value).consumers.len()
    }

    /// Whether at least one node input slot consumes `value`.
    pub fn has_uses(&self, value: ValueId) -> bool {
        !self.value(value).consumers.is_empty()
    }

    /// Number of live nodes.
    pub fn num_nodes(&self) -> usize {
        self.nodes.len()
    }

    /// Number of live values.
    pub fn num_values(&self) -> usize {
        self.values.len()
    }

    /// Whether a tensor element type is known from source metadata or inference.
    pub fn value_type_is_known(&self, id: ValueId) -> bool {
        self.try_value(id)
            .is_some_and(|value| value.tensor_dtype().is_some())
    }

    /// Whether tensor rank and dimensions are known from source metadata or inference.
    pub fn value_shape_is_known(&self, id: ValueId) -> bool {
        self.try_value(id)
            .is_some_and(|value| value.tensor_shape().is_some())
    }

    /// Mark a value's placeholder element type as unknown.
    pub fn mark_value_type_unknown(&mut self, id: ValueId) {
        self.values
            .get_mut(id)
            .expect("value id not live in graph")
            .tensor_type_known = false;
    }

    /// Mark a value's element type as known.
    pub fn mark_value_type_known(&mut self, id: ValueId) {
        self.values
            .get_mut(id)
            .expect("value id not live in graph")
            .tensor_type_known = true;
    }

    /// Mark a value's placeholder shape as unknown.
    pub fn mark_value_shape_unknown(&mut self, id: ValueId) {
        self.values
            .get_mut(id)
            .expect("value id not live in graph")
            .tensor_shape_known = false;
    }

    /// Mark a value's shape as known (e.g. after seeding a control-flow
    /// subgraph's formal input from the owning node's operand shape).
    pub fn mark_value_shape_known(&mut self, id: ValueId) {
        self.values
            .get_mut(id)
            .expect("value id not live in graph")
            .tensor_shape_known = true;
    }

    // === Symbolic dimensions ===

    /// Allocate a fresh symbolic dimension with an optional name (no dedup).
    pub fn create_symbol(&mut self, name: Option<String>) -> SymbolId {
        let id = SymbolId(self.next_symbol);
        self.next_symbol += 1;
        self.symbol_constraints
            .insert(id, SymbolConstraints::new(id, name.clone()));
        if let Some(n) = name {
            self.symbol_names.insert(n, id);
        }
        id
    }

    /// Intern a symbolic dimension by protobuf dim-param name: repeated names
    /// resolve to the same [`SymbolId`] (graph-construction invariant §3.5.4).
    pub fn intern_symbol(&mut self, name: &str) -> SymbolId {
        if let Some(id) = self.symbol_names.get(name) {
            return *id;
        }
        self.create_symbol(Some(name.to_string()))
    }

    // === Construction helpers ===

    /// Create a new anonymous value with a contiguous default layout.
    pub fn create_value(&mut self, dtype: DataType, shape: Shape) -> ValueId {
        self.values
            .insert_with(|vid| Value::new(vid, dtype, shape.clone()))
    }

    /// Create a new named value.
    pub fn create_named_value(
        &mut self,
        name: impl Into<String>,
        dtype: DataType,
        shape: Shape,
    ) -> ValueId {
        let id = self.create_value(dtype, shape);
        self.value_mut(id).set_name(Some(name.into()));
        id
    }

    /// Ordered graph inputs (read-only). Mutate via [`Self::add_input`],
    /// [`Self::insert_input`], [`Self::remove_input`], [`Self::retain_inputs`],
    /// or [`Self::set_inputs`] so [`Value::is_graph_input`] stays in sync.
    #[inline]
    pub fn inputs(&self) -> &[ValueId] {
        &self.inputs
    }

    /// Ordered graph outputs (read-only). Mutate via [`Self::add_output`],
    /// [`Self::insert_output`], [`Self::remove_output`], [`Self::retain_outputs`],
    /// or [`Self::set_outputs`] so [`Value::is_graph_output`] stays in sync.
    #[inline]
    pub fn outputs(&self) -> &[ValueId] {
        &self.outputs
    }

    /// Dense initializer defaults keyed by [`ValueId`] (read-only).
    #[inline]
    pub fn initializers(&self) -> &HashMap<ValueId, WeightRef> {
        &self.initializers
    }

    /// Sparse initializer declarations keyed by [`ValueId`] (read-only).
    #[inline]
    pub fn sparse_initializers(&self) -> &HashMap<ValueId, crate::onnx::SparseTensorProto> {
        &self.sparse_initializers
    }

    /// Look up a dense initializer by value id.
    #[inline]
    pub fn initializer(&self, value: ValueId) -> Option<&WeightRef> {
        self.initializers.get(&value)
    }

    /// Mutably borrow an existing dense initializer's [`WeightRef`] in place
    /// (for rebinding storage descriptors without altering membership).
    #[inline]
    pub fn initializer_mut(&mut self, value: ValueId) -> Option<&mut WeightRef> {
        self.initializers.get_mut(&value)
    }

    /// Iterate mutably over existing dense initializers (for storage rebinding
    /// without inserting or removing keys).
    #[inline]
    pub fn initializers_mut(&mut self) -> impl Iterator<Item = (ValueId, &mut WeightRef)> + '_ {
        self.initializers.iter_mut().map(|(&id, w)| (id, w))
    }

    /// Look up a sparse initializer by value id.
    #[inline]
    pub fn sparse_initializer(&self, value: ValueId) -> Option<&crate::onnx::SparseTensorProto> {
        self.sparse_initializers.get(&value)
    }

    /// Register `value` as a graph input.
    pub fn add_input(&mut self, value: ValueId) {
        self.value_raw_mut(value).is_graph_input = true;
        self.inputs.push(value);
        debug_assert!(self.value(value).is_graph_input);
    }

    /// Insert `value` into the ordered graph inputs.
    pub fn insert_input(&mut self, index: usize, value: ValueId) {
        assert!(
            index <= self.inputs.len(),
            "insert_input: index {index} out of bounds for {} inputs",
            self.inputs.len()
        );
        self.value_raw_mut(value).is_graph_input = true;
        self.inputs.insert(index, value);
        debug_assert!(self.value(value).is_graph_input);
    }

    /// Register `value` as a graph output.
    pub fn add_output(&mut self, value: ValueId) {
        self.value_raw_mut(value).is_graph_output = true;
        self.outputs.push(value);
        debug_assert!(self.value(value).is_graph_output);
    }

    /// Insert `value` into the ordered graph outputs.
    pub fn insert_output(&mut self, index: usize, value: ValueId) {
        assert!(
            index <= self.outputs.len(),
            "insert_output: index {index} out of bounds for {} outputs",
            self.outputs.len()
        );
        self.value_raw_mut(value).is_graph_output = true;
        self.outputs.insert(index, value);
        debug_assert!(self.value(value).is_graph_output);
    }

    /// Remove one ordered graph input.
    pub fn remove_input(&mut self, index: usize) -> ValueId {
        let value = self.inputs.remove(index);
        if !self.inputs.contains(&value) {
            self.value_raw_mut(value).is_graph_input = false;
        }
        debug_assert_eq!(
            self.value(value).is_graph_input,
            self.inputs.contains(&value)
        );
        value
    }

    /// Remove one ordered graph output.
    pub fn remove_output(&mut self, index: usize) -> ValueId {
        let value = self.outputs.remove(index);
        if !self.outputs.contains(&value) {
            self.value_raw_mut(value).is_graph_output = false;
        }
        debug_assert_eq!(
            self.value(value).is_graph_output,
            self.outputs.contains(&value)
        );
        value
    }

    /// Retain only graph inputs matching `keep`, keeping [`Value::is_graph_input`]
    /// synchronized even if `keep` panics.
    pub fn retain_inputs(&mut self, mut keep: impl FnMut(ValueId) -> bool) {
        let retained: Vec<ValueId> = self
            .inputs
            .iter()
            .copied()
            .filter(|&value| keep(value))
            .collect();
        self.set_inputs(retained);
    }

    /// Retain only graph outputs matching `keep`, keeping [`Value::is_graph_output`]
    /// synchronized even if `keep` panics.
    pub fn retain_outputs(&mut self, mut keep: impl FnMut(ValueId) -> bool) {
        let retained: Vec<ValueId> = self
            .outputs
            .iter()
            .copied()
            .filter(|&value| keep(value))
            .collect();
        self.set_outputs(retained);
    }

    /// Replace the complete ordered graph-input list.
    pub fn set_inputs(&mut self, inputs: Vec<ValueId>) {
        for &value in &inputs {
            assert!(
                self.values.contains(value),
                "set_inputs: value id {value:?} not live in graph"
            );
        }
        for value in self.inputs.drain(..) {
            if let Some(metadata) = self.values.get_mut(value) {
                metadata.is_graph_input = false;
            }
        }
        for &value in &inputs {
            self.value_raw_mut(value).is_graph_input = true;
        }
        self.inputs = inputs;
        debug_assert!(
            self.inputs
                .iter()
                .all(|&value| self.value(value).is_graph_input)
        );
    }

    /// Replace the complete ordered graph-output list.
    pub fn set_outputs(&mut self, outputs: Vec<ValueId>) {
        for &value in &outputs {
            assert!(
                self.values.contains(value),
                "set_outputs: value id {value:?} not live in graph"
            );
        }
        for value in self.outputs.drain(..) {
            if let Some(metadata) = self.values.get_mut(value) {
                metadata.is_graph_output = false;
            }
        }
        for &value in &outputs {
            self.value_raw_mut(value).is_graph_output = true;
        }
        self.outputs = outputs;
        debug_assert!(
            self.outputs
                .iter()
                .all(|&value| self.value(value).is_graph_output)
        );
    }

    /// Attach initializer weights to `value`.
    pub fn set_initializer(&mut self, value: ValueId, weight: WeightRef) {
        assert!(
            self.values.contains(value),
            "set_initializer: value id {value:?} not live in graph"
        );
        self.sparse_initializers.remove(&value);
        self.initializers.insert(value, weight);
        // A default is not a proof of an overridable input's runtime shape.
        if self.is_constant_initializer(value) {
            let weight = &self.initializers[&value];
            if let Some(metadata) = self.values.get_mut(value) {
                // Preserve existing facts so validation can still diagnose a
                // conflicting declaration rather than laundering it through
                // the initializer's metadata.
                let dtype = if metadata.tensor_type_known {
                    metadata.dtype()
                } else {
                    weight.dtype()
                };
                let shape = if metadata.tensor_shape_known {
                    metadata.shape().to_vec()
                } else {
                    crate::static_shape(weight.dims().iter().copied())
                };
                metadata.set_tensor_facts(dtype, shape);
            }
        }
    }

    /// Attach a sparse initializer to `value`, removing any dense initializer on
    /// the same value to preserve dense/sparse mutual exclusion.
    pub fn set_sparse_initializer(
        &mut self,
        value: ValueId,
        tensor: crate::onnx::SparseTensorProto,
    ) {
        assert!(
            self.values.contains(value),
            "set_sparse_initializer: value id {value:?} not live in graph"
        );
        self.initializers.remove(&value);
        self.sparse_initializers.insert(value, tensor);
    }

    /// Remove and return a dense initializer for `value`, if present.
    pub fn remove_initializer(&mut self, value: ValueId) -> Option<WeightRef> {
        self.initializers.remove(&value)
    }

    /// Remove and return a sparse initializer for `value`, if present.
    pub fn remove_sparse_initializer(
        &mut self,
        value: ValueId,
    ) -> Option<crate::onnx::SparseTensorProto> {
        self.sparse_initializers.remove(&value)
    }

    /// Retain only dense initializers matching `keep`.
    pub fn retain_initializers(&mut self, keep: impl FnMut(&ValueId, &mut WeightRef) -> bool) {
        self.initializers.retain(keep);
    }

    /// Retain only sparse initializers matching `keep`.
    pub fn retain_sparse_initializers(
        &mut self,
        keep: impl FnMut(&ValueId, &mut crate::onnx::SparseTensorProto) -> bool,
    ) {
        self.sparse_initializers.retain(keep);
    }

    /// Remove all dense initializers.
    pub fn clear_initializers(&mut self) {
        self.initializers.clear();
    }

    /// Whether a value has a dense or sparse initializer default.
    pub fn is_initializer(&self, value: ValueId) -> bool {
        self.initializers.contains_key(&value) || self.sparse_initializers.contains_key(&value)
    }

    /// Before IR 4, initializer inputs are immutable. Later initializer inputs
    /// are overridable defaults; an unknown version uses that conservative rule.
    pub fn is_constant_initializer(&self, value: ValueId) -> bool {
        self.is_initializer(value)
            && (self.ir_version.is_some_and(|version| version < 4) || !self.inputs.contains(&value))
    }

    /// Modern initializer-backed inputs are caller-overridable defaults.
    /// Legacy (IR < 4) initializer/input overlap remains immutable.
    pub fn overridable_initializer_inputs(&self) -> impl Iterator<Item = ValueId> + '_ {
        self.inputs
            .iter()
            .copied()
            .filter(|&value| self.is_initializer(value) && !self.is_constant_initializer(value))
    }

    // === Traversal ===

    /// Direct predecessors: nodes that produce this node's inputs.
    pub fn predecessors(&self, node: NodeId) -> Vec<NodeId> {
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        for v in self.node(node).input_values() {
            if let Some(val) = self.values.get(v)
                && let Some(prod) = val.producer
                && seen.insert(prod)
            {
                out.push(prod);
            }
        }
        out.sort_unstable_by_key(|node| node.0);
        out
    }

    /// Direct successors: nodes that consume this node's outputs.
    pub fn successors(&self, node: NodeId) -> Vec<NodeId> {
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        for v in self.node(node).output_values() {
            if let Some(val) = self.values.get(v) {
                for c in val.consumers.nodes() {
                    if seen.insert(c) {
                        out.push(c);
                    }
                }
            }
        }
        out.sort_unstable_by_key(|node| node.0);
        out
    }

    /// All nodes that lie on a path between `inputs` and `outputs`.
    ///
    /// Walks backwards from `outputs` via producer edges, stopping at any value
    /// in `inputs`. Used to extract subgraphs for EP capability claims (§3.4).
    pub fn nodes_between(&self, inputs: &[ValueId], outputs: &[ValueId]) -> Vec<NodeId> {
        let boundary: HashSet<ValueId> = inputs.iter().copied().collect();
        let mut nodes = Vec::new();
        let mut seen_nodes = HashSet::new();
        let mut seen_values = HashSet::new();
        let mut stack: Vec<ValueId> = outputs.to_vec();
        while let Some(v) = stack.pop() {
            if boundary.contains(&v) || !seen_values.insert(v) {
                continue;
            }
            let Some(val) = self.values.get(v) else {
                continue;
            };
            if let Some(prod) = val.producer {
                if seen_nodes.insert(prod) {
                    nodes.push(prod);
                }
                for iv in self.node(prod).input_values() {
                    stack.push(iv);
                }
            }
        }
        nodes
    }

    /// Names this graph and its nested bodies read from an enclosing lexical scope.
    /// Formal inputs, dense/sparse initializers and local producers shadow outer names.
    pub fn required_outer_names(&self) -> HashSet<String> {
        // Postorder worklist avoids consuming the Rust stack for nested graphs.
        // Graph addresses are identity keys only; no pointer is dereferenced.
        let mut work = vec![(self, false)];
        let mut completed: HashMap<*const Graph, HashSet<String>> = HashMap::new();
        while let Some((graph, visited)) = work.pop() {
            if !visited {
                work.push((graph, true));
                work.extend(graph.subgraphs.values().map(|body| (body, false)));
                continue;
            }
            let formal: HashSet<ValueId> = graph.inputs.iter().copied().collect();
            let local_names: HashSet<&str> = graph
                .values
                .iter()
                .filter_map(|(_, value)| value.name.as_deref())
                .collect();
            let mut required = HashSet::new();
            for (id, value) in graph.values.iter() {
                if value.producer.is_none()
                    && !formal.contains(&id)
                    && !graph.is_initializer(id)
                    && let Some(name) = &value.name
                {
                    required.insert(name.clone());
                }
            }
            for body in graph.subgraphs.values() {
                if let Some(names) = completed.remove(&(body as *const Graph)) {
                    required.extend(
                        names
                            .into_iter()
                            .filter(|name| !local_names.contains(name.as_str())),
                    );
                }
            }
            completed.insert(graph as *const Graph, required);
        }
        completed
            .remove(&(self as *const Graph))
            .unwrap_or_default()
    }

    /// Implicit lexical dependencies, separate from positional operator inputs.
    /// Results are deduplicated and ordered by value ID. An ancestor-only name
    /// is propagated by `required_outer_names`, rather than fabricated locally.
    pub fn captured_inputs_by_node(&self) -> HashMap<NodeId, Vec<ValueId>> {
        if self.subgraphs.is_empty() {
            return HashMap::new();
        }
        let names: HashMap<&str, ValueId> = self
            .values
            .iter()
            .filter_map(|(id, value)| value.name.as_deref().map(|name| (name, id)))
            .collect();
        let mut captured: HashMap<NodeId, Vec<ValueId>> = HashMap::new();
        for ((owner, _), body) in &self.subgraphs {
            for name in body.required_outer_names() {
                if let Some(&id) = names.get(name.as_str()) {
                    captured.entry(*owner).or_default().push(id);
                }
            }
        }
        for values in captured.values_mut() {
            values.sort_unstable_by_key(|id| id.0);
            values.dedup();
        }
        captured
    }

    ///
    /// Topological order, including implicit lexical dependencies, via Kahn's algorithm.
    /// Ties are broken by ascending [`NodeId`] for deterministic output.
    /// Returns [`GraphError::CycleDetected`] if the graph has a cycle.
    pub fn topological_order(&self) -> Result<Vec<NodeId>, GraphError> {
        self.topological_order_with_captured_inputs(&self.captured_inputs_by_node())
    }

    /// Order using explicit lexical dependencies from the caller's graph view.
    ///
    /// This replaces automatic capture discovery from `subgraphs`, allowing a
    /// borrowed view to resolve inline bodies and indexed overrides without
    /// cloning the graph. Positional inputs always remain dependencies. Capture
    /// values and owners must belong to this graph, just like positional edges.
    pub fn topological_order_with_captured_inputs(
        &self,
        captures: &HashMap<NodeId, Vec<ValueId>>,
    ) -> Result<Vec<NodeId>, GraphError> {
        const VACANT: usize = usize::MAX;
        let mut in_degree = vec![VACANT; self.nodes.capacity()];
        let mut adj = vec![Vec::<NodeId>::new(); self.nodes.capacity()];
        for node in self.nodes.keys() {
            in_degree[node.0 as usize] = 0;
        }

        for (nid, node) in self.nodes.iter() {
            for v in node
                .input_values()
                .chain(captures.get(&nid).into_iter().flatten().copied())
            {
                if let Some(val) = self.values.get(v)
                    && let Some(prod) = val.producer
                    && self.nodes.contains(prod)
                {
                    adj[prod.0 as usize].push(nid);
                    in_degree[nid.0 as usize] += 1;
                }
            }
        }

        // Min-heap on raw id for deterministic ordering.
        let mut ready: BinaryHeap<std::cmp::Reverse<u32>> = in_degree
            .iter()
            .enumerate()
            .filter(|(_, degree)| **degree == 0)
            .map(|(raw, _)| std::cmp::Reverse(raw as u32))
            .collect();

        let mut order = Vec::with_capacity(self.nodes.len());
        while let Some(std::cmp::Reverse(raw)) = ready.pop() {
            let nid = NodeId(raw);
            order.push(nid);
            for &successor in &adj[raw as usize] {
                let degree = &mut in_degree[successor.0 as usize];
                *degree -= 1;
                if *degree == 0 {
                    ready.push(std::cmp::Reverse(successor.0));
                }
            }
        }

        if order.len() != self.nodes.len() {
            return Err(GraphError::CycleDetected);
        }
        Ok(order)
    }

    // === Mutation API ===

    /// Canonicalize the default ONNX operator domain to `""` throughout this
    /// graph (nodes, opset-import keys) and recursively in every subgraph.
    ///
    /// After this pass the graph satisfies the post-load invariant: the default
    /// domain is always the empty string; `"ai.onnx"` never appears. The loader
    /// establishes this at proto-materialization time; this method lets
    /// programmatic graph builders reach the same canonical form before session
    /// construction. See [`crate::normalize_domain`].
    pub fn normalize_domains(&mut self) {
        for node in self.nodes.values_mut() {
            if node.domain == crate::AI_ONNX_DOMAIN {
                node.domain.clear();
            }
        }
        if let Some(version) = self.opset_imports.remove(crate::AI_ONNX_DOMAIN) {
            let entry = self.opset_imports.entry(String::new()).or_insert(version);
            *entry = (*entry).max(version);
        }
        for subgraph in self.subgraphs.values_mut() {
            subgraph.normalize_domains();
        }
    }

    /// Insert a node, wiring its producer/consumer edges. The node's `id`
    /// field is overwritten with the freshly allocated [`NodeId`].
    pub fn insert_node(&mut self, mut node: Node) -> NodeId {
        self.bind_required_artifact(&mut node);
        let id = self.nodes.insert_with(|nid| {
            let mut node = node;
            node.id = nid;
            node
        });
        self.connect_edges(id);
        id
    }

    fn bind_required_artifact(&mut self, node: &mut Node) {
        if node.requires_runtime_artifact() {
            node.bind_required_artifact(
                self.runtime_artifact_issuer
                    .get_or_insert_with(Default::default),
            );
        }
    }

    /// Whether this exact live node carries a required artifact from this graph's issuer.
    pub fn owns_required_runtime_artifact(&self, node: &Node) -> bool {
        self.runtime_artifact_issuer.as_ref().is_some_and(|issuer| {
            self.try_node(node.id()).is_some_and(|live| {
                std::ptr::eq(live, node) && live.required_runtime_artifact_is_bound_to(issuer)
            })
        })
    }

    /// Remove a node, disconnecting its edges. Output values left with no
    /// consumers (and not graph I/O or initializers) are deleted.
    pub fn remove_node(&mut self, id: NodeId) {
        if !self.nodes.contains(id) {
            return;
        }
        self.disconnect_edges(id);
        let outputs: Vec<_> = self.node(id).output_values().collect();
        self.nodes.remove(id);
        // Executable bodies belong to this node, never to a future node that
        // happens to reuse its arena slot.
        self.subgraphs.retain(|(owner, _), _| *owner != id);
        for v in outputs {
            self.gc_value_if_orphan(v);
        }
    }

    /// Remove nodes in slice order.
    ///
    /// Each input edge is removed directly by `(NodeId, input_index)`, so this
    /// remains linear in the number of removed edges even for a high-fanout
    /// shared value.
    pub fn remove_nodes(&mut self, ids: &[NodeId]) {
        for &id in ids {
            self.remove_node(id);
        }
    }

    /// Replace disjoint node groups with one node each while updating shared
    /// producer/consumer metadata in a batch.
    ///
    /// Each group is semantically equivalent to calling [`Graph::remove_node`]
    /// for its IDs in slice order and then [`Graph::insert_node`] for the
    /// replacement. In particular, replacement IDs and orphan-value collection
    /// match that sequential operation. `graph_outputs` is retained for API
    /// compatibility and checked against the per-value membership invariant in
    /// debug builds.
    pub fn replace_node_groups(
        &mut self,
        groups: Vec<(Vec<NodeId>, Node)>,
        graph_outputs: &HashSet<ValueId>,
    ) -> Vec<NodeId> {
        debug_assert_eq!(
            graph_outputs,
            &self.outputs.iter().copied().collect::<HashSet<_>>()
        );
        let mut removed_nodes = HashSet::new();
        for (node_ids, _) in &groups {
            assert!(
                !node_ids.is_empty(),
                "replace_node_groups: group must not be empty"
            );
            for &id in node_ids {
                assert!(
                    self.nodes.contains(id),
                    "replace_node_groups: node id not live"
                );
                assert!(
                    removed_nodes.insert(id),
                    "replace_node_groups: groups must be disjoint"
                );
            }
        }

        let mut inserted = Vec::with_capacity(groups.len());
        for (node_ids, replacement) in groups {
            for id in node_ids {
                self.remove_node(id);
            }
            inserted.push(self.insert_node(replacement));
        }

        inserted
    }

    /// Replace node `old` in place with `new`, preserving the [`NodeId`].
    ///
    /// The old node's edges are disconnected and the new node's edges are
    /// connected. Values that were outputs of `old` but not of `new` are left
    /// in place (producer cleared); the caller may prune them.
    pub fn replace_node(&mut self, old: NodeId, mut new: Node) -> NodeId {
        assert!(self.nodes.contains(old), "replace_node: old id not live");
        self.bind_required_artifact(&mut new);
        self.disconnect_edges(old);
        {
            let slot = self.nodes.get_mut(old).expect("old live");
            new.id = old;
            *slot = new;
        }
        self.connect_edges(old);
        old
    }

    /// Splice `new_node` onto the edge feeding out of `value`:
    /// `producer(value) → [new_node] → consumers(value)`.
    ///
    /// `new_node`'s single input becomes `value`, and it produces a fresh value
    /// that replaces `value` in all of `value`'s original consumers.
    pub fn insert_on_edge(&mut self, value: ValueId, new_node: Node) -> NodeId {
        let (dtype, shape) = {
            let v = self.value(value);
            (v.dtype(), v.shape().to_vec())
        };
        let new_value = self.create_value(dtype, shape);
        // Redirect existing consumers onto the new value first (before the new
        // node itself becomes a consumer of `value`).
        self.replace_all_uses(value, new_value);

        let mut new_node = new_node;
        new_node.inputs = vec![Some(value)];
        new_node.outputs = vec![Some(new_value)];
        self.insert_node(new_node)
    }

    /// Replace one node input and update both values' consumer sets.
    ///
    /// This is constant-time on average for edge metadata. `None` disconnects
    /// the slot and is used by node removal.
    pub fn replace_input(
        &mut self,
        node: NodeId,
        input_index: usize,
        new_value: Option<ValueId>,
    ) -> Option<ValueId> {
        assert!(self.nodes.contains(node), "replace_input: node id not live");
        assert!(
            input_index < self.node(node).inputs.len(),
            "replace_input: input index out of bounds"
        );
        if let Some(value) = new_value {
            assert!(
                self.values.contains(value),
                "replace_input: value id not live"
            );
        }

        let old_value = self.node(node).inputs[input_index];
        if old_value == new_value {
            return old_value;
        }
        if let Some(value) = old_value
            && let Some(meta) = self.values.get_mut(value)
        {
            let removed = meta.consumers.remove(node, input_index as u32);
            debug_assert!(removed, "old input edge must be present");
        }
        self.nodes.get_mut(node).expect("node live").inputs[input_index] = new_value;
        if let Some(value) = new_value {
            self.value_raw_mut(value)
                .consumers
                .insert(node, input_index as u32);
        }
        old_value
    }

    /// Append one positional input slot to `node` and wire its consumer link.
    pub fn push_input(&mut self, node: NodeId, value: Option<ValueId>) -> usize {
        assert!(self.nodes.contains(node), "push_input: node id not live");
        if let Some(value) = value {
            assert!(self.values.contains(value), "push_input: value id not live");
        }
        let inputs = &mut self.nodes.get_mut(node).expect("node live").inputs;
        let index = inputs.len();
        inputs.push(value);
        if let Some(value) = value {
            self.value_raw_mut(value)
                .consumers
                .insert(node, index as u32);
        }
        index
    }

    /// Truncate `node`'s positional input slots to `len`, disconnecting any
    /// dropped consumer edges.
    pub fn truncate_inputs(&mut self, node: NodeId, len: usize) {
        assert!(
            self.nodes.contains(node),
            "truncate_inputs: node id not live"
        );
        let dropped: Vec<(usize, Option<ValueId>)> = {
            let inputs = &mut self.nodes.get_mut(node).expect("node live").inputs;
            if len >= inputs.len() {
                return;
            }
            inputs
                .drain(len..)
                .enumerate()
                .map(|(offset, slot)| (len + offset, slot))
                .collect()
        };
        for (idx, value) in dropped {
            if let Some(value) = value
                && let Some(meta) = self.values.get_mut(value)
            {
                meta.consumers.remove(node, idx as u32);
            }
        }
    }

    /// Resize `node`'s positional input slots to `len`, padding with `None` or
    /// disconnecting truncated slots.
    pub fn resize_inputs(&mut self, node: NodeId, len: usize) {
        assert!(self.nodes.contains(node), "resize_inputs: node id not live");
        let current = self.node(node).inputs.len();
        if len < current {
            self.truncate_inputs(node, len);
        } else if len > current {
            self.nodes
                .get_mut(node)
                .expect("node live")
                .inputs
                .resize(len, None);
        }
    }

    /// Replace all positional input slots of `node` atomically, keeping value
    /// consumer sets consistent. Tolerates dangling old slots so callers can
    /// repair a malformed node without panicking mid-update.
    pub fn set_node_inputs(&mut self, node: NodeId, inputs: Vec<Option<ValueId>>) {
        assert!(
            self.nodes.contains(node),
            "set_node_inputs: node id not live"
        );
        for value in inputs.iter().flatten() {
            assert!(
                self.values.contains(*value),
                "set_node_inputs: value id {value:?} not live"
            );
        }
        let old_inputs = std::mem::replace(
            &mut self.nodes.get_mut(node).expect("node live").inputs,
            inputs,
        );
        for (idx, value) in old_inputs.into_iter().enumerate() {
            if let Some(value) = value
                && let Some(meta) = self.values.get_mut(value)
            {
                meta.consumers.remove(node, idx as u32);
            }
        }
        let new_inputs = self.node(node).inputs.clone();
        for (idx, value) in new_inputs.into_iter().enumerate() {
            if let Some(value) = value {
                self.values
                    .get_mut(value)
                    .expect("validated live")
                    .consumers
                    .insert(node, idx as u32);
            }
        }
    }

    /// Append one positional output slot to `node` and wire [`Value::producer`].
    pub fn push_output(&mut self, node: NodeId, value: Option<ValueId>) -> usize {
        assert!(self.nodes.contains(node), "push_output: node id not live");
        if let Some(value) = value {
            assert!(
                self.values.contains(value),
                "push_output: value id not live"
            );
            assert!(
                self.value(value).producer.is_none(),
                "push_output: value {value:?} already has a producer ({:?}); SSA values must have at most one producer",
                self.value(value).producer
            );
        }
        let outputs = &mut self.nodes.get_mut(node).expect("node live").outputs;
        let index = outputs.len();
        outputs.push(value);
        if let Some(value) = value {
            self.values.get_mut(value).expect("validated live").producer = Some(node);
        }
        index
    }

    /// Replace all positional output slots of `node` atomically, keeping
    /// [`Value::producer`] consistent and rejecting duplicate SSA output ids.
    pub fn set_node_outputs(&mut self, node: NodeId, outputs: Vec<Option<ValueId>>) {
        assert!(
            self.nodes.contains(node),
            "set_node_outputs: node id not live"
        );
        let mut seen = HashSet::with_capacity(outputs.len());
        for value in outputs.iter().flatten() {
            assert!(
                seen.insert(*value),
                "set_node_outputs: duplicate output value {value:?}; SSA values must be defined once"
            );
            assert!(
                self.values.contains(*value),
                "set_node_outputs: value id {value:?} not live"
            );
            let producer = self.value(*value).producer;
            assert!(
                producer.is_none() || producer == Some(node),
                "set_node_outputs: value {value:?} already has another producer ({producer:?})"
            );
        }
        let old_outputs = std::mem::replace(
            &mut self.nodes.get_mut(node).expect("node live").outputs,
            outputs,
        );
        for old in old_outputs.into_iter().flatten() {
            if !self.node(node).outputs.contains(&Some(old))
                && let Some(meta) = self.values.get_mut(old)
                && meta.producer == Some(node)
            {
                meta.producer = None;
            }
        }
        let new_outputs = self.node(node).outputs.clone();
        for value in new_outputs.into_iter().flatten() {
            self.values.get_mut(value).expect("validated live").producer = Some(node);
        }
    }

    /// Replace one node output slot and keep [`Value::producer`] consistent.
    ///
    /// Clears the old value's producer when it points to `node` (and no other
    /// output slot on `node` still produces it) and sets the new value's
    /// producer to `Some(node)`.
    pub fn replace_output(
        &mut self,
        node: NodeId,
        output_index: usize,
        new_value: Option<ValueId>,
    ) -> Option<ValueId> {
        assert!(
            self.nodes.contains(node),
            "replace_output: node id not live"
        );
        assert!(
            output_index < self.node(node).outputs.len(),
            "replace_output: output index out of bounds"
        );
        if let Some(value) = new_value {
            assert!(
                self.values.contains(value),
                "replace_output: value id not live"
            );
        }

        let old_value = self.node(node).outputs[output_index];
        if old_value == new_value {
            return old_value;
        }
        if let Some(value) = new_value {
            assert!(
                self.value(value).producer.is_none(),
                "replace_output: replacement value {value:?} already has a producer ({:?}); SSA values must have at most one producer",
                self.value(value).producer
            );
        }
        self.nodes.get_mut(node).expect("node live").outputs[output_index] = new_value;
        if let Some(old) = old_value
            && !self.node(node).outputs.contains(&Some(old))
            && let Some(meta) = self.values.get_mut(old)
            && meta.producer == Some(node)
        {
            meta.producer = None;
        }
        if let Some(value) = new_value {
            self.value_raw_mut(value).producer = Some(node);
        }
        old_value
    }

    /// Truncate `node`'s positional output slots to `len`, clearing
    /// [`Value::producer`] on any dropped outputs.
    pub fn truncate_outputs(&mut self, node: NodeId, len: usize) {
        assert!(
            self.nodes.contains(node),
            "truncate_outputs: node id not live"
        );
        let dropped: Vec<Option<ValueId>> = {
            let outputs = &mut self.nodes.get_mut(node).expect("node live").outputs;
            if len >= outputs.len() {
                return;
            }
            outputs.drain(len..).collect()
        };
        for value in dropped.into_iter().flatten() {
            if !self.node(node).outputs.contains(&Some(value))
                && let Some(meta) = self.values.get_mut(value)
                && meta.producer == Some(node)
            {
                meta.producer = None;
            }
        }
    }

    /// Replace every use of `old_value` with `new_value` in consumer nodes and
    /// in the graph output list, moving consumer edges accordingly.
    pub fn replace_all_uses(&mut self, old_value: ValueId, new_value: ValueId) {
        if old_value == new_value {
            return;
        }
        let uses = match self.values.get(old_value) {
            Some(value) => value.consumers.uses(),
            None => return,
        };
        for (node, input_index) in uses {
            if self.nodes.contains(node) {
                self.replace_input(node, input_index as usize, Some(new_value));
            }
        }
        if self.value(old_value).is_graph_output {
            let mut outputs = self.outputs.clone();
            for output in &mut outputs {
                if *output == old_value {
                    *output = new_value;
                }
            }
            self.set_outputs(outputs);
        }
    }

    // === Validation ===

    /// Verify structural invariants (§3.3). Returns every defect found.
    pub fn validate(&self) -> Result<(), Vec<GraphError>> {
        let mut errors = Vec::new();
        let graph_inputs: HashSet<_> = self.inputs.iter().copied().collect();
        let graph_outputs: HashSet<_> = self.outputs.iter().copied().collect();
        for (value, metadata) in self.values.iter() {
            debug_assert_eq!(
                metadata.is_graph_input,
                graph_inputs.contains(&value),
                "graph-input membership flag drifted for {value:?}"
            );
            debug_assert_eq!(
                metadata.is_graph_output,
                graph_outputs.contains(&value),
                "graph-output membership flag drifted for {value:?}"
            );
        }

        // 1. Node edges reference live values; collect produced values.
        let mut produced: HashMap<ValueId, NodeId> = HashMap::new();
        for (nid, node) in self.nodes.iter() {
            for (input_index, input) in node.inputs.iter().enumerate() {
                if let Some(value) = input {
                    if !self.values.contains(*value) {
                        errors.push(GraphError::DanglingValue(*value));
                    } else if !self
                        .value(*value)
                        .consumers
                        .contains(nid, input_index as u32)
                    {
                        errors.push(GraphError::ConsumerLinkMismatch(*value));
                    }
                }
            }
            for v in node.output_values() {
                if !self.values.contains(v) {
                    errors.push(GraphError::DanglingValue(v));
                    continue;
                }
                if produced.insert(v, nid).is_some() {
                    errors.push(GraphError::DuplicateOutput(v));
                }
            }
        }

        // 2/3. Producer/consumer link consistency.
        for (vid, val) in self.values.iter() {
            if let Some(p) = val.producer {
                if !self.nodes.contains(p) {
                    errors.push(GraphError::DanglingNode(p));
                } else if !self.node(p).outputs.contains(&Some(vid)) {
                    errors.push(GraphError::ProducerLinkMismatch(vid));
                }
            }
            for (consumer, input_index) in val.consumers.uses() {
                if !self.nodes.contains(consumer) {
                    errors.push(GraphError::DanglingNode(consumer));
                } else if self.node(consumer).inputs.get(input_index as usize) != Some(&Some(vid)) {
                    errors.push(GraphError::ConsumerLinkMismatch(vid));
                }
            }
        }

        // 4. Graph inputs must be sources.
        for &inp in &self.inputs {
            if let Some(val) = self.values.get(inp) {
                if val.producer.is_some() {
                    errors.push(GraphError::InputHasProducer(inp));
                }
                debug_assert!(val.is_graph_input);
            } else {
                errors.push(GraphError::DanglingValue(inp));
            }
        }

        // 5. Graph outputs must be produced (unless they are graph inputs or
        //    initializers passed straight through).
        for &out in &self.outputs {
            match self.values.get(out) {
                Some(val) => {
                    debug_assert!(val.is_graph_output);
                    let is_source = val.is_graph_input || self.is_initializer(out);
                    if val.producer.is_none() && !is_source {
                        errors.push(GraphError::MissingProducer(out));
                    }
                }
                None => errors.push(GraphError::DanglingValue(out)),
            }
        }

        // 5b. Initializer keys must reference live values.
        for &vid in self
            .initializers
            .keys()
            .chain(self.sparse_initializers.keys())
        {
            if !self.values.contains(vid) {
                errors.push(GraphError::DanglingValue(vid));
            }
        }

        // 6. No cycles.
        if let Err(e) = self.topological_order() {
            errors.push(e);
        }

        // 7. Opset imports must have non-zero versions.
        for (domain, &version) in &self.opset_imports {
            if version == 0 {
                errors.push(GraphError::InvalidOpsetImport {
                    domain: domain.clone(),
                    version,
                });
            }
        }

        // 8. Subgraphs must belong to live owner nodes and validate recursively.
        for ((owner, _), sub) in &self.subgraphs {
            if !self.nodes.contains(*owner) {
                errors.push(GraphError::DanglingNode(*owner));
            }
            if let Err(mut sub_errors) = sub.validate() {
                errors.append(&mut sub_errors);
            }
        }

        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors)
        }
    }

    // === Private edge maintenance ===

    /// Wire a live node's edges into its input/output values.
    fn connect_edges(&mut self, id: NodeId) {
        let inputs = self.node(id).inputs.clone();
        let outputs = self.node(id).outputs.clone();
        for (input_index, input) in inputs.into_iter().enumerate() {
            if let Some(value) = input
                && let Some(metadata) = self.values.get_mut(value)
            {
                metadata.consumers.insert(id, input_index as u32);
            }
        }
        for v in outputs.into_iter().flatten() {
            if let Some(val) = self.values.get_mut(v) {
                val.producer = Some(id);
            }
        }
    }

    /// Remove a live node's edges from its input/output values, without
    /// deleting the values or the node itself.
    fn disconnect_edges(&mut self, id: NodeId) {
        let input_count = self.node(id).inputs.len();
        let outputs = self.node(id).outputs.clone();
        for input_index in 0..input_count {
            self.replace_input(id, input_index, None);
        }
        for v in outputs.into_iter().flatten() {
            if let Some(val) = self.values.get_mut(v)
                && val.producer == Some(id)
            {
                val.producer = None;
            }
        }
    }

    /// Delete `value` if it has no producer, no consumers, and is not part of
    /// the graph's I/O or initializers.
    ///
    /// Clears the value's entries in the unknown-type/shape sets so a later
    /// arena slot reuse does not inherit stale "unknown" flags.
    pub fn gc_value_if_orphan(&mut self, value: ValueId) {
        let orphan = match self.values.get(value) {
            Some(v) => {
                v.producer.is_none()
                    && v.consumers.is_empty()
                    && !v.is_graph_input
                    && !v.is_graph_output
                    && !self.is_initializer(value)
            }
            None => false,
        };
        if orphan {
            self.values.remove(value);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape::static_shape;
    use crate::tensor::TensorData;

    fn assert_graphs_identical(
        mut batched: Graph,
        mut sequential: Graph,
        node_probes: usize,
        value_probes: usize,
        trial: usize,
    ) {
        assert_eq!(
            format!("{batched:#?}"),
            format!("{sequential:#?}"),
            "graph mismatch on randomized trial {trial}"
        );

        // Arena free-list order is observable through subsequently allocated
        // IDs, so exhaust the recycled slots as part of the equivalence check.
        for _ in 0..node_probes {
            let batched_id =
                batched.insert_node(Node::new(NodeId(0), "Probe", Vec::new(), Vec::new()));
            let sequential_id =
                sequential.insert_node(Node::new(NodeId(0), "Probe", Vec::new(), Vec::new()));
            assert_eq!(
                batched_id, sequential_id,
                "node arena mismatch on randomized trial {trial}"
            );
        }
        for _ in 0..value_probes {
            let batched_id = batched.create_value(DataType::Float32, static_shape([1]));
            let sequential_id = sequential.create_value(DataType::Float32, static_shape([1]));
            assert_eq!(
                batched_id, sequential_id,
                "value arena mismatch on randomized trial {trial}"
            );
        }
    }

    struct TestRng(u64);

    impl TestRng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn usize(&mut self, upper: usize) -> usize {
            (self.next() as usize) % upper
        }
    }

    fn reference_remove_node(graph: &mut Graph, id: NodeId) {
        if !graph.nodes.contains(id) {
            return;
        }
        let (inputs, outputs) = {
            let node = graph.node(id);
            (
                node.input_values().collect::<Vec<_>>(),
                node.outputs.clone(),
            )
        };
        let unique_inputs: HashSet<_> = inputs.into_iter().collect();
        for value in unique_inputs {
            if let Some(metadata) = graph.values.get_mut(value) {
                for (consumer, input_index) in metadata.consumers.uses() {
                    if consumer == id {
                        metadata.consumers.remove(consumer, input_index);
                    }
                }
            }
        }
        for value in outputs.iter().flatten().copied() {
            if let Some(metadata) = graph.values.get_mut(value)
                && metadata.producer == Some(id)
            {
                metadata.producer = None;
            }
        }
        graph.nodes.remove(id);
        for value in outputs.into_iter().flatten() {
            let orphan = graph.values.get(value).is_some_and(|metadata| {
                metadata.producer.is_none()
                    && metadata.consumers.is_empty()
                    && !graph.inputs.contains(&value)
                    && !graph.outputs.contains(&value)
                    && !graph.is_initializer(value)
            });
            if orphan {
                graph.values.remove(value);
            }
        }
    }

    #[test]
    fn supplied_capture_view_controls_order_and_cycle_detection() {
        let mut graph = Graph::new();
        let x = graph.create_value(DataType::Float32, vec![]);
        graph.add_input(x);
        let y = graph.create_value(DataType::Float32, vec![]);
        let z = graph.create_value(DataType::Float32, vec![]);
        let first = graph.insert_node(Node::new(NodeId(0), "Identity", vec![Some(x)], vec![y]));
        let second = graph.insert_node(Node::new(NodeId(0), "Identity", vec![Some(x)], vec![z]));
        assert_eq!(graph.topological_order().unwrap(), [first, second]);
        let mut captures = HashMap::from([(first, vec![z])]);
        assert_eq!(
            graph
                .topological_order_with_captured_inputs(&captures)
                .unwrap(),
            [second, first]
        );
        captures.insert(second, vec![y]);
        assert_eq!(
            graph.topological_order_with_captured_inputs(&captures),
            Err(GraphError::CycleDetected)
        );
    }

    fn reference_topological_order(graph: &Graph) -> Result<Vec<NodeId>, GraphError> {
        let mut in_degree: HashMap<NodeId, usize> =
            graph.nodes.keys().map(|node| (node, 0)).collect();
        let mut adjacency: HashMap<NodeId, Vec<NodeId>> = HashMap::new();
        for (node_id, node) in graph.nodes.iter() {
            for value in node.input_values() {
                if let Some(producer) = graph.value(value).producer
                    && graph.nodes.contains(producer)
                {
                    adjacency.entry(producer).or_default().push(node_id);
                    *in_degree.get_mut(&node_id).unwrap() += 1;
                }
            }
        }
        let mut ready: BinaryHeap<std::cmp::Reverse<u32>> = in_degree
            .iter()
            .filter(|(_, degree)| **degree == 0)
            .map(|(node, _)| std::cmp::Reverse(node.0))
            .collect();
        let mut order = Vec::with_capacity(graph.num_nodes());
        while let Some(std::cmp::Reverse(raw)) = ready.pop() {
            let node = NodeId(raw);
            order.push(node);
            if let Some(successors) = adjacency.get(&node) {
                for successor in successors {
                    let degree = in_degree.get_mut(successor).unwrap();
                    *degree -= 1;
                    if *degree == 0 {
                        ready.push(std::cmp::Reverse(successor.0));
                    }
                }
            }
        }
        if order.len() == graph.num_nodes() {
            Ok(order)
        } else {
            Err(GraphError::CycleDetected)
        }
    }

    /// Build `a -> Relu -> b -> Add(b, c) -> d`, returning ids.
    fn sample_graph() -> Graph {
        let mut g = Graph::new();
        g.opset_imports.insert(String::new(), 17);
        let a = g.create_named_value("a", DataType::Float32, static_shape([4]));
        let c = g.create_named_value("c", DataType::Float32, static_shape([4]));
        g.add_input(a);
        g.add_input(c);

        let b = g.create_value(DataType::Float32, static_shape([4]));
        let relu = Node::new(NodeId(0), "Relu", vec![Some(a)], vec![b]);
        g.insert_node(relu);

        let d = g.create_named_value("d", DataType::Float32, static_shape([4]));
        let add = Node::new(NodeId(0), "Add", vec![Some(b), Some(c)], vec![d]);
        g.insert_node(add);
        g.add_output(d);
        g
    }

    #[test]
    fn edges_are_wired_on_insert() {
        let g = sample_graph();
        assert_eq!(g.num_nodes(), 2);
        // b has a producer (Relu) and a consumer (Add)
        let b = g.value(ValueId(2));
        assert!(b.producer.is_some());
        assert_eq!(b.consumers.len(), 1);
    }

    #[test]
    fn topo_order_is_valid_and_deterministic() {
        let g = sample_graph();
        let order = g.topological_order().unwrap();
        assert_eq!(order.len(), 2);
        // Relu (NodeId 0) must come before Add (NodeId 1)
        assert_eq!(order, vec![NodeId(0), NodeId(1)]);
    }

    #[test]
    fn uses_preserve_input_multiplicity_and_replace_one_slot() {
        let mut graph = Graph::new();
        let old = graph.create_value(DataType::Float32, static_shape([1]));
        let new = graph.create_value(DataType::Float32, static_shape([1]));
        graph.add_input(old);
        graph.add_input(new);
        let output = graph.create_value(DataType::Float32, static_shape([1]));
        let node = graph.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(old), Some(old)],
            vec![output],
        ));

        assert_eq!(graph.uses(old), vec![(node, 0), (node, 1)]);
        assert_eq!(graph.consumers(old), vec![node]);
        assert_eq!(graph.replace_input(node, 1, Some(new)), Some(old));
        assert_eq!(graph.uses(old), vec![(node, 0)]);
        assert_eq!(graph.uses(new), vec![(node, 1)]);
        assert!(graph.validate().is_ok());

        graph.remove_node(node);
        assert!(graph.uses(old).is_empty());
        assert!(graph.uses(new).is_empty());
    }

    #[test]
    fn io_membership_flags_follow_ordered_lists() {
        let mut graph = Graph::new();
        let a = graph.create_value(DataType::Float32, static_shape([1]));
        let b = graph.create_value(DataType::Float32, static_shape([1]));
        graph.add_input(a);
        graph.add_output(a);
        graph.insert_output(0, b);
        assert!(graph.value(a).is_graph_input);
        assert!(graph.value(a).is_graph_output);
        assert!(graph.value(b).is_graph_output);

        assert_eq!(graph.remove_output(1), a);
        assert!(!graph.value(a).is_graph_output);
        graph.set_inputs(vec![b]);
        assert!(!graph.value(a).is_graph_input);
        assert!(graph.value(b).is_graph_input);
        graph.set_outputs(vec![a]);
        assert!(graph.value(a).is_graph_output);
        assert!(!graph.value(b).is_graph_output);
    }

    #[test]
    fn consumer_hash_insertion_order_is_not_observable() {
        let mut first = Graph::new();
        let hub = first.create_value(DataType::Float32, static_shape([1]));
        first.add_input(hub);
        let mut nodes = Vec::new();
        for _ in 0..32 {
            let output = first.create_value(DataType::Float32, static_shape([1]));
            nodes.push(first.insert_node(Node::new(
                NodeId(0),
                "Add",
                vec![Some(hub), Some(hub)],
                vec![output],
            )));
        }
        let mut shuffled = first.clone();
        let mut uses = shuffled.uses(hub);
        for &(node, input_index) in &uses {
            shuffled.replace_input(node, input_index as usize, None);
        }
        let mut rng = TestRng(0x6a09_e667_f3bc_c909);
        for index in (1..uses.len()).rev() {
            uses.swap(index, rng.usize(index + 1));
        }
        for (node, input_index) in uses {
            shuffled.replace_input(node, input_index as usize, Some(hub));
        }

        assert_eq!(first.uses(hub), shuffled.uses(hub));
        assert_eq!(first.consumers(hub), shuffled.consumers(hub));
        assert_eq!(first.topological_order(), shuffled.topological_order());
        assert_eq!(format!("{first:#?}"), format!("{shuffled:#?}"));
        assert_eq!(
            format!("{:#?}", sample_graph()),
            format!("{:#?}", sample_graph())
        );
        assert_eq!(nodes, first.consumers(hub));
    }

    #[test]
    fn validate_accepts_wellformed_graph() {
        let g = sample_graph();
        assert!(g.validate().is_ok());
    }

    #[test]
    fn predecessors_and_successors() {
        let g = sample_graph();
        assert_eq!(g.successors(NodeId(0)), vec![NodeId(1)]);
        assert_eq!(g.predecessors(NodeId(1)), vec![NodeId(0)]);
    }

    #[test]
    fn nodes_between_walks_back() {
        let g = sample_graph();
        let between = g.nodes_between(&[ValueId(0), ValueId(1)], &[ValueId(3)]);
        assert!(between.contains(&NodeId(0)));
        assert!(between.contains(&NodeId(1)));
        assert_eq!(between.len(), 2);
    }

    #[test]
    fn replace_all_uses_redirects_consumers() {
        let mut g = sample_graph();
        // New constant value replaces `b` as Add's input.
        let e = g.create_value(DataType::Float32, static_shape([4]));
        g.replace_all_uses(ValueId(2), e);
        // Add now consumes `e`, not `b`.
        let add = g.node(NodeId(1));
        assert!(add.input_values().any(|v| v == e));
        assert!(!add.input_values().any(|v| v == ValueId(2)));
        assert_eq!(g.consumers(e), vec![NodeId(1)]);
        assert!(g.value(ValueId(2)).consumers.is_empty());
    }

    #[test]
    fn insert_on_edge_splices_node() {
        let mut g = sample_graph();
        // Insert an Identity between b (ValueId 2) and its consumer Add.
        let ident = Node::new(NodeId(0), "Identity", vec![], vec![]);
        let nid = g.insert_on_edge(ValueId(2), ident);
        // Add now consumes the new value produced by Identity.
        let new_out = g.node(nid).outputs[0].expect("Identity output must be present");
        assert_eq!(g.value(new_out).producer, Some(nid));
        assert!(g.node(NodeId(1)).input_values().any(|v| v == new_out));
        assert!(g.validate().is_ok());
    }

    #[test]
    fn removing_an_owner_releases_its_executable_body_payloads() {
        use std::sync::Arc;
        let mut graph = Graph::new();
        let owner = graph.insert_node(Node::new(NodeId(0), "If", vec![], vec![]));
        let mut body = Graph::new();
        let value = body.create_value(DataType::Uint8, crate::static_shape([16]));
        let tensor = Arc::new(crate::TensorData::from_raw(
            DataType::Uint8,
            vec![16],
            vec![7; 16],
        ));
        // The initializer owns this descriptor and its immutable physical bytes;
        // no independent byte owner escapes the executable body in this test.
        let lifetime = Arc::downgrade(&tensor);
        body.set_initializer(value, crate::WeightRef::Inline(tensor));
        graph.subgraphs.insert((owner, "then_branch".into()), body);
        assert!(lifetime.upgrade().is_some());
        graph.remove_node(owner);
        assert!(graph.subgraphs.is_empty());
        assert!(
            lifetime.upgrade().is_none(),
            "removed control-flow bodies must release their payloads"
        );
        assert!(graph.validate().is_ok());
    }

    #[test]
    fn remove_node_disconnects_and_gcs() {
        let mut g = sample_graph();
        g.remove_node(NodeId(1)); // remove Add
        assert_eq!(g.num_nodes(), 1);
        // `d` was Add's only output and a graph output -> kept, producer cleared
        assert!(g.value(ValueId(3)).producer.is_none());
        // b lost its consumer
        assert!(g.value(ValueId(2)).consumers.is_empty());
    }

    #[test]
    fn remove_nodes_filters_wide_shared_input_once() {
        let mut graph = Graph::new();
        let input = graph.create_value(DataType::Float32, static_shape([1]));
        graph.add_input(input);
        let mut dead = Vec::new();
        let mut outputs = Vec::new();
        for _ in 0..1_000 {
            let output = graph.create_value(DataType::Float32, static_shape([1]));
            dead.push(graph.insert_node(Node::new(
                NodeId(0),
                "Relu",
                vec![Some(input)],
                vec![output],
            )));
            outputs.push(output);
        }

        graph.remove_nodes(&dead);

        assert_eq!(graph.num_nodes(), 0);
        assert!(graph.value(input).consumers.is_empty());
        assert!(
            outputs
                .into_iter()
                .all(|output| graph.try_value(output).is_none())
        );
    }

    #[test]
    fn remove_nodes_keeps_surviving_shared_consumer() {
        let mut graph = Graph::new();
        let input = graph.create_value(DataType::Float32, static_shape([1]));
        graph.add_input(input);
        let mut nodes = Vec::new();
        for op_type in ["Relu", "Neg", "Abs"] {
            let output = graph.create_value(DataType::Float32, static_shape([1]));
            nodes.push(graph.insert_node(Node::new(
                NodeId(0),
                op_type,
                vec![Some(input)],
                vec![output],
            )));
        }

        graph.remove_nodes(&nodes[..2]);

        assert_eq!(graph.consumers(input), vec![nodes[2]]);
        assert!(graph.try_node(nodes[2]).is_some());
        assert!(graph.validate().is_ok());
    }

    #[test]
    fn remove_nodes_collects_value_after_all_consumers_are_removed() {
        let mut graph = Graph::new();
        let input = graph.create_value(DataType::Float32, static_shape([1]));
        graph.add_input(input);
        let shared = graph.create_value(DataType::Float32, static_shape([1]));
        let producer = graph.insert_node(Node::new(
            NodeId(0),
            "Relu",
            vec![Some(input)],
            vec![shared],
        ));
        let mut consumers = Vec::new();
        for op_type in ["Neg", "Abs"] {
            let output = graph.create_value(DataType::Float32, static_shape([1]));
            consumers.push(graph.insert_node(Node::new(
                NodeId(0),
                op_type,
                vec![Some(shared)],
                vec![output],
            )));
        }

        graph.remove_nodes(&[consumers[0], consumers[1], producer]);

        assert!(graph.try_value(shared).is_none());
    }

    #[test]
    fn remove_nodes_keeps_graph_outputs_and_initializers() {
        let mut graph = Graph::new();
        let input = graph.create_value(DataType::Float32, static_shape([1]));
        graph.add_input(input);

        let graph_output = graph.create_value(DataType::Float32, static_shape([1]));
        let output_node = graph.insert_node(Node::new(
            NodeId(0),
            "Relu",
            vec![Some(input)],
            vec![graph_output],
        ));
        graph.add_output(graph_output);

        let initializer = graph.create_value(DataType::Float32, static_shape([1]));
        let initializer_node = graph.insert_node(Node::new(
            NodeId(0),
            "Neg",
            vec![Some(input)],
            vec![initializer],
        ));
        graph.set_initializer(
            initializer,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Float32, vec![1], 0.0f32.to_le_bytes().to_vec())
                    .into(),
            ),
        );

        graph.remove_nodes(&[output_node, initializer_node]);

        assert!(graph.try_value(graph_output).is_some());
        assert!(graph.value(graph_output).producer.is_none());
        assert!(graph.try_value(initializer).is_some());
        assert!(graph.value(initializer).producer.is_none());
    }

    #[test]
    fn remove_nodes_ignores_duplicate_and_nonlive_ids() {
        let graph = sample_graph();
        let ids = [NodeId(u32::MAX), NodeId(1), NodeId(1)];
        let mut sequential = graph.clone();
        for id in ids {
            sequential.remove_node(id);
        }
        let mut batched = graph;
        batched.remove_nodes(&ids);

        assert_graphs_identical(batched, sequential, 3, 5, 0);
    }

    #[test]
    fn remove_nodes_matches_sequential_removal_on_random_dags() {
        let mut rng = TestRng(0x4d59_5df4_d0f3_3173);

        for trial in 0..10_000 {
            let input_count = 1 + rng.usize(3);
            let node_count = 1 + rng.usize(12);
            let mut graph = Graph::new();
            let mut values = Vec::new();
            for _ in 0..input_count {
                let input = graph.create_value(DataType::Float32, static_shape([1]));
                graph.add_input(input);
                values.push(input);
            }

            let mut nodes = Vec::with_capacity(node_count);
            for _ in 0..node_count {
                let input_arity = 1 + rng.usize(3);
                let inputs = (0..input_arity)
                    .map(|_| Some(values[rng.usize(values.len())]))
                    .collect();
                let output = graph.create_value(DataType::Float32, static_shape([1]));
                nodes.push(graph.insert_node(Node::new(NodeId(0), "Random", inputs, vec![output])));
                if rng.usize(5) == 0 {
                    graph.mark_value_type_unknown(output);
                }
                if rng.usize(5) == 0 {
                    graph.mark_value_shape_unknown(output);
                }
                values.push(output);
            }

            for _ in 0..rng.usize(4) {
                let output = values[rng.usize(values.len())];
                graph.add_output(output);
            }

            for i in (1..nodes.len()).rev() {
                let j = rng.usize(i + 1);
                nodes.swap(i, j);
            }
            nodes.truncate(rng.usize(nodes.len() + 1));

            let mut sequential = graph.clone();
            for &id in &nodes {
                sequential.remove_node(id);
            }
            let mut batched = graph;
            batched.remove_nodes(&nodes);

            assert_graphs_identical(
                batched,
                sequential,
                node_count + 1,
                input_count + node_count + 1,
                trial,
            );
        }
    }

    #[test]
    fn single_node_removal_matches_vector_reference_on_random_dags() {
        let mut rng = TestRng(0xbb67_ae85_84ca_a73b);
        for trial in 0..2_000 {
            let mut graph = Graph::new();
            let input_count = 1 + rng.usize(3);
            let node_count = 1 + rng.usize(24);
            let mut values = Vec::new();
            for _ in 0..input_count {
                let value = graph.create_value(DataType::Float32, static_shape([1]));
                graph.add_input(value);
                values.push(value);
            }
            let mut nodes = Vec::new();
            for _ in 0..node_count {
                let input_count = 1 + rng.usize(4);
                let inputs = (0..input_count)
                    .map(|_| Some(values[rng.usize(values.len())]))
                    .collect();
                let output = graph.create_value(DataType::Float32, static_shape([1]));
                nodes.push(graph.insert_node(Node::new(NodeId(0), "Random", inputs, vec![output])));
                values.push(output);
            }
            for _ in 0..rng.usize(4) {
                graph.add_output(values[rng.usize(values.len())]);
            }

            let mut removals = nodes.clone();
            for index in (1..removals.len()).rev() {
                removals.swap(index, rng.usize(index + 1));
            }
            removals.truncate(rng.usize(removals.len() + 1));
            if let Some(&duplicate) = removals.first() {
                removals.push(duplicate);
            }
            removals.push(NodeId(u32::MAX));

            let mut actual = graph.clone();
            let mut reference = graph;
            for &node in &removals {
                actual.remove_node(node);
                reference_remove_node(&mut reference, node);
            }

            assert_eq!(
                format!("{actual:#?}"),
                format!("{reference:#?}"),
                "debug mismatch on trial {trial}"
            );
            assert_eq!(
                actual.topological_order(),
                reference.topological_order(),
                "topology mismatch on trial {trial}"
            );
            for value in actual.values.keys() {
                assert_eq!(
                    actual.uses(value),
                    reference.uses(value),
                    "uses mismatch for {value:?} on trial {trial}"
                );
                assert_eq!(
                    actual.consumers(value),
                    reference.consumers(value),
                    "consumers mismatch for {value:?} on trial {trial}"
                );
            }
        }
    }

    #[test]
    fn vec_indexed_topology_matches_hashmap_reference_on_random_dags() {
        let mut rng = TestRng(0x3c6e_f372_fe94_f82b);
        for trial in 0..2_000 {
            let mut graph = Graph::new();
            let input = graph.create_value(DataType::Float32, static_shape([1]));
            graph.add_input(input);
            let mut values = vec![input];
            let mut nodes = Vec::new();
            for _ in 0..(1 + rng.usize(48)) {
                let inputs = (0..(1 + rng.usize(4)))
                    .map(|_| Some(values[rng.usize(values.len())]))
                    .collect();
                let output = graph.create_value(DataType::Float32, static_shape([1]));
                nodes.push(graph.insert_node(Node::new(NodeId(0), "Random", inputs, vec![output])));
                values.push(output);
            }
            for &node in nodes.iter().filter(|_| rng.usize(5) == 0) {
                graph.remove_node(node);
            }
            assert_eq!(
                graph.topological_order(),
                reference_topological_order(&graph),
                "topology mismatch on trial {trial}"
            );
        }
    }

    #[test]
    fn replace_node_groups_matches_sequential_mutation() {
        let mut sequential = Graph::new();
        let input = sequential.create_value(DataType::Float32, static_shape([1]));
        sequential.add_input(input);
        let interior = sequential.create_value(DataType::Float32, static_shape([1]));
        let first = sequential.insert_node(Node::new(
            NodeId(0),
            "Relu",
            vec![Some(input)],
            vec![interior],
        ));
        let output = sequential.create_value(DataType::Float32, static_shape([1]));
        let second = sequential.insert_node(Node::new(
            NodeId(0),
            "Relu",
            vec![Some(interior)],
            vec![output],
        ));
        sequential.add_output(output);
        let sibling_output = sequential.create_value(DataType::Float32, static_shape([1]));
        let sibling = sequential.insert_node(Node::new(
            NodeId(0),
            "Neg",
            vec![Some(input)],
            vec![sibling_output],
        ));
        sequential.add_output(sibling_output);

        let mut batched = sequential.clone();
        let graph_outputs: HashSet<_> = batched.outputs.iter().copied().collect();
        let replacement0 = Node::new(NodeId(0), "EPContext", vec![Some(input)], vec![output]);
        let replacement1 = Node::new(
            NodeId(0),
            "EPContext",
            vec![Some(input)],
            vec![sibling_output],
        );

        sequential.remove_node(first);
        sequential.remove_node(second);
        let replacement0_id = sequential.insert_node(replacement0.clone());
        sequential.remove_node(sibling);
        let replacement1_id = sequential.insert_node(replacement1.clone());

        let inserted = batched.replace_node_groups(
            vec![
                (vec![first, second], replacement0),
                (vec![sibling], replacement1),
            ],
            &graph_outputs,
        );
        assert_eq!(inserted, vec![replacement0_id, replacement1_id]);

        let sequential_nodes: Vec<_> = sequential
            .nodes
            .iter()
            .map(|(id, node)| {
                (
                    id,
                    node.op_type.clone(),
                    node.inputs.clone(),
                    node.outputs.clone(),
                )
            })
            .collect();
        let batched_nodes: Vec<_> = batched
            .nodes
            .iter()
            .map(|(id, node)| {
                (
                    id,
                    node.op_type.clone(),
                    node.inputs.clone(),
                    node.outputs.clone(),
                )
            })
            .collect();
        assert_eq!(batched_nodes, sequential_nodes);

        let sequential_values: Vec<_> = sequential
            .values
            .iter()
            .map(|(id, value)| (id, value.producer, value.consumers.clone()))
            .collect();
        let batched_values: Vec<_> = batched
            .values
            .iter()
            .map(|(id, value)| (id, value.producer, value.consumers.clone()))
            .collect();
        assert_eq!(batched_values, sequential_values);

        let next_sequential =
            sequential.insert_node(Node::new(NodeId(0), "Identity", Vec::new(), Vec::new()));
        let next_batched =
            batched.insert_node(Node::new(NodeId(0), "Identity", Vec::new(), Vec::new()));
        assert_eq!(next_batched, next_sequential);
    }

    #[test]
    fn replace_node_groups_matches_sequential_orphan_collection() {
        let mut sequential = Graph::new();
        let input = sequential.create_value(DataType::Float32, static_shape([1]));
        sequential.add_input(input);
        let interior = sequential.create_value(DataType::Float32, static_shape([1]));
        let producer = sequential.insert_node(Node::new(
            NodeId(0),
            "Relu",
            vec![Some(input)],
            vec![interior],
        ));
        let output = sequential.create_value(DataType::Float32, static_shape([1]));
        let consumer = sequential.insert_node(Node::new(
            NodeId(0),
            "Relu",
            vec![Some(interior)],
            vec![output],
        ));
        sequential.add_output(output);

        let mut batched = sequential.clone();
        let graph_outputs: HashSet<_> = batched.outputs.iter().copied().collect();
        let replacement = Node::new(NodeId(0), "EPContext", vec![Some(input)], vec![output]);

        sequential.remove_node(consumer);
        sequential.remove_node(producer);
        sequential.insert_node(replacement.clone());
        batched.replace_node_groups(
            vec![(vec![consumer, producer], replacement)],
            &graph_outputs,
        );

        assert!(sequential.try_value(interior).is_none());
        assert!(batched.try_value(interior).is_none());
        let next_sequential = sequential.create_value(DataType::Float32, static_shape([1]));
        let next_batched = batched.create_value(DataType::Float32, static_shape([1]));
        assert_eq!(next_batched, next_sequential);
    }

    #[test]
    fn replace_node_preserves_id() {
        let mut g = sample_graph();
        let d = g.node(NodeId(1)).outputs[0].expect("Add output must be present");
        let b = g.node(NodeId(1)).inputs[0];
        let c = g.node(NodeId(1)).inputs[1];
        let sub = Node::new(NodeId(0), "Sub", vec![b, c], vec![d]);
        let id = g.replace_node(NodeId(1), sub);
        assert_eq!(id, NodeId(1));
        assert_eq!(g.node(NodeId(1)).op_type, "Sub");
        assert!(g.validate().is_ok());
    }

    #[test]
    fn omitted_output_slot_has_no_value_or_producer_edge() {
        let mut graph = Graph::new();
        let input = graph.create_value(DataType::Float32, static_shape([2]));
        let output = graph.create_value(DataType::Float32, static_shape([2]));
        graph.add_input(input);
        let node = graph.insert_node(Node::new_with_output_slots(
            NodeId(0),
            "Dropout",
            vec![Some(input)],
            vec![Some(output), None],
        ));

        assert_eq!(graph.node(node).outputs, vec![Some(output), None]);
        assert_eq!(
            graph.node(node).output_values().collect::<Vec<_>>(),
            [output]
        );
        assert_eq!(graph.value(output).producer, Some(node));
        assert_eq!(
            graph.num_values(),
            2,
            "an omitted slot must not fabricate a value"
        );
        graph.validate().unwrap();
    }

    #[test]
    fn cycle_is_detected() {
        let mut g = Graph::new();
        let v0 = g.create_value(DataType::Float32, static_shape([1]));
        let v1 = g.create_value(DataType::Float32, static_shape([1]));
        // n0: v1 -> v0 ; n1: v0 -> v1  (cycle)
        g.insert_node(Node::new(NodeId(0), "A", vec![Some(v1)], vec![v0]));
        g.insert_node(Node::new(NodeId(0), "B", vec![Some(v0)], vec![v1]));
        assert_eq!(g.topological_order(), Err(GraphError::CycleDetected));
        assert!(g.validate().is_err());
    }

    #[test]
    fn intern_symbol_dedups_by_name() {
        let mut g = Graph::new();
        let s1 = g.intern_symbol("batch");
        let s2 = g.intern_symbol("batch");
        let s3 = g.intern_symbol("seq");
        assert_eq!(s1, s2);
        assert_ne!(s1, s3);
    }

    #[test]
    fn managed_node_edge_mutators_keep_producer_and_consumers_in_sync() {
        let mut g = Graph::new();
        let a = g.create_value(DataType::Float32, static_shape([2]));
        let b = g.create_value(DataType::Float32, static_shape([2]));
        let c = g.create_value(DataType::Float32, static_shape([2]));
        let out0 = g.create_value(DataType::Float32, static_shape([2]));
        let out1 = g.create_value(DataType::Float32, static_shape([2]));
        g.add_input(a);
        g.add_input(b);
        g.add_input(c);
        let id = g.insert_node(Node::new(NodeId(0), "Op", vec![Some(a)], vec![out0]));

        assert_eq!(g.push_input(id, Some(b)), 1);
        assert_eq!(g.uses(b), vec![(id, 1)]);
        g.resize_inputs(id, 4);
        assert_eq!(g.node(id).inputs(), &[Some(a), Some(b), None, None]);
        g.replace_input(id, 3, Some(c));
        assert_eq!(g.uses(c), vec![(id, 3)]);
        g.truncate_inputs(id, 2);
        assert!(g.uses(c).is_empty());
        g.set_node_inputs(id, vec![Some(c), None, Some(a)]);
        assert!(g.uses(b).is_empty());
        assert_eq!(g.uses(c), vec![(id, 0)]);
        assert_eq!(g.uses(a), vec![(id, 2)]);

        assert_eq!(g.push_output(id, Some(out1)), 1);
        assert_eq!(g.value(out1).producer(), Some(id));
        g.set_node_outputs(id, vec![Some(out1)]);
        assert_eq!(g.value(out0).producer(), None);
        assert_eq!(g.value(out1).producer(), Some(id));
        g.add_output(out1);
        g.validate().unwrap();
    }

    #[test]
    fn managed_opset_imports_canonicalize_default_domain() {
        let mut g = Graph::new();
        g.set_opset_import("ai.onnx", 17);
        assert_eq!(g.opset_import(""), Some(17));
        assert_eq!(g.opset_import("ai.onnx"), Some(17));
        assert_eq!(*g.ensure_opset_import("ai.onnx", 21), 17);
        assert_eq!(g.remove_opset_import("ai.onnx"), Some(17));
        assert!(g.opset_imports().is_empty());

        g.set_opset_imports(HashMap::from([
            ("ai.onnx".to_owned(), 21),
            (String::new(), 17),
        ]));
        assert_eq!(g.opset_imports().len(), 1);
        assert_eq!(g.opset_import(""), Some(21));
    }

    #[test]
    #[should_panic(expected = "not live in graph")]
    fn set_subgraph_panics_for_dangling_owner() {
        let mut g = Graph::new();
        g.set_subgraph(NodeId(99), "body", Graph::new());
    }

    #[test]
    fn validate_detects_dangling_subgraph_owner() {
        let mut g = Graph::new();
        g.subgraphs
            .insert((NodeId(42), "body".into()), Graph::new());
        let errors = g.validate().unwrap_err();
        assert!(errors.contains(&GraphError::DanglingNode(NodeId(42))));
    }

    #[test]
    #[should_panic(expected = "duplicate output value")]
    fn set_node_outputs_rejects_duplicate_ssa_value() {
        let mut g = Graph::new();
        let x = g.create_value(DataType::Float32, static_shape([2]));
        let y = g.create_value(DataType::Float32, static_shape([2]));
        g.add_input(x);
        let id = g.insert_node(Node::new(NodeId(0), "Op", vec![Some(x)], vec![y]));
        g.set_node_outputs(id, vec![Some(y), Some(y)]);
    }

    #[test]
    fn set_node_inputs_repairs_dangling_old_slot_without_panicking() {
        let mut g = Graph::new();
        let a = g.create_value(DataType::Float32, static_shape([2]));
        let b = g.create_value(DataType::Float32, static_shape([2]));
        let out = g.create_value(DataType::Float32, static_shape([2]));
        g.add_input(a);
        g.add_input(b);
        g.add_output(out);
        let id = g.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(a), Some(ValueId(999))],
            vec![out],
        ));
        g.set_node_inputs(id, vec![Some(b), Some(a)]);
        assert_eq!(g.uses(b), vec![(id, 0)]);
        assert_eq!(g.uses(a), vec![(id, 1)]);
        g.validate().unwrap();
    }
}

#[cfg(test)]
mod effective_opset_tests {
    use super::*;
    use crate::node::Node;

    fn node_with(version: Option<i64>) -> Node {
        let mut node = Node::new(NodeId(0), "Swish", vec![], vec![]);
        node.version = version;
        node
    }

    /// A node's own version wins, which is the whole point of the field.
    #[test]
    fn a_node_version_overrides_the_graph_import() {
        let mut graph = Graph::default();
        graph.opset_imports.insert(String::new(), 13);
        assert_eq!(graph.effective_opset(&node_with(Some(24))), Some(24));
    }

    /// Without one, the graph's import applies — ONNX's own behaviour.
    #[test]
    fn no_node_version_falls_back_to_the_graph() {
        let mut graph = Graph::default();
        graph.opset_imports.insert(String::new(), 13);
        assert_eq!(graph.effective_opset(&node_with(None)), Some(13));
    }

    /// Values that cannot be a version are ignored, not honoured.
    ///
    /// Three callers resolve this — shape inference, native dispatch, and the
    /// plugin ABI — and they used to convert independently, one to `u64` and
    /// one to `i32`. A version between those ranges was therefore honoured by
    /// one and dropped by another, so the same node meant different things
    /// depending on who asked. Bounding it in one place is what stops that.
    #[test]
    fn implausible_versions_defer_to_the_graph() {
        let mut graph = Graph::default();
        graph.opset_imports.insert(String::new(), 13);
        for version in [-1, 0, i64::MAX, i64::from(i32::MAX) + 1] {
            assert_eq!(
                graph.effective_opset(&node_with(Some(version))),
                Some(13),
                "version {version} is not usable and must not override the graph"
            );
        }
    }

    /// A domain the graph never imported has no version to offer.
    #[test]
    fn an_unimported_domain_resolves_to_nothing() {
        let graph = Graph::default();
        assert_eq!(graph.effective_opset(&node_with(None)), None);
    }
    #[test]
    fn attaching_an_initializer_establishes_complete_tensor_facts() {
        let mut graph = Graph::new();
        let value = graph.create_value(DataType::Undefined, vec![]);
        graph.mark_value_type_unknown(value);
        graph.mark_value_shape_unknown(value);
        graph.set_initializer(
            value,
            WeightRef::Inline(
                crate::TensorData::from_raw(DataType::Float32, vec![2], vec![0; 8]).into(),
            ),
        );
        assert_eq!(graph.value(value).tensor_dtype(), Some(DataType::Float32));
        assert_eq!(
            graph.value(value).tensor_shape(),
            Some(&crate::static_shape([2]))
        );
    }
    #[test]
    fn attaching_an_initializer_preserves_conflicting_known_facts_for_validation() {
        let mut graph = Graph::new();
        let value = graph.create_value(DataType::Int64, crate::static_shape([3]));
        graph.set_initializer(
            value,
            WeightRef::Inline(
                crate::TensorData::from_raw(DataType::Float32, vec![2], vec![0; 8]).into(),
            ),
        );
        assert_eq!(graph.value(value).tensor_dtype(), Some(DataType::Int64));
        assert_eq!(
            graph.value(value).tensor_shape(),
            Some(&crate::static_shape([3]))
        );
    }
    #[test]
    fn attaching_a_default_does_not_specialize_an_unknown_overridable_input() {
        let mut graph = Graph::new();
        graph.ir_version = Some(11);
        let value = graph.create_value(DataType::Undefined, vec![]);
        graph.mark_value_type_unknown(value);
        graph.mark_value_shape_unknown(value);
        graph.add_input(value);
        graph.set_initializer(
            value,
            WeightRef::Inline(
                crate::TensorData::from_raw(DataType::Float32, vec![2], vec![0; 8]).into(),
            ),
        );
        assert!(graph.value(value).tensor_dtype().is_none());
        assert!(graph.value(value).tensor_shape().is_none());
    }

    #[test]
    fn managed_io_initializer_and_output_mutators_preserve_graph_invariants() {
        use crate::{TensorData, static_shape};

        let mut graph = Graph::new();
        let a = graph.create_named_value("a", DataType::Float32, static_shape([2]));
        let b = graph.create_named_value("b", DataType::Float32, static_shape([2]));
        let y0 = graph.create_named_value("y0", DataType::Float32, static_shape([2]));
        let y1 = graph.create_named_value("y1", DataType::Float32, static_shape([2]));
        let y2 = graph.create_named_value("y2", DataType::Float32, static_shape([2]));

        graph.add_input(b);
        graph.insert_input(0, a);
        assert_eq!(graph.inputs(), &[a, b]);
        assert!(graph.value(a).is_graph_input() && graph.value(b).is_graph_input());

        let node = graph.insert_node(Node::new(
            NodeId(0),
            "Split",
            vec![Some(a), Some(b)],
            vec![y0, y1],
        ));
        graph.add_output(y0);
        graph.add_output(y1);
        assert!(graph.validate().is_ok());

        // `replace_output` updates both old and new value producers.
        assert_eq!(graph.replace_output(node, 1, Some(y2)), Some(y1));
        assert_eq!(graph.value(y1).producer(), None);
        assert_eq!(graph.value(y2).producer(), Some(node));
        graph.retain_outputs(|v| v != y1);
        assert!(!graph.value(y1).is_graph_output());
        graph.add_output(y2);
        assert!(graph.validate().is_ok());

        // `truncate_outputs` clears dropped producer links.
        graph.retain_outputs(|v| v != y2);
        graph.truncate_outputs(node, 1);
        assert_eq!(graph.node(node).outputs, vec![Some(y0)]);
        assert_eq!(graph.value(y2).producer(), None);
        assert!(graph.validate().is_ok());

        // `retain_inputs` updates `is_graph_input` only when no remaining copy exists.
        graph.add_input(a); // duplicate input entry
        graph.retain_inputs(|v| v != b);
        assert!(!graph.value(b).is_graph_input());
        assert!(graph.value(a).is_graph_input());
        graph.remove_input(1);
        assert!(graph.value(a).is_graph_input());

        // Dense and sparse initializers remain mutually exclusive.
        let w = graph.create_named_value("w", DataType::Float32, static_shape([1]));
        graph.set_initializer(
            w,
            WeightRef::Inline(TensorData::from_raw(DataType::Float32, vec![1], vec![0; 4]).into()),
        );
        assert!(graph.initializer(w).is_some() && graph.sparse_initializer(w).is_none());
        graph.set_sparse_initializer(w, crate::onnx::SparseTensorProto::default());
        assert!(graph.initializer(w).is_none() && graph.sparse_initializer(w).is_some());
        assert!(graph.remove_sparse_initializer(w).is_some());
        assert!(!graph.is_initializer(w));

        // Panic safety: an out-of-bounds `insert_input` or panicking predicate
        // in `retain_inputs` must leave membership flags consistent.
        let c = graph.create_named_value("c", DataType::Float32, static_shape([2]));
        let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            graph.insert_input(99, c);
        }));
        assert!(panic_res.is_err());
        assert!(!graph.value(c).is_graph_input());
        assert!(graph.validate().is_ok());

        let panic_retain = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            graph.retain_inputs(|_| panic!("predicate abort"));
        }));
        assert!(panic_retain.is_err());
        assert_eq!(graph.inputs(), &[a]);
        assert!(graph.value(a).is_graph_input());
        assert!(graph.validate().is_ok());

        // `replace_output` rejects assigning a value already produced by another node.
        let dup_node = graph.insert_node(Node::new(NodeId(0), "Identity", vec![Some(a)], vec![c]));
        let dup_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            graph.replace_output(dup_node, 0, Some(y0));
        }));
        assert!(dup_res.is_err());
        assert_eq!(graph.value(y0).producer(), Some(node));
        assert_eq!(graph.value(c).producer(), Some(dup_node));
        assert!(graph.validate().is_ok());
    }
}
