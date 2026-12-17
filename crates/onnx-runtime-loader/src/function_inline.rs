//! Model-local function inlining (ONNX function expansion) at load time.
//!
//! An ONNX `ModelProto` may declare reusable subgraphs as `FunctionProto`s in
//! `ModelProto.functions`. A node whose `(domain, op_type, overload)` matches a
//! declared function's `(domain, name, overload)` is a *function call*: it is
//! semantically equivalent to the function body with the call's actual inputs,
//! outputs, and attributes substituted in.
//!
//! Our executor only has kernels for primitive ops, so this module rewrites the
//! `ModelProto` at the proto level — **before** [`crate::graph_builder`] runs —
//! so the rest of the pipeline never sees a function call. Because the rewrite
//! is proto-level, the existing `NodeProto → IR` conversion (attributes,
//! control-flow subgraphs) is reused unchanged.
//!
//! ## Algorithm (standard ONNX function expansion)
//!
//! For each function-call node, we splice in a fresh copy of the matched
//! function body:
//!
//! 1. **Value remapping.** Formal `input[i]`/`output[j]` names are mapped to the
//!    call's actual argument names (positionally). Every *other* value name in
//!    the body (an intermediate result) is renamed to a globally-fresh unique
//!    name (`__fn{K}_{orig}`, bumped until unused) so instantiations never
//!    collide with each other or with pre-existing model names. The empty name
//!    `""` (ONNX "absent optional") is never remapped. A pass-through output
//!    whose formal name aliases an input is wired via a boundary `Identity`.
//!
//! 2. **Attribute binding.** A body-node attribute with a non-empty
//!    `ref_attr_name = A` is a reference to the function's formal attribute `A`.
//!    It is resolved from the call site (the call node's attribute `A`), else the
//!    function's declared default (`attribute_proto` entry named `A`), else — if
//!    `A` is a required attribute (`FunctionProto.attribute`) — an error; else
//!    the attribute is dropped. Literal (non-`ref`) attributes are kept as-is.
//!
//! 3. **Recursion + fixpoint.** A function body may call other functions; those
//!    calls are expanded recursively to a fixpoint. True recursion (a function
//!    that transitively calls itself) is rejected rather than looped forever.
//!
//! 4. **Control-flow subgraphs.** Function calls may appear inside If/Loop/Scan
//!    subgraph bodies, and function bodies may themselves contain control flow;
//!    both are handled by recursing into every node's `Graph`/`Graphs`
//!    attributes. Attribute binding and value remapping are scope-aware: nested
//!    `ref_attr_name` references are bound at every depth, and a subgraph's own
//!    locals (inputs, initializers, node outputs) shadow outer captures.
//!
//! ## Opset policy
//!
//! `FunctionProto.opset_import` domains/versions are merged into the model's
//! `opset_import`, taking the highest version per domain. Per the ONNX spec the
//! operator schemas for a shared domain must be compatible across the two opset
//! lists, so a version difference is not treated as a conflict; a domain the
//! model does not yet declare is added.
//!
//! ## Overload policy
//!
//! Matching is exact on the full `(domain, name, overload)` triple, so an
//! overload set is disambiguated by the node's `overload` field.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use onnx_runtime_ir::{Attribute, DataType, Node, NodeId, is_default_domain, normalize_domain};

use crate::proto::onnx::{
    AttributeProto, FunctionProto, GraphProto, ModelProto, NodeProto, OperatorSetIdProto,
    ValueInfoProto, attribute_proto, type_proto,
};
use crate::{LoaderError, OnnxLoadLimits};
use prost::Message;

/// Predicate deciding whether a matched function-call node should be **kept as
/// an op** (a fused kernel claims it) instead of being inlined into its body.
///
/// Receives a lightweight claim-view [`Node`] (op type, normalized domain, and
/// scalar attributes — enough for an EP's `supports_op` claim gate), the
/// effective `opset` for the node's domain, and the node's positional input
/// dtypes (resolved from the model's `value_info`/inputs/initializers;
/// [`DataType::Undefined`] where unknown). Returning `true` keeps the node;
/// `false` (or an unresolved dtype the caller declines on) inlines it, so the
/// default behavior is preserved for every op no kernel claims.
pub type KeepAsOp<'a> = dyn Fn(&Node, u64, &[DataType], &FunctionProto, bool) -> bool + 'a;

/// Cold expansion guard. Visits include function-call nodes and transient cloned
/// body nodes, so even an acyclic function DAG with no final outputs is bounded.
/// Byte/tensor bounds apply before cloning; they are conservative representation
/// bounds, not allocator accounting. Kept function declarations are never cloned.
struct ExpansionBudget<'a> {
    limits: &'a OnnxLoadLimits,
    nodes: usize,
    items: usize,
    bytes: usize,
    tensors: crate::limits::InlineTensorBudget<'a>,
}
impl<'a> ExpansionBudget<'a> {
    fn new(limits: &'a OnnxLoadLimits) -> Self {
        Self {
            limits,
            nodes: 0,
            items: 0,
            bytes: 0,
            tensors: crate::limits::InlineTensorBudget::new(limits),
        }
    }
    fn add(
        total: &mut usize,
        amount: usize,
        name: &'static str,
        maximum: usize,
    ) -> Result<(), LoaderError> {
        *total = total.checked_add(amount).ok_or(LoaderError::LoadLimit {
            limit: name,
            requested: usize::MAX,
            maximum,
        })?;
        crate::limits::check(name, *total, maximum)
    }
    fn depth(&self, depth: usize) -> Result<(), LoaderError> {
        crate::limits::check("nesting_depth", depth, self.limits.nesting_depth.get())
    }
    fn visit(&mut self, depth: usize) -> Result<(), LoaderError> {
        self.depth(depth)?;
        Self::add(
            &mut self.nodes,
            1,
            "expanded_nodes",
            self.limits.expanded_nodes.get(),
        )
    }
    fn items(&mut self, amount: usize) -> Result<(), LoaderError> {
        Self::add(
            &mut self.items,
            amount,
            "proto_items",
            self.limits.proto_items.get(),
        )
    }
    fn bytes(&mut self, amount: usize) -> Result<(), LoaderError> {
        Self::add(
            &mut self.bytes,
            amount,
            "binary_bytes",
            self.limits.binary_bytes.get(),
        )
    }
    fn node_structure(&mut self, node: &NodeProto, depth: usize) -> Result<(), LoaderError> {
        self.visit(depth)?;
        for amount in [
            node.input.len(),
            node.output.len(),
            node.attribute.len(),
            node.metadata_props.len(),
            node.device_configurations.len(),
        ] {
            self.items(amount)?;
        }
        for attr in &node.attribute {
            self.attribute_structure(attr, depth)?;
        }
        Ok(())
    }
    fn attribute_structure(
        &mut self,
        attr: &AttributeProto,
        depth: usize,
    ) -> Result<(), LoaderError> {
        self.depth(depth)?;
        for amount in [
            attr.floats.len(),
            attr.ints.len(),
            attr.strings.len(),
            attr.tensors.len(),
            attr.graphs.len(),
            attr.sparse_tensors.len(),
            attr.type_protos.len(),
        ] {
            self.items(amount)?;
        }
        for tensor in attr.t.iter().chain(&attr.tensors) {
            self.tensor_structure(tensor, depth + 1)?;
        }
        for tensor in attr.sparse_tensor.iter().chain(&attr.sparse_tensors) {
            self.sparse_structure(tensor, depth + 1)?;
        }
        if let Some(tp) = &attr.tp {
            self.type_structure(tp, depth + 1)?;
        }
        for tp in &attr.type_protos {
            self.type_structure(tp, depth + 1)?;
        }
        if let Some(graph) = &attr.g {
            self.graph_structure(graph, depth + 1)?;
        }
        for graph in &attr.graphs {
            self.graph_structure(graph, depth + 1)?;
        }
        Ok(())
    }
    // Charge decoded repeated structure before any clone. Payload-byte limits
    // cannot substitute for these counts: a tensor may have many unit dims.
    fn tensor_structure(
        &mut self,
        tensor: &crate::proto::onnx::TensorProto,
        depth: usize,
    ) -> Result<(), LoaderError> {
        self.depth(depth)?;
        self.items(16)?; // Covers each singular/packed-field header conservatively.
        for count in [
            tensor.dims.len(),
            tensor.float_data.len(),
            tensor.int32_data.len(),
            tensor.string_data.len(),
            tensor.int64_data.len(),
            tensor.double_data.len(),
            tensor.uint64_data.len(),
        ] {
            self.items(count)?;
        }
        for _ in tensor.external_data.iter().chain(&tensor.metadata_props) {
            self.items(3)?;
        }
        if tensor.segment.is_some() {
            self.items(3)?;
        }
        Ok(())
    }
    fn sparse_structure(
        &mut self,
        tensor: &crate::proto::onnx::SparseTensorProto,
        depth: usize,
    ) -> Result<(), LoaderError> {
        self.depth(depth)?;
        self.items(3)?;
        self.items(tensor.dims.len())?;
        for value in tensor.values.iter().chain(&tensor.indices) {
            self.tensor_structure(value, depth + 1)?;
        }
        Ok(())
    }
    fn type_structure(
        &mut self,
        value: &crate::proto::onnx::TypeProto,
        depth: usize,
    ) -> Result<(), LoaderError> {
        self.depth(depth)?;
        self.items(1)?;
        match &value.value {
            Some(type_proto::Value::SequenceType(t)) => {
                if let Some(v) = &t.elem_type {
                    self.type_structure(v, depth + 1)?;
                }
            }
            Some(type_proto::Value::OptionalType(t)) => {
                if let Some(v) = &t.elem_type {
                    self.type_structure(v, depth + 1)?;
                }
            }
            Some(type_proto::Value::MapType(t)) => {
                if let Some(v) = &t.value_type {
                    self.type_structure(v, depth + 1)?;
                }
            }
            Some(type_proto::Value::TensorType(t)) => {
                if let Some(shape) = &t.shape {
                    self.items(1)?;
                    for _ in &shape.dim {
                        self.items(3)?;
                    }
                }
            }
            Some(type_proto::Value::SparseTensorType(t)) => {
                if let Some(shape) = &t.shape {
                    self.items(1)?;
                    for _ in &shape.dim {
                        self.items(3)?;
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }
    fn graph_structure(&mut self, graph: &GraphProto, depth: usize) -> Result<(), LoaderError> {
        self.depth(depth)?;
        for amount in [
            graph.initializer.len(),
            graph.sparse_initializer.len(),
            graph.input.len(),
            graph.output.len(),
            graph.value_info.len(),
            graph.quantization_annotation.len(),
            graph.metadata_props.len(),
        ] {
            self.items(amount)?;
        }
        for tensor in &graph.initializer {
            self.tensor_structure(tensor, depth + 1)?;
        }
        for tensor in &graph.sparse_initializer {
            self.sparse_structure(tensor, depth + 1)?;
        }
        for value in graph
            .input
            .iter()
            .chain(&graph.output)
            .chain(&graph.value_info)
        {
            if let Some(tp) = &value.r#type {
                self.type_structure(tp, depth + 1)?;
            }
        }
        for node in &graph.node {
            self.node_structure(node, depth)?;
        }
        Ok(())
    }
    fn node_clone(&mut self, node: &NodeProto, depth: usize) -> Result<(), LoaderError> {
        self.node_structure(node, depth)?;
        for attr in &node.attribute {
            self.tensors.attribute(attr)?;
        }
        self.bytes(node.encoded_len())
    }
    fn attribute_clone(&mut self, attr: &AttributeProto, depth: usize) -> Result<(), LoaderError> {
        self.attribute_structure(attr, depth)?;
        self.tensors.attribute(attr)?;
        self.bytes(attr.encoded_len())
    }
    fn graph_header(&mut self, graph: &GraphProto, depth: usize) -> Result<(), LoaderError> {
        self.depth(depth)?;
        for amount in [
            graph.initializer.len(),
            graph.sparse_initializer.len(),
            graph.input.len(),
            graph.output.len(),
            graph.value_info.len(),
            graph.quantization_annotation.len(),
            graph.metadata_props.len(),
        ] {
            self.items(amount)?;
        }
        for tensor in &graph.initializer {
            self.tensor_structure(tensor, depth + 1)?;
            self.tensors.charge(tensor)?;
            self.bytes(tensor.encoded_len())?;
        }
        for tensor in &graph.sparse_initializer {
            self.sparse_structure(tensor, depth + 1)?;
            if let Some(t) = &tensor.values {
                self.tensors.charge(t)?;
            }
            if let Some(t) = &tensor.indices {
                self.tensors.charge(t)?;
            }
            self.bytes(tensor.encoded_len())?;
        }
        for value in graph
            .input
            .iter()
            .chain(&graph.output)
            .chain(&graph.value_info)
        {
            if let Some(tp) = &value.r#type {
                self.type_structure(tp, depth + 1)?;
            }
            self.bytes(value.encoded_len())?;
        }
        for value in &graph.quantization_annotation {
            self.bytes(value.encoded_len())?;
        }
        for value in &graph.metadata_props {
            self.bytes(value.encoded_len())?;
        }
        self.bytes(graph.name.len())?;
        self.bytes(graph.doc_string.len())
    }
}

/// Cumulative admission for cold IR function legalization. Shared immutable
/// payload owners are retained; owned graph structure is checked before cloning.
pub struct IrFunctionExpansionBudget<'a> {
    budget: ExpansionBudget<'a>,
}
impl<'a> IrFunctionExpansionBudget<'a> {
    pub fn new(limits: &'a OnnxLoadLimits) -> Self {
        Self {
            budget: ExpansionBudget::new(limits),
        }
    }
    pub fn graph(
        &mut self,
        graph: &onnx_runtime_ir::Graph,
        depth: usize,
    ) -> Result<(), LoaderError> {
        self.budget.depth(depth)?;
        self.budget.items(graph.values().capacity())?;
        self.budget.items(graph.nodes().capacity())?;
        for (_, value) in graph.values().iter() {
            if let Some(name) = &value.name {
                self.budget.bytes(name.len())?;
            }
            for meta in value
                .metadata_props
                .iter()
                .chain(&value.initializer_metadata_props)
            {
                self.budget.items(1)?;
                self.budget.bytes(meta.encoded_len())?;
            }
            if let Some(tp) = &value.declared_type {
                self.budget.type_structure(tp, depth + 1)?;
                self.budget.bytes(tp.encoded_len())?;
            }
        }
        for domain in graph.opset_imports().keys() {
            self.budget.items(1)?;
            self.budget.bytes(domain.len())?;
        }
        for (_, node) in graph.nodes().iter() {
            self.node(node, depth)?;
        }
        for nested in graph.subgraphs().values() {
            self.graph(nested, depth + 1)?;
        }
        for function in graph.model_functions.values() {
            self.function(function, depth + 1)?;
        }
        for tensor in graph.sparse_initializers().values() {
            self.budget.sparse_structure(tensor, depth + 1)?;
            if let Some(t) = &tensor.values {
                self.budget.tensors.charge(t)?;
            }
            if let Some(t) = &tensor.indices {
                self.budget.tensors.charge(t)?;
            }
            self.budget.bytes(tensor.encoded_len())?;
        }
        Ok(())
    }
    pub fn function(
        &mut self,
        function: &onnx_runtime_ir::ModelFunction,
        depth: usize,
    ) -> Result<(), LoaderError> {
        self.budget.depth(depth)?;
        for node in &function.declaration.node {
            self.budget.node_clone(node, depth)?;
        }
        for attr in &function.declaration.attribute_proto {
            self.budget.attribute_clone(attr, depth)?;
        }
        for value in &function.declaration.value_info {
            if let Some(tp) = &value.r#type {
                self.budget.type_structure(tp, depth + 1)?;
            }
        }
        self.budget.bytes(function.declaration.encoded_len())?;
        self.graph(&function.body, depth)
    }
    pub fn node(&mut self, node: &Node, depth: usize) -> Result<(), LoaderError> {
        self.budget.visit(depth)?;
        self.budget.items(node.inputs().len())?;
        self.budget.items(node.outputs().len())?;
        for text in [
            node.name.as_str(),
            node.op_type.as_str(),
            node.domain(),
            node.overload.as_str(),
        ] {
            self.budget.bytes(text.len())?;
        }
        for (name, attr) in &node.attributes {
            self.budget.items(1)?;
            self.budget.bytes(name.len())?;
            self.attribute(attr, depth)?;
        }
        Ok(())
    }
    pub fn attribute(&mut self, attr: &Attribute, depth: usize) -> Result<(), LoaderError> {
        self.budget.depth(depth)?;
        match attr {
            Attribute::Graph(g) => self.graph(g, depth + 1)?,
            Attribute::Graphs(gs) => {
                self.budget.items(gs.len())?;
                for g in gs {
                    self.graph(g, depth + 1)?;
                }
            }
            Attribute::String(s) => self.budget.bytes(s.len())?,
            Attribute::Strings(ss) => {
                self.budget.items(ss.len())?;
                for s in ss {
                    self.budget.bytes(s.len())?;
                }
            }
            Attribute::Ints(v) => {
                self.budget.items(v.len())?;
                self.budget.bytes(v.len().saturating_mul(8))?;
            }
            Attribute::Floats(v) => {
                self.budget.items(v.len())?;
                self.budget.bytes(v.len().saturating_mul(4))?;
            }
            // Tensor payloads are immutable shared owners in IR. Their cloning
            // does not materialize payload bytes; only dimensions are copied.
            Attribute::Tensor(t) => self.budget.items(t.dims.len())?,
            Attribute::Tensors(ts) => {
                self.budget.items(ts.len())?;
                for t in ts {
                    self.budget.items(t.dims.len())?;
                }
            }
            Attribute::SparseTensor(t) => {
                self.budget.items(t.dims.len())?;
                self.budget.items(t.values.dims.len())?;
                self.budget.items(t.indices.dims.len())?;
            }
            Attribute::SparseTensors(ts) => {
                self.budget.items(ts.len())?;
                for t in ts {
                    self.budget.items(t.dims.len())?;
                    self.budget.items(t.values.dims.len())?;
                    self.budget.items(t.indices.dims.len())?;
                }
            }
            Attribute::TypeProto(t) => {
                self.budget.type_structure(t, depth + 1)?;
                self.budget.bytes(t.encoded_len())?;
            }
            Attribute::TypeProtos(ts) => {
                self.budget.items(ts.len())?;
                for t in ts {
                    self.budget.type_structure(t, depth + 1)?;
                    self.budget.bytes(t.encoded_len())?;
                }
            }
            Attribute::Ref { name, .. } => self.budget.bytes(name.len())?,
            Attribute::Int(_) | Attribute::Float(_) => {}
        }
        Ok(())
    }
}

enum AttributeBinding<'a, T> {
    Supplied(&'a T),
    Default(&'a AttributeProto),
}

fn resolve_attribute_binding<'a, T>(
    name: &str,
    supplied: Option<&'a T>,
    function: &'a FunctionProto,
    function_name: String,
    node_name: String,
    expected: attribute_proto::AttributeType,
    supplied_kind: impl FnOnce(&T) -> i32,
) -> Result<Option<AttributeBinding<'a, T>>, LoaderError> {
    let binding = if let Some(value) = supplied {
        AttributeBinding::Supplied(value)
    } else if let Some(default) = function
        .attribute_proto
        .iter()
        .find(|attribute| attribute.name == name)
    {
        AttributeBinding::Default(default)
    } else if function.attribute.iter().any(|required| required == name) {
        return Err(LoaderError::MissingRequiredFunctionAttribute {
            function: function_name,
            node: node_name,
            attribute: name.to_string(),
        });
    } else {
        return Ok(None);
    };
    let actual = match &binding {
        AttributeBinding::Supplied(value) => supplied_kind(value),
        AttributeBinding::Default(value) => value.r#type,
    };
    // Legacy ONNX declarations may omit the reference kind. A typed reference
    // is a contract: neither a caller nor a default may silently change it.
    if expected != attribute_proto::AttributeType::Undefined && actual != expected as i32 {
        return Err(LoaderError::FunctionAttributeTypeMismatch {
            function: function_name,
            node: node_name,
            attribute: name.to_string(),
            expected,
            actual: attribute_proto::AttributeType::try_from(actual)
                .map(|kind| format!("{kind:?}"))
                .unwrap_or_else(|_| format!("unknown ONNX AttributeType {actual}")),
        });
    }
    Ok(Some(binding))
}

/// Resolve formal/default function attributes into a cloned IR body.
///
/// The binding rule is shared with protobuf inlining: call-site values win,
/// then `FunctionProto.attribute_proto` defaults, while a missing required
/// formal is an actionable error. References nested in GRAPH/GRAPHS attributes
/// are resolved recursively.
pub fn bind_ir_function_attributes(
    call: &Node,
    function: &onnx_runtime_ir::ModelFunction,
    body: &mut onnx_runtime_ir::Graph,
    limits: &OnnxLoadLimits,
) -> Result<(), LoaderError> {
    let mut budget = IrFunctionExpansionBudget::new(limits);
    bind_ir_function_attributes_with_budget(call, function, body, &mut budget, 0)
}

/// Bind with the caller's cumulative cold legalization budget.
pub fn bind_ir_function_attributes_with_budget(
    call: &Node,
    function: &onnx_runtime_ir::ModelFunction,
    body: &mut onnx_runtime_ir::Graph,
    budget: &mut IrFunctionExpansionBudget<'_>,
    depth: usize,
) -> Result<(), LoaderError> {
    fn bind_graph(
        graph: &mut onnx_runtime_ir::Graph,
        call: &Node,
        function: &onnx_runtime_ir::ModelFunction,
        budget: &mut IrFunctionExpansionBudget<'_>,
        depth: usize,
    ) -> Result<(), LoaderError> {
        budget.budget.depth(depth)?;
        let node_ids: Vec<_> = graph.nodes().keys().collect();
        for node_id in node_ids {
            let keys: Vec<String> = graph.node(node_id).attributes.keys().cloned().collect();
            for key in keys {
                budget.attribute(&graph.node(node_id).attributes[&key], depth)?;
                let current = graph.node(node_id).attributes[&key].clone();
                let replacement =
                    match current {
                        Attribute::Ref { name, kind } => {
                            match resolve_attribute_binding(
                                &name,
                                call.attributes.get(&name),
                                &function.declaration,
                                fmt_key(&fn_key_of_function(&function.declaration)),
                                if call.name.is_empty() {
                                    format!("{}::{}", call.domain(), call.op_type)
                                } else {
                                    call.name.clone()
                                },
                                kind,
                                |value| value.kind() as i32,
                            )? {
                                Some(AttributeBinding::Supplied(value)) => {
                                    budget.attribute(value, depth)?;
                                    Some(value.clone())
                                }
                                Some(AttributeBinding::Default(default)) => {
                                    budget.budget.attribute_clone(default, depth)?;
                                    Some(crate::graph_builder::convert_attribute(graph, default)?
                                .map(|(_, value)| value)
                                .ok_or_else(|| LoaderError::MalformedFunctionAttribute {
                                    function: fmt_key(&fn_key_of_function(&function.declaration)),
                                    detail: format!(
                                        "default attribute {name:?} has no encoded value"
                                    ),
                                })?)
                                }
                                None => None,
                            }
                        }
                        value => Some(value),
                    };
                if let Some(replacement) = replacement {
                    graph
                        .node_mut(node_id)
                        .attributes_mut()
                        .insert(key, replacement);
                } else {
                    graph.node_mut(node_id).attributes_mut().remove(&key);
                }
            }

            let keys: Vec<String> = graph.node(node_id).attributes.keys().cloned().collect();
            for key in keys {
                if let Some(attribute) = graph.node_mut(node_id).attributes_mut().get_mut(&key) {
                    match attribute {
                        Attribute::Graph(nested) => {
                            bind_graph(nested, call, function, budget, depth + 1)?
                        }
                        Attribute::Graphs(nested) => {
                            for graph in nested {
                                bind_graph(graph, call, function, budget, depth + 1)?;
                            }
                        }
                        _ => {}
                    }
                }
            }
            for attr in graph.node(node_id).attributes.values() {
                budget.attribute(attr, depth)?;
            }
            crate::graph_builder::register_subgraphs(graph, node_id);
        }
        Ok(())
    }

    bind_graph(body, call, function, budget, depth)?;
    crate::validate_constant_value_opsets(body)
}

/// Per-inline claim context: the caller's keep-as-op predicate plus the
/// proto-level metadata needed to evaluate it (value dtypes and per-domain
/// opset). Built once, at the top-level graph, and shared by reference.
struct InlineFilter<'a> {
    keep_as_op: &'a KeepAsOp<'a>,
    value_types: HashMap<String, DataType>,
    opset_of: HashMap<String, u64>,
}

impl InlineFilter<'_> {
    /// Whether `np` (already known to match a declared function) should be kept
    /// as an op rather than inlined.
    fn should_keep(
        &self,
        np: &NodeProto,
        function: &FunctionProto,
        funcs: &HashMap<FnKey, &FunctionProto>,
    ) -> bool {
        let node = claim_view_node(np);
        let opset = self
            .opset_of
            .get(normalize_domain(&np.domain))
            .copied()
            .unwrap_or(1);
        let dtypes: Vec<DataType> = np
            .input
            .iter()
            .map(|name| {
                self.value_types
                    .get(name)
                    .copied()
                    .unwrap_or(DataType::Undefined)
            })
            .collect();
        let local_calls =
            onnx_runtime_ir::function_has_local_calls(function, |domain, name, overload| {
                funcs.contains_key(&(domain.to_owned(), name.to_owned(), overload.to_owned()))
            });
        (self.keep_as_op)(&node, opset, &dtypes, function, local_calls)
    }
}

/// Build a claim-view [`Node`] from a proto call node: op type, normalized
/// domain, scalar attributes, and positional input/output slot presence.
/// Synthetic `ValueId`s preserve arity and optional-slot presence so claim gates
/// that validate port counts see the same structure as a graph-built node while
/// keeping this helper graph-free. Tensor/graph-valued attributes are dropped
/// (claim gates never inspect them).
fn claim_view_node(np: &NodeProto) -> Node {
    let inputs = np
        .input
        .iter()
        .enumerate()
        .map(|(i, s)| (!s.is_empty()).then_some(onnx_runtime_ir::ValueId(i as u32)))
        .collect();
    let outputs = np
        .output
        .iter()
        .enumerate()
        .map(|(i, s)| (!s.is_empty()).then_some(onnx_runtime_ir::ValueId(i as u32)))
        .collect();
    let mut node = Node::new_with_output_slots(NodeId(0), np.op_type.clone(), inputs, outputs);
    node.name = np.name.clone();
    node.set_domain(normalize_domain(&np.domain));
    node.overload = np.overload.clone();
    for ap in &np.attribute {
        if let Some(attr) = scalar_attribute(ap) {
            node.attributes.insert(ap.name.clone(), attr);
        }
    }
    node
}

/// Convert a scalar/list ONNX attribute to its IR form for claim evaluation.
/// Returns `None` for tensor/graph attributes (claim gates never read them).
fn scalar_attribute(ap: &AttributeProto) -> Option<Attribute> {
    use attribute_proto::AttributeType as AT;
    match AT::try_from(ap.r#type).unwrap_or(AT::Undefined) {
        AT::Float => Some(Attribute::Float(ap.f.unwrap_or(0.0))),
        AT::Int => Some(Attribute::Int(ap.i.unwrap_or(0))),
        AT::String => Some(Attribute::String(ap.s.clone().unwrap_or_default())),
        AT::Floats => Some(Attribute::Floats(ap.floats.clone())),
        AT::Ints => Some(Attribute::Ints(ap.ints.clone())),
        AT::Strings => Some(Attribute::Strings(ap.strings.clone())),
        _ => None,
    }
}

/// Elem dtype of a `value_info`/input/output entry, if it is a tensor type.
fn tensor_elem_type(vi: &ValueInfoProto) -> Option<DataType> {
    match vi.r#type.as_ref()?.value.as_ref()? {
        type_proto::Value::TensorType(t) => DataType::from_onnx(t.elem_type),
        _ => None,
    }
}

/// Collect a name -> dtype map for a graph from its `value_info`, formal
/// inputs/outputs, and initializers, so a kept-as-op decision can resolve a
/// function-call node's input dtypes at proto level.
fn collect_value_types(graph: &GraphProto) -> HashMap<String, DataType> {
    let mut map = HashMap::new();
    for vi in graph
        .value_info
        .iter()
        .chain(&graph.input)
        .chain(&graph.output)
    {
        if let Some(dt) = tensor_elem_type(vi) {
            map.insert(vi.name.clone(), dt);
        }
    }
    for init in &graph.initializer {
        if let Some(dt) = DataType::from_onnx(init.data_type) {
            map.entry(init.name.clone()).or_insert(dt);
        }
    }
    map
}

/// Unique identity of a model-local function: `(domain, name, overload)`.
type FnKey = (String, String, String);

fn fn_key_of_function(f: &FunctionProto) -> FnKey {
    (f.domain.clone(), f.name.clone(), f.overload.clone())
}

fn fn_key_of_call(n: &NodeProto) -> FnKey {
    (n.domain.clone(), n.op_type.clone(), n.overload.clone())
}

/// Expand every call to a model-local function in `model` into the function's
/// body, so the returned `ModelProto`'s graph (and all nested subgraphs) contain
/// only calls to ops the runtime has kernels for.
///
/// When `model.functions` is empty this is a no-op and the input is borrowed
/// back unchanged (`Cow::Borrowed`). Otherwise a rewritten owned `ModelProto`
/// is returned with `functions` cleared and function opset imports merged in.
pub fn inline_functions<'a>(
    model: &'a ModelProto,
    limits: &OnnxLoadLimits,
) -> Result<Cow<'a, ModelProto>, LoaderError> {
    inline_functions_impl(model, None, limits)
}

/// Like [`inline_functions`], but a matched function-call node is **kept as an
/// op** (not inlined) whenever `keep_as_op` returns `true` for it — the general
/// "keep-as-op iff a kernel claims it, else inline" policy. `keep_as_op` is
/// evaluated only on nodes that match a declared function; every other node,
/// and every function the predicate declines, inlines exactly as
/// [`inline_functions`] would, so the default path is unchanged.
pub fn inline_functions_filtered<'a>(
    model: &'a ModelProto,
    keep_as_op: &KeepAsOp<'_>,
    limits: &OnnxLoadLimits,
) -> Result<Cow<'a, ModelProto>, LoaderError> {
    inline_functions_impl(model, Some(keep_as_op), limits)
}

fn inline_functions_impl<'a>(
    model: &'a ModelProto,
    keep_as_op: Option<&KeepAsOp<'_>>,
    limits: &OnnxLoadLimits,
) -> Result<Cow<'a, ModelProto>, LoaderError> {
    if model.functions.is_empty() {
        return Ok(Cow::Borrowed(model));
    }

    let mut funcs: HashMap<FnKey, &FunctionProto> = HashMap::new();
    for f in &model.functions {
        funcs.insert(fn_key_of_function(f), f);
    }

    let graph = model
        .graph
        .as_ref()
        .ok_or_else(|| LoaderError::GraphBuild("ModelProto has no graph".into()))?;
    let mut budget = ExpansionBudget::new(limits);
    // Merging function imports must not reinterpret a source Constant.
    validate_proto_constant_opsets(&graph.node, &model.opset_import, limits, 0)?;

    // Claim context (value dtypes + per-domain opset) for the keep-as-op
    // predicate, built once from the (merged) top-level metadata. `None` when no
    // predicate is supplied, so the fast path allocates nothing extra.
    let filter = keep_as_op.map(|keep| {
        let mut opset_of: HashMap<String, u64> = HashMap::new();
        for o in merged_opset_imports(model) {
            if o.version > 0 {
                opset_of.insert(normalize_domain(&o.domain).to_string(), o.version as u64);
            }
        }
        InlineFilter {
            keep_as_op: keep,
            value_types: collect_value_types(graph),
            opset_of,
        }
    });

    let mut counter: usize = 0;
    let mut stack: Vec<FnKey> = Vec::new();
    // Every value name already in use model-wide, so generated internal names
    // can be allocated to be globally fresh (BUG 4). Updated as inlining adds
    // new node outputs.
    let mut used: HashSet<String> = HashSet::new();
    collect_used_names(graph, &mut used);
    // Set when inlining synthesizes any default-domain (`""`/`ai.onnx`) node,
    // e.g. a boundary `Identity` alias, so we can guarantee the model declares a
    // default-domain opset import for it (BUG 3 regression).
    let mut synthesized_default = false;
    let new_graph = inline_graph(
        graph,
        &funcs,
        &mut counter,
        &mut stack,
        &mut used,
        &mut synthesized_default,
        filter.as_ref(),
        &mut budget,
        0,
    )?;

    // Clone only retained header fields. Cloning the source graph/functions
    // first would allocate the very expansion we are trying to admit.
    for training in &model.training_info {
        if let Some(g) = &training.initialization {
            budget.graph_structure(g, 0)?;
            budget.tensors.graph(g)?;
        }
        if let Some(g) = &training.algorithm {
            budget.graph_structure(g, 0)?;
            budget.tensors.graph(g)?;
        }
        budget.bytes(training.encoded_len())?;
    }
    for value in &model.metadata_props {
        budget.items(1)?;
        budget.bytes(value.encoded_len())?;
    }
    for value in &model.configuration {
        budget.items(1)?;
        budget.bytes(value.encoded_len())?;
    }
    for text in [
        &model.producer_name,
        &model.producer_version,
        &model.domain,
        &model.doc_string,
    ] {
        budget.bytes(text.len())?;
    }
    let mut out = ModelProto {
        ir_version: model.ir_version,
        producer_name: model.producer_name.clone(),
        producer_version: model.producer_version.clone(),
        domain: model.domain.clone(),
        model_version: model.model_version,
        doc_string: model.doc_string.clone(),
        graph: Some(new_graph),
        opset_import: merged_opset_imports(model),
        metadata_props: model.metadata_props.clone(),
        training_info: model.training_info.clone(),
        functions: Vec::new(),
        configuration: model.configuration.clone(),
    };
    if synthesized_default {
        ensure_default_opset_import(&mut out.opset_import);
    }
    out.functions.clear();
    Ok(Cow::Owned(out))
}

fn validate_proto_constant_opsets(
    nodes: &[NodeProto],
    imports: &[OperatorSetIdProto],
    limits: &OnnxLoadLimits,
    depth: usize,
) -> Result<(), LoaderError> {
    fn walk(
        nodes: &[NodeProto],
        opset: u64,
        limits: &OnnxLoadLimits,
        depth: usize,
    ) -> Result<(), LoaderError> {
        crate::limits::check("nesting_depth", depth, limits.nesting_depth.get())?;
        for node in nodes {
            if node.op_type == "Constant" && normalize_domain(&node.domain).is_empty() {
                for attr in &node.attribute {
                    if attr.name == "value"
                        && let Some(tensor) = &attr.t
                        && let Some(dtype) = DataType::from_onnx(tensor.data_type)
                    {
                        crate::validate_constant_value_opset(dtype, opset, || node_label(node))?;
                    }
                }
            }
            for attr in &node.attribute {
                if let Some(graph) = &attr.g {
                    walk(&graph.node, opset, limits, depth + 1)?;
                }
                for graph in &attr.graphs {
                    walk(&graph.node, opset, limits, depth + 1)?;
                }
            }
        }
        Ok(())
    }

    let opset = imports
        .iter()
        .find(|import| normalize_domain(&import.domain).is_empty())
        .and_then(|import| u64::try_from(import.version).ok())
        .unwrap_or(0);
    walk(nodes, opset, limits, depth)
}

/// Conservative default `ai.onnx` opset version used only when inlining
/// synthesizes a default-domain node but the model (and its functions) declared
/// no default-domain opset import at all — a valid ONNX model that, e.g., only
/// called custom-domain functions. Any version ≥ 1 satisfies loader validation.
const DEFAULT_ONNX_OPSET_VERSION: i64 = 17;

/// Canonical map key for an opset-import domain: every spelling of the default
/// domain collapses to a single key so duplicates cannot survive merging.
const DEFAULT_DOMAIN_KEY: &str = "";

fn domain_key(domain: &str) -> String {
    if is_default_domain(domain) {
        DEFAULT_DOMAIN_KEY.to_string()
    } else {
        domain.to_string()
    }
}

/// Ensure `imports` contains a default-domain (`""`/`ai.onnx`) opset entry so a
/// synthesized default-domain node (e.g. a boundary `Identity`) passes loader
/// validation. An existing default-domain import (under either spelling) is left
/// untouched — never downgraded, never duplicated.
fn ensure_default_opset_import(imports: &mut Vec<OperatorSetIdProto>) {
    let has_default = imports.iter().any(|o| is_default_domain(&o.domain));
    if !has_default {
        imports.push(OperatorSetIdProto {
            domain: String::new(),
            version: DEFAULT_ONNX_OPSET_VERSION,
        });
    }
}

/// Merge every function's `opset_import` into the model's, taking the highest
/// version per domain. Preserves the model's original import ordering, then
/// appends any domains introduced solely by functions (in first-seen order).
///
/// The default domain is canonicalized: `""` and `"ai.onnx"` collapse to a
/// SINGLE entry at the highest contributed version, so a model importing
/// `"ai.onnx"` plus a function (or synthesized Identity path) contributing `""`
/// never yields two logically-duplicate default-domain imports. The emitted
/// default entry keeps the model's original spelling if it declared one (so we
/// don't gratuitously rewrite `"ai.onnx"`→`""`); otherwise it is spelled `""`.
fn merged_opset_imports(model: &ModelProto) -> Vec<OperatorSetIdProto> {
    let mut order: Vec<String> = Vec::new();
    let mut best: HashMap<String, i64> = HashMap::new();
    // Preferred spelling for the emitted default-domain entry: the model's
    // original spelling if it imported the default domain, else `""`.
    let mut default_spelling: Option<String> = None;
    let mut note = |domain: &str, version: i64, from_model: bool| {
        if from_model && is_default_domain(domain) && default_spelling.is_none() {
            default_spelling = Some(domain.to_string());
        }
        let key = domain_key(domain);
        match best.entry(key.clone()) {
            std::collections::hash_map::Entry::Occupied(mut e) => {
                if version > *e.get() {
                    *e.get_mut() = version;
                }
            }
            std::collections::hash_map::Entry::Vacant(e) => {
                order.push(key);
                e.insert(version);
            }
        }
    };
    for o in &model.opset_import {
        note(&o.domain, o.version, true);
    }
    for f in &model.functions {
        for o in &f.opset_import {
            note(&o.domain, o.version, false);
        }
    }
    order
        .into_iter()
        .map(|key| {
            let version = best[&key];
            let domain = if key == DEFAULT_DOMAIN_KEY {
                default_spelling.clone().unwrap_or_default()
            } else {
                key
            };
            OperatorSetIdProto { domain, version }
        })
        .collect()
}

/// Rewrite `gp` so its node list contains no calls to any declared function.
/// Regular nodes are kept (with their control-flow subgraphs recursively
/// inlined); function-call nodes are replaced by their expanded bodies.
#[allow(clippy::too_many_arguments)]
fn inline_graph(
    gp: &GraphProto,
    funcs: &HashMap<FnKey, &FunctionProto>,
    counter: &mut usize,
    stack: &mut Vec<FnKey>,
    used: &mut HashSet<String>,
    synthesized_default: &mut bool,
    filter: Option<&InlineFilter<'_>>,
    budget: &mut ExpansionBudget<'_>,
    depth: usize,
) -> Result<GraphProto, LoaderError> {
    budget.graph_header(gp, depth)?;
    let mut out = GraphProto {
        node: Vec::new(),
        name: gp.name.clone(),
        initializer: gp.initializer.clone(),
        sparse_initializer: gp.sparse_initializer.clone(),
        doc_string: gp.doc_string.clone(),
        input: gp.input.clone(),
        output: gp.output.clone(),
        value_info: gp.value_info.clone(),
        quantization_annotation: gp.quantization_annotation.clone(),
        metadata_props: gp.metadata_props.clone(),
    };
    for node in &gp.node {
        let first = out.node.len();
        expand_node(
            node,
            funcs,
            counter,
            stack,
            used,
            synthesized_default,
            filter,
            &mut out.node,
            budget,
            depth,
        )?;
        if funcs.contains_key(&fn_key_of_call(node)) {
            // FunctionProto uses Constant for literal tensors. Make their
            // storage visible to providers before operator placement.
            let expanded = out.node.split_off(first);
            for expanded_node in expanded {
                if let Some(tensor) =
                    function_tensor_initializer(&expanded_node, &node.output, &out.output)
                {
                    out.initializer.push(tensor);
                } else {
                    out.node.push(expanded_node);
                }
            }
        }
    }
    Ok(out)
}

fn function_tensor_initializer(
    node: &NodeProto,
    call_outputs: &[String],
    outputs: &[crate::proto::onnx::ValueInfoProto],
) -> Option<crate::proto::onnx::TensorProto> {
    let ([output], [attribute]) = (node.output.as_slice(), node.attribute.as_slice()) else {
        return None;
    };
    if !onnx_runtime_ir::is_default_domain(&node.domain)
        || node.op_type != "Constant"
        || !node.overload.is_empty()
        || !node.input.is_empty()
        || output.is_empty()
        || call_outputs.contains(output)
        || outputs.iter().any(|value| &value.name == output)
        || attribute.name != "value"
    {
        return None;
    }
    let tensor = attribute.t.as_ref()?;
    if !tensor.external_data.is_empty()
        || tensor.data_location == crate::proto::onnx::tensor_proto::DataLocation::External as i32
    {
        return None;
    }
    let mut tensor = tensor.clone();
    tensor.name.clone_from(output);
    Some(tensor)
}

/// Append the fully-inlined form of `node` to `sink`. If `node` calls a
/// function, its body (recursively inlined) is appended — unless `filter` keeps
/// it as an op, in which case the call node is emitted unchanged (with its
/// subgraph attributes still recursively inlined). Otherwise the node is
/// appended with its subgraph attributes recursively inlined.
#[allow(clippy::too_many_arguments)]
fn expand_node(
    node: &NodeProto,
    funcs: &HashMap<FnKey, &FunctionProto>,
    counter: &mut usize,
    stack: &mut Vec<FnKey>,
    used: &mut HashSet<String>,
    synthesized_default: &mut bool,
    filter: Option<&InlineFilter<'_>>,
    sink: &mut Vec<NodeProto>,
    budget: &mut ExpansionBudget<'_>,
    depth: usize,
) -> Result<(), LoaderError> {
    budget.visit(depth)?;
    if let Some(func) = funcs.get(&fn_key_of_call(node)) {
        // Keep-as-op: a fused kernel claims this call, so leave it as an op node
        // for the executor to dispatch (still inline any control-flow subgraph
        // bodies it carries, for generality).
        if filter.is_some_and(|f| f.should_keep(node, func, funcs)) {
            sink.push(inline_subgraph_attrs(
                node,
                funcs,
                counter,
                stack,
                used,
                synthesized_default,
                filter,
                budget,
                depth,
            )?);
        } else {
            instantiate(
                node,
                func,
                funcs,
                counter,
                stack,
                used,
                synthesized_default,
                filter,
                sink,
                budget,
                depth + 1,
            )?;
        }
    } else {
        sink.push(inline_subgraph_attrs(
            node,
            funcs,
            counter,
            stack,
            used,
            synthesized_default,
            filter,
            budget,
            depth,
        )?);
    }
    Ok(())
}

/// Return a copy of `node` whose `Graph`/`Graphs` attribute bodies have had any
/// function calls inside them inlined.
#[allow(clippy::too_many_arguments)]
fn inline_subgraph_attrs(
    node: &NodeProto,
    funcs: &HashMap<FnKey, &FunctionProto>,
    counter: &mut usize,
    stack: &mut Vec<FnKey>,
    used: &mut HashSet<String>,
    synthesized_default: &mut bool,
    filter: Option<&InlineFilter<'_>>,
    budget: &mut ExpansionBudget<'_>,
    depth: usize,
) -> Result<NodeProto, LoaderError> {
    budget.node_clone(node, depth)?;
    let mut out = node.clone();
    for attr in &mut out.attribute {
        if let Some(g) = attr.g.as_mut() {
            *g = inline_graph(
                g,
                funcs,
                counter,
                stack,
                used,
                synthesized_default,
                filter,
                budget,
                depth + 1,
            )?;
        }
        for g in &mut attr.graphs {
            *g = inline_graph(
                g,
                funcs,
                counter,
                stack,
                used,
                synthesized_default,
                filter,
                budget,
                depth + 1,
            )?;
        }
    }
    Ok(out)
}

/// Expand a single function call: substitute actual arguments and attributes
/// into a fresh copy of the function body, then recursively inline any calls the
/// body itself makes. Appends the resulting primitive nodes to `sink`.
#[allow(clippy::too_many_arguments)]
fn instantiate(
    call: &NodeProto,
    func: &FunctionProto,
    funcs: &HashMap<FnKey, &FunctionProto>,
    counter: &mut usize,
    stack: &mut Vec<FnKey>,
    used: &mut HashSet<String>,
    synthesized_default: &mut bool,
    filter: Option<&InlineFilter<'_>>,
    sink: &mut Vec<NodeProto>,
    budget: &mut ExpansionBudget<'_>,
    depth: usize,
) -> Result<(), LoaderError> {
    budget.depth(depth)?;
    let key = fn_key_of_function(func);

    if stack.contains(&key) {
        let mut chain: Vec<String> = stack.iter().map(fmt_key).collect();
        chain.push(fmt_key(&key));
        return Err(LoaderError::RecursiveFunction {
            function: fmt_key(&key),
            chain: chain.join(" -> "),
        });
    }

    // Arity: passing *more* actuals than the function declares is illegal;
    // passing fewer is allowed (trailing optionals omitted, mapped to absent).
    if call.input.len() > func.input.len() {
        return Err(LoaderError::FunctionArityMismatch {
            function: fmt_key(&key),
            node: node_label(call),
            kind: "input",
            formal: func.input.len(),
            actual: call.input.len(),
        });
    }
    if call.output.len() > func.output.len() {
        return Err(LoaderError::FunctionArityMismatch {
            function: fmt_key(&key),
            node: node_label(call),
            kind: "output",
            formal: func.output.len(),
            actual: call.output.len(),
        });
    }

    // Only an actually expanded declaration is inspected; a claimed function
    // remains opaque and does not spend budget on its unused body.
    for node in &func.node {
        budget.node_structure(node, depth)?;
    }
    for names in [&func.input, &func.output] {
        budget.items(names.len())?;
        for name in names {
            budget.bytes(name.len())?;
        }
    }
    validate_proto_constant_opsets(&func.node, &func.opset_import, budget.limits, depth)?;
    let inst_id = *counter;
    *counter = counter.checked_add(1).ok_or(LoaderError::LoadLimit {
        limit: "expanded_nodes",
        requested: usize::MAX,
        maximum: budget.limits.expanded_nodes.get(),
    })?;

    // The set of formal names actually produced by a body node. A formal output
    // that is *not* produced is a pass-through of an input (or otherwise-defined
    // value) and needs a boundary alias rather than a rename (BUG 3).
    let produced: HashSet<&str> = func
        .node
        .iter()
        .flat_map(|n| n.output.iter())
        .filter(|o| !o.is_empty())
        .map(String::as_str)
        .collect();

    // 1. Value remapping: formals -> actuals, everything else -> globally fresh.
    let mut rename: HashMap<String, String> = HashMap::new();
    // Boundary `Identity` aliases (src_actual -> dst_actual) for pass-through
    // outputs whose name aliases an input/other output (BUG 3).
    let mut aliases: Vec<(String, String)> = Vec::new();

    for (i, formal) in func.input.iter().enumerate() {
        if formal.is_empty() {
            continue;
        }
        let actual = call.input.get(i).cloned().unwrap_or_default();
        rename.insert(formal.clone(), actual);
    }
    for (j, formal) in func.output.iter().enumerate() {
        if formal.is_empty() {
            continue;
        }
        let actual = call.output.get(j).cloned().unwrap_or_default();
        if produced.contains(formal.as_str()) {
            // Genuinely produced by the body: consumers read the output actual.
            rename.insert(formal.clone(), actual);
        } else if let Some(src) = rename.get(formal) {
            // Pass-through: the formal is already bound (e.g. it is also an
            // input, or an earlier output). Keep body references reading the
            // source, and emit a boundary alias to the output actual.
            if !actual.is_empty() && src != &actual {
                aliases.push((src.clone(), actual));
            }
        } else {
            // Output not produced and not otherwise bound: map it directly.
            rename.insert(formal.clone(), actual);
        }
    }
    // Fresh, globally-unique names for internal (non-formal) body value names.
    for bn in &func.node {
        for name in bn.input.iter().chain(bn.output.iter()) {
            if name.is_empty() || rename.contains_key(name) {
                continue;
            }
            let fresh = fresh_name(name, inst_id, used);
            rename.insert(name.clone(), fresh);
        }
    }

    // 2. Attribute binding + value renaming for each body node.
    stack.push(key.clone());
    let result = (|| {
        let mut instantiated: Vec<NodeProto> = Vec::new();
        for (idx, bn) in func.node.iter().enumerate() {
            budget.node_clone(bn, depth)?;
            let mut nn = bn.clone();

            // Rename node name to a fresh unique one to avoid duplicate-name
            // collisions between instantiations.
            nn.name = if bn.name.is_empty() {
                format!("__fn{inst_id}_n{idx}")
            } else {
                format!("__fn{inst_id}_{}", bn.name)
            };

            // Bind attributes (resolve ref_attr_name against the call site) at
            // every depth, including nodes inside control-flow subgraphs (BUG 1).
            bind_node_attributes(&mut nn, call, func, &key, budget, depth)?;

            // Rename value references (inputs/outputs + captured names inside
            // any control-flow subgraph attributes, scope-aware).
            rename_value_refs(&mut nn, &rename);

            instantiated.push(nn);
        }

        // A tensor-valued attribute may have arrived through a formal binding.
        validate_proto_constant_opsets(&instantiated, &func.opset_import, budget.limits, depth)?;

        // Boundary `Identity` aliases for pass-through outputs (BUG 3). Appended
        // last so their source values are already produced. `Identity` is a
        // default-domain op, so record that we synthesized one to guarantee the
        // model declares a default-domain opset import (BUG 3 regression).
        for (k, (src, dst)) in aliases.iter().enumerate() {
            budget.visit(depth)?;
            budget.items(3)?;
            budget.bytes(
                src.len()
                    .checked_add(dst.len())
                    .ok_or(LoaderError::LoadLimit {
                        limit: "binary_bytes",
                        requested: usize::MAX,
                        maximum: budget.limits.binary_bytes.get(),
                    })?,
            )?;
            *synthesized_default = true;
            instantiated.push(NodeProto {
                op_type: "Identity".to_string(),
                input: vec![src.clone()],
                output: vec![dst.clone()],
                name: format!("__fn{inst_id}_alias{k}"),
                ..Default::default()
            });
        }

        // 3. Recursively inline any function calls the body itself makes.
        let mut expanded: Vec<NodeProto> = Vec::new();
        for n in &instantiated {
            expand_node(
                n,
                funcs,
                counter,
                stack,
                used,
                synthesized_default,
                filter,
                &mut expanded,
                budget,
                depth,
            )?;
        }
        Ok::<Vec<NodeProto>, LoaderError>(expanded)
    })();
    stack.pop();

    sink.extend(result?);
    Ok(())
}

/// Bind a body node's attributes for a specific instantiation, recursing into
/// any control-flow subgraph so that `ref_attr_name` references carried by
/// nested nodes are resolved against the same call site (BUG 1).
fn bind_node_attributes(
    node: &mut NodeProto,
    call: &NodeProto,
    func: &FunctionProto,
    key: &FnKey,
    budget: &mut ExpansionBudget<'_>,
    depth: usize,
) -> Result<(), LoaderError> {
    budget.depth(depth)?;
    let mut bound: Vec<AttributeProto> = Vec::with_capacity(node.attribute.len());
    for attr in &node.attribute {
        if let Some(mut resolved) = bind_attribute(attr, call, func, key, budget, depth)? {
            if let Some(g) = resolved.g.as_mut() {
                for sub in &mut g.node {
                    bind_node_attributes(sub, call, func, key, budget, depth + 1)?;
                }
            }
            for g in &mut resolved.graphs {
                for sub in &mut g.node {
                    bind_node_attributes(sub, call, func, key, budget, depth + 1)?;
                }
            }
            bound.push(resolved);
        }
    }
    node.attribute = bound;
    Ok(())
}

/// Resolve a body-node attribute for a specific instantiation.
///
/// * Literal attribute (`ref_attr_name` empty): kept unchanged.
/// * Reference attribute (`ref_attr_name = A`): replaced by the call-site
///   attribute `A`, else the function's default for `A`, else dropped (if `A` is
///   optional) or an error (if `A` is required). The emitted attribute keeps the
///   body attribute's `name` and has `ref_attr_name` cleared.
///
/// Returns `Ok(None)` when the attribute should be omitted from the node.
fn bind_attribute(
    attr: &AttributeProto,
    call: &NodeProto,
    func: &FunctionProto,
    key: &FnKey,
    budget: &mut ExpansionBudget<'_>,
    depth: usize,
) -> Result<Option<AttributeProto>, LoaderError> {
    if attr.ref_attr_name.is_empty() {
        budget.attribute_clone(attr, depth)?;
        return Ok(Some(attr.clone()));
    }
    let a = &attr.ref_attr_name;
    let source = resolve_attribute_binding(
        a,
        call.attribute.iter().find(|attribute| &attribute.name == a),
        func,
        fmt_key(key),
        node_label(call),
        attribute_proto::AttributeType::try_from(attr.r#type).map_err(|_| {
            LoaderError::GraphBuild(format!(
                "function {} attribute {:?} references {:?} with unknown ONNX AttributeType {}; supply a valid reference kind",
                fmt_key(key), attr.name, a, attr.r#type
            ))
        })?,
        |value| value.r#type,
    )?;
    let mut bound = match source {
        Some(AttributeBinding::Supplied(value)) | Some(AttributeBinding::Default(value)) => {
            budget.attribute_clone(value, depth)?;
            value.clone()
        }
        None => return Ok(None),
    };
    bound.name = attr.name.clone();
    bound.ref_attr_name.clear();
    Ok(Some(bound))
}

/// Apply `rename` to a node's value references: its inputs, its outputs, and any
/// value names captured inside its control-flow subgraph attributes. A name of
/// `""` (absent optional) is left untouched; a name absent from `rename` is left
/// as-is (subgraph-local names live in their own scope).
///
/// The node's own inputs/outputs live in the function-body scope, so they are
/// remapped directly. Subgraph attributes are remapped scope-aware
/// ([`rename_subgraph_refs`]).
fn rename_value_refs(node: &mut NodeProto, rename: &HashMap<String, String>) {
    for name in node.input.iter_mut().chain(node.output.iter_mut()) {
        if let Some(new) = rename.get(name.as_str()) {
            *name = new.clone();
        }
    }
    for attr in &mut node.attribute {
        if let Some(g) = attr.g.as_mut() {
            rename_subgraph_refs(g, rename);
        }
        for g in &mut attr.graphs {
            rename_subgraph_refs(g, rename);
        }
    }
}

/// Scope-aware renaming of outer-scope value captures inside a subgraph (BUG 2).
///
/// ONNX subgraphs have their own lexical scope. A subgraph's graph inputs,
/// initializers, and node outputs are *locals* that shadow any outer name, so
/// they must not be remapped. Only genuine captures of the enclosing scope —
/// node inputs, `GraphProto.output` entries, and `GraphProto.value_info`
/// entries that directly name a captured value — are rewritten to the outer
/// actual. Shadowing is restored on descent into deeper subgraphs by
/// recomputing the local set at each level.
fn rename_subgraph_refs(gp: &mut GraphProto, rename: &HashMap<String, String>) {
    // Names locally bound in this subgraph shadow the outer scope.
    let mut locals: HashSet<&str> = HashSet::new();
    for i in &gp.input {
        if !i.name.is_empty() {
            locals.insert(i.name.as_str());
        }
    }
    for init in &gp.initializer {
        if !init.name.is_empty() {
            locals.insert(init.name.as_str());
        }
    }
    // Sparse initializers are also initializers (schema: GraphProto.
    // sparse_initializer), hence local bindings that shadow outer names.
    for sparse in &gp.sparse_initializer {
        if let Some(values) = &sparse.values
            && !values.name.is_empty()
        {
            locals.insert(values.name.as_str());
        }
    }
    for n in &gp.node {
        for o in &n.output {
            if !o.is_empty() {
                locals.insert(o.as_str());
            }
        }
    }

    // Effective remap for this scope: outer captures minus anything shadowed.
    let effective: HashMap<String, String> = rename
        .iter()
        .filter(|(k, _)| !locals.contains(k.as_str()))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();

    for n in &mut gp.node {
        for name in n.input.iter_mut().chain(n.output.iter_mut()) {
            if let Some(new) = effective.get(name.as_str()) {
                *name = new.clone();
            }
        }
        // Recurse into deeper subgraphs with this scope's effective map so a
        // name shadowed here stays shadowed, and is restored on the way out.
        for attr in &mut n.attribute {
            if let Some(g) = attr.g.as_mut() {
                rename_subgraph_refs(g, &effective);
            }
            for g in &mut attr.graphs {
                rename_subgraph_refs(g, &effective);
            }
        }
    }

    // A subgraph output that directly names a captured value must follow it.
    for o in &mut gp.output {
        if let Some(new) = effective.get(o.name.as_str()) {
            o.name = new.clone();
        }
    }

    // Captured outer values may also appear in `value_info`; update non-shadowed
    // entries alongside `node` and `output` while leaving local entries intact.
    // Drop entries mapped to an absent optional (`""`) and coalesce duplicate
    // final names (e.g. when one call passes the same actual to two formals).
    let mut coalesced: Vec<ValueInfoProto> = Vec::with_capacity(gp.value_info.len());
    let mut seen: HashMap<String, usize> = HashMap::with_capacity(gp.value_info.len());
    for mut vi in std::mem::take(&mut gp.value_info) {
        if let Some(new) = effective.get(vi.name.as_str()) {
            vi.name = new.clone();
        }
        if vi.name.is_empty() {
            continue;
        }
        if let Some(&idx) = seen.get(&vi.name) {
            let existing = &mut coalesced[idx];
            if existing.r#type.is_none() {
                existing.r#type = vi.r#type;
            }
            if existing.doc_string.is_empty() {
                existing.doc_string = vi.doc_string;
            }
            for prop in vi.metadata_props {
                if !existing.metadata_props.iter().any(|p| p.key == prop.key) {
                    existing.metadata_props.push(prop);
                }
            }
        } else {
            seen.insert(vi.name.clone(), coalesced.len());
            coalesced.push(vi);
        }
    }
    gp.value_info = coalesced;
}

/// Collect every value name in use within `gp` (and its nested subgraphs):
/// graph inputs/outputs, initializers, value_info, and all node inputs/outputs.
/// Used to allocate globally-fresh generated names (BUG 4).
fn collect_used_names(gp: &GraphProto, used: &mut HashSet<String>) {
    for i in &gp.input {
        if !i.name.is_empty() {
            used.insert(i.name.clone());
        }
    }
    for o in &gp.output {
        if !o.name.is_empty() {
            used.insert(o.name.clone());
        }
    }
    for init in &gp.initializer {
        if !init.name.is_empty() {
            used.insert(init.name.clone());
        }
    }
    for sparse in &gp.sparse_initializer {
        if let Some(values) = &sparse.values
            && !values.name.is_empty()
        {
            used.insert(values.name.clone());
        }
    }
    for vi in &gp.value_info {
        if !vi.name.is_empty() {
            used.insert(vi.name.clone());
        }
    }
    for n in &gp.node {
        for name in n.input.iter().chain(n.output.iter()) {
            if !name.is_empty() {
                used.insert(name.clone());
            }
        }
        for attr in &n.attribute {
            if let Some(g) = &attr.g {
                collect_used_names(g, used);
            }
            for g in &attr.graphs {
                collect_used_names(g, used);
            }
        }
    }
}

/// Allocate a generated name for internal body value `base`, guaranteed unique
/// against every name already in use `used` (BUG 4). The chosen name is added to
/// `used` so subsequent allocations remain distinct.
fn fresh_name(base: &str, inst_id: usize, used: &mut HashSet<String>) -> String {
    let mut candidate = format!("__fn{inst_id}_{base}");
    let mut suffix = 0usize;
    while used.contains(&candidate) {
        suffix += 1;
        candidate = format!("__fn{inst_id}_{base}__{suffix}");
    }
    used.insert(candidate.clone());
    candidate
}

fn fmt_key(key: &FnKey) -> String {
    let (domain, name, overload) = key;
    let d = if domain.is_empty() { "ai.onnx" } else { domain };
    if overload.is_empty() {
        format!("{d}::{name}")
    } else {
        format!("{d}::{name}:{overload}")
    }
}

fn node_label(n: &NodeProto) -> String {
    if n.name.is_empty() {
        format!("<{}::{} (unnamed)>", n.domain, n.op_type)
    } else {
        n.name.clone()
    }
}

#[cfg(test)]
mod expansion_limit_tests {
    use super::*;
    use std::num::NonZeroUsize;

    fn call(name: &str) -> NodeProto {
        NodeProto {
            domain: "local".into(),
            op_type: name.into(),
            ..Default::default()
        }
    }
    fn model() -> ModelProto {
        ModelProto {
            graph: Some(GraphProto {
                node: vec![call("Top")],
                ..Default::default()
            }),
            functions: vec![
                FunctionProto {
                    domain: "local".into(),
                    name: "Top".into(),
                    node: vec![call("Leaf"), call("Leaf")],
                    ..Default::default()
                },
                FunctionProto {
                    domain: "local".into(),
                    name: "Leaf".into(),
                    node: vec![NodeProto {
                        op_type: "Identity".into(),
                        ..Default::default()
                    }],
                    ..Default::default()
                },
            ],
            ..Default::default()
        }
    }
    #[test]
    fn acyclic_expansion_is_bounded_and_retry_does_not_mutate_source() {
        let source = model();
        let limits = OnnxLoadLimits {
            expanded_nodes: NonZeroUsize::new(4).unwrap(),
            ..Default::default()
        };
        assert!(matches!(
            inline_functions(&source, &limits),
            Err(LoaderError::LoadLimit {
                limit: "expanded_nodes",
                ..
            })
        ));
        let expanded = inline_functions(&source, &OnnxLoadLimits::default()).unwrap();
        assert_eq!(expanded.graph.as_ref().unwrap().node.len(), 2);
        assert_eq!(source.graph.as_ref().unwrap().node.len(), 1);
        assert_eq!(source.functions.len(), 2);
    }
    #[test]
    fn expansion_depth_is_checked_before_cloning_next_body() {
        let source = model();
        let limits = OnnxLoadLimits {
            nesting_depth: NonZeroUsize::new(1).unwrap(),
            ..Default::default()
        };
        assert!(matches!(
            inline_functions(&source, &limits),
            Err(LoaderError::LoadLimit {
                limit: "nesting_depth",
                ..
            })
        ));
    }
    #[test]
    fn kept_function_does_not_expand_or_inspect_its_recursive_body() {
        let mut source = model();
        source.functions[0].node = vec![call("Top")];
        let limits = OnnxLoadLimits {
            nesting_depth: NonZeroUsize::new(1).unwrap(),
            expanded_nodes: NonZeroUsize::new(3).unwrap(),
            ..Default::default()
        };
        let result = inline_functions_filtered(&source, &|_, _, _, _, _| true, &limits).unwrap();
        assert_eq!(result.graph.as_ref().unwrap().node[0].op_type, "Top");
    }
    #[test]
    fn repeated_default_tensor_attributes_are_charged_before_materialization() {
        let tensor_attr = AttributeProto {
            name: "weight".into(),
            r#type: attribute_proto::AttributeType::Tensor as i32,
            t: Some(crate::proto::onnx::TensorProto {
                data_type: 1,
                raw_data: vec![0; 32],
                ..Default::default()
            }),
            ..Default::default()
        };
        let mut source = model();
        source.functions[1].attribute_proto = vec![tensor_attr];
        source.functions[1].node[0].attribute = vec![AttributeProto {
            name: "value".into(),
            ref_attr_name: "weight".into(),
            r#type: attribute_proto::AttributeType::Tensor as i32,
            ..Default::default()
        }];
        let limits = OnnxLoadLimits {
            inline_tensor_bytes: NonZeroUsize::new(40).unwrap(),
            ..Default::default()
        };
        assert!(matches!(
            inline_functions(&source, &limits),
            Err(LoaderError::LoadLimit {
                limit: "inline_tensor_bytes",
                ..
            })
        ));
    }
    fn repeated_attribute_model(attribute: AttributeProto, op_type: &str) -> ModelProto {
        ModelProto {
            graph: Some(GraphProto {
                node: (0..12)
                    .map(|i| NodeProto {
                        output: vec![format!("y{i}")],
                        ..call("Leaf")
                    })
                    .collect(),
                ..Default::default()
            }),
            opset_import: vec![OperatorSetIdProto {
                domain: String::new(),
                version: 13,
            }],
            functions: vec![FunctionProto {
                domain: "local".into(),
                name: "Leaf".into(),
                output: vec!["w".into()],
                opset_import: vec![OperatorSetIdProto {
                    domain: String::new(),
                    version: 13,
                }],
                node: vec![NodeProto {
                    op_type: op_type.into(),
                    output: vec!["w".into()],
                    attribute: vec![attribute],
                    ..Default::default()
                }],
                ..Default::default()
            }],
            ..Default::default()
        }
    }
    fn assert_source_admitted_expansion_rejected(source: ModelProto, maximum: usize) {
        let limits = OnnxLoadLimits {
            proto_items: NonZeroUsize::new(maximum).unwrap(),
            ..Default::default()
        };
        let bytes = source.encode_to_vec();
        crate::proto::admit_model(&bytes, &limits)
            .expect("compact source must fit the same item cap");
        assert!(matches!(
            inline_functions(&source, &limits),
            Err(LoaderError::LoadLimit {
                limit: "proto_items",
                ..
            })
        ));
        let healthy = inline_functions(&source, &OnnxLoadLimits::default()).unwrap();
        assert_eq!(healthy.graph.as_ref().unwrap().node.len(), 12);
        // This independently proves that the final representation, rather than
        // merely conservative transient clone work, exceeds the selected cap.
        assert!(matches!(
            crate::proto::admit_model(&healthy.encode_to_vec(), &limits),
            Err(LoaderError::LoadLimit {
                limit: "proto_items",
                ..
            })
        ));
        assert_eq!(source.functions.len(), 1);
    }
    #[test]
    fn admitted_function_tensor_dims_cannot_bypass_expanded_item_limit() {
        let attribute = AttributeProto {
            name: "value".into(),
            r#type: attribute_proto::AttributeType::Tensor as i32,
            t: Some(crate::proto::onnx::TensorProto {
                dims: vec![1; 40],
                data_type: 1,
                float_data: vec![1.0],
                ..Default::default()
            }),
            ..Default::default()
        };
        assert_source_admitted_expansion_rejected(
            repeated_attribute_model(attribute, "Constant"),
            256,
        );
    }
    #[test]
    fn admitted_function_type_shape_cannot_bypass_expanded_item_limit() {
        let attribute = AttributeProto {
            name: "annotation".into(), r#type: attribute_proto::AttributeType::TypeProto as i32,
            tp: Some(crate::proto::onnx::TypeProto {
                value: Some(type_proto::Value::TensorType(crate::proto::onnx::type_proto::Tensor {
                    elem_type: 1, shape: Some(crate::proto::onnx::TensorShapeProto {
                        dim: (0..40).map(|_| crate::proto::onnx::tensor_shape_proto::Dimension {
                            value: Some(crate::proto::onnx::tensor_shape_proto::dimension::Value::DimValue(1)), ..Default::default()
                        }).collect()
                    })
                })), ..Default::default()
            }), ..Default::default()
        };
        assert_source_admitted_expansion_rejected(
            repeated_attribute_model(attribute, "Identity"),
            256,
        );
    }
}
