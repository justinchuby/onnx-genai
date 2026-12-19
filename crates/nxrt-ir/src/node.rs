//! Graph nodes (operations) and their attributes.

use std::{any::Any, collections::HashMap, sync::Arc};

use crate::arena::ArenaKey;
use crate::device::DeviceId;
use crate::graph::Graph;
use crate::onnx::attribute_proto::AttributeType;
use crate::shape::Shape;
use crate::tensor::{SparseTensorData, TensorData, TypeProto};
use crate::value::ValueId;

/// EP-private operator domain for runtime-owned lowering and fusion targets.
///
/// Source models keep standard ONNX and vendor domains. Providers recognize
/// their supported patterns during claim/compile and may lower them here. This
/// private, pre-release set has no alias for the former runtime-owned domain.
///
/// Anything we invent goes here, and nothing we invent goes in `com.microsoft`
/// or the default ONNX domain: those namespaces belong to their owners, and an
/// operator placed in one of them claims a provenance and a specification it
/// does not have. Consumers reading a graph use the domain to decide whose
/// definition applies, so getting it wrong is a factual error about the model,
/// not a naming preference.
pub const RUNTIME_DOMAIN: &str = "pkg.nxrt._private";

/// Unique identifier for a [`Node`] within a [`Graph`](crate::Graph).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct NodeId(pub u32);

impl ArenaKey for NodeId {
    fn from_raw(raw: u32) -> Self {
        NodeId(raw)
    }
    fn to_raw(self) -> u32 {
        self.0
    }
}

#[derive(Clone)]
struct RuntimeArtifact {
    value: Arc<dyn Any + Send + Sync>,
    scope: RuntimeArtifactScope,
}

#[derive(Clone)]
enum RuntimeArtifactScope {
    Optional,
    Unbound,
    Bound(Arc<()>),
    Foreign,
}
impl std::fmt::Debug for RuntimeArtifact {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("RuntimeArtifact(..)")
    }
}

/// An operation in the graph.
///
/// Inputs are `Option<ValueId>` because ONNX ops may have optional (skipped)
/// inputs and outputs represented by empty names; a `None` slot preserves
/// positional arity without fabricating an SSA value.
#[derive(Clone, Debug)]
pub struct Node {
    pub(crate) id: NodeId,
    /// Optional ONNX node name (`""` means unnamed).
    pub name: String,
    pub op_type: String,
    /// Operator domain (`""` == the default ONNX domain, canonicalized via
    /// [`crate::normalize_domain`]).
    pub(crate) domain: String,
    /// Model-local function overload identifier (`""` for ordinary operators
    /// and the default overload).
    pub overload: String,
    /// Opset version of the operator called.
    ///
    /// If `None`, the version is unspecified and follows the owning graph's
    /// `opset_imports`. This property is special to ONNX IR to allow mixed opset
    /// usage in a graph for more flexible graph transformations; it does not
    /// exist in the ONNX protobuf spec. For example, a fusion may emit an
    /// opset-24 `Swish` into a graph whose other default-domain nodes still use
    /// the graph's older exported opset, avoiding a false graph-wide upgrade.
    pub version: Option<i64>,
    pub(crate) inputs: Vec<Option<ValueId>>,
    pub(crate) outputs: Vec<Option<ValueId>>,
    pub attributes: HashMap<String, Attribute>,
    pub doc_string: Option<String>,
    /// Device placement, filled in by the placement pass.
    pub device: Option<DeviceId>,
    /// Position in the final execution schedule, filled in by the scheduler.
    pub exec_order: Option<usize>,
    // Native-only ownership: explicitly absent from ONNX encoding. Cloning a
    // graph shares this actual artifact, never a numeric model-selected handle.
    runtime_artifact: Option<RuntimeArtifact>,
    // Provider-local discriminator obtained through trusted body verification.
    // This field is never encoded in a model or read from model attributes.
    verified_function_specialization: Option<std::num::NonZeroU8>,
}

/// Narrowed mutable handle to a live [`Node`] inside a [`Graph`].
///
/// Implements [`Deref<Target = Node>`](std::ops::Deref) for read access and
/// exposes only metadata mutators (`name`, `op_type`, normalized `domain`,
/// `overload`, `version`, `attributes`, `doc_string`, `device`, `exec_order`,
/// runtime artifacts). Structural identity (`id`) and SSA edges (`inputs`,
/// `outputs`) cannot be mutated through `NodeMut`; use [`Graph`] edge mutators
/// (`replace_input`, `push_input`, `replace_output`, `replace_node`, …) so
/// producer/consumer links stay consistent.
#[derive(Debug)]
pub struct NodeMut<'a> {
    node: &'a mut Node,
}

impl<'a> NodeMut<'a> {
    #[inline]
    pub(crate) fn new(node: &'a mut Node) -> Self {
        Self { node }
    }

    #[inline]
    pub fn name_mut(&mut self) -> &mut String {
        &mut self.node.name
    }

    #[inline]
    pub fn set_name(&mut self, name: impl Into<String>) {
        self.node.name = name.into();
    }

    #[inline]
    pub fn op_type_mut(&mut self) -> &mut String {
        &mut self.node.op_type
    }

    #[inline]
    pub fn set_op_type(&mut self, op_type: impl Into<String>) {
        self.node.op_type = op_type.into();
    }

    /// Set the operator domain, canonicalizing `"ai.onnx"` to `""`.
    #[inline]
    pub fn set_domain(&mut self, domain: impl AsRef<str>) {
        self.node.set_domain(domain);
    }

    #[inline]
    pub fn overload_mut(&mut self) -> &mut String {
        &mut self.node.overload
    }

    #[inline]
    pub fn set_overload(&mut self, overload: impl Into<String>) {
        self.node.overload = overload.into();
    }

    #[inline]
    pub fn version_mut(&mut self) -> &mut Option<i64> {
        &mut self.node.version
    }

    #[inline]
    pub fn set_version(&mut self, version: Option<i64>) {
        self.node.version = version;
    }

    #[inline]
    pub fn attributes_mut(&mut self) -> &mut HashMap<String, Attribute> {
        &mut self.node.attributes
    }

    #[inline]
    pub fn doc_string_mut(&mut self) -> &mut Option<String> {
        &mut self.node.doc_string
    }

    #[inline]
    pub fn set_doc_string(&mut self, doc_string: Option<String>) {
        self.node.doc_string = doc_string;
    }

    #[inline]
    pub fn device_mut(&mut self) -> &mut Option<DeviceId> {
        &mut self.node.device
    }

    #[inline]
    pub fn set_device(&mut self, device: Option<DeviceId>) {
        self.node.device = device;
    }

    #[inline]
    pub fn exec_order_mut(&mut self) -> &mut Option<usize> {
        &mut self.node.exec_order
    }

    #[inline]
    pub fn set_exec_order(&mut self, exec_order: Option<usize>) {
        self.node.exec_order = exec_order;
    }

    /// Attach a typed native artifact to this live runtime node.
    #[inline]
    pub fn set_runtime_artifact<T: Any + Send + Sync>(&mut self, artifact: Arc<T>) {
        self.node.set_runtime_artifact(artifact);
    }

    /// Attach a provider-local verified function specialization tag.
    #[inline]
    pub fn set_verified_function_specialization(&mut self, tag: Option<std::num::NonZeroU8>) {
        self.node.set_verified_function_specialization(tag);
    }
}

impl std::ops::Deref for NodeMut<'_> {
    type Target = Node;

    #[inline]
    fn deref(&self) -> &Node {
        self.node
    }
}

impl Node {
    /// A new node with the given op type and edges, and no attributes.
    pub fn new(
        id: NodeId,
        op_type: impl Into<String>,
        inputs: Vec<Option<ValueId>>,
        outputs: Vec<ValueId>,
    ) -> Self {
        Self::new_with_output_slots(id, op_type, inputs, outputs.into_iter().map(Some).collect())
    }

    /// A new node with explicit positional output slots.
    pub fn new_with_output_slots(
        id: NodeId,
        op_type: impl Into<String>,
        inputs: Vec<Option<ValueId>>,
        outputs: Vec<Option<ValueId>>,
    ) -> Self {
        Self {
            id,
            name: String::new(),
            op_type: op_type.into(),
            domain: String::new(),
            overload: String::new(),
            version: None,
            inputs,
            outputs,
            attributes: HashMap::new(),
            doc_string: None,
            device: None,
            exec_order: None,
            runtime_artifact: None,
            verified_function_specialization: None,
        }
    }

    /// Unique identifier of this node within its owning [`Graph`].
    #[inline]
    #[must_use]
    pub const fn id(&self) -> NodeId {
        self.id
    }

    /// Canonical operator domain (`""` for the default ONNX domain).
    #[inline]
    #[must_use]
    pub fn domain(&self) -> &str {
        &self.domain
    }

    /// Positional input value slots (read-only).
    #[inline]
    #[must_use]
    pub fn inputs(&self) -> &[Option<ValueId>] {
        &self.inputs
    }

    /// Positional output value slots (read-only).
    #[inline]
    #[must_use]
    pub fn outputs(&self) -> &[Option<ValueId>] {
        &self.outputs
    }

    /// Set the node id on a detached node before graph insertion.
    ///
    /// [`Graph::insert_node`] and [`Graph::replace_node`] always overwrite this
    /// with the live arena id; live nodes cannot change id through [`NodeMut`].
    #[inline]
    pub fn set_id(&mut self, id: NodeId) {
        self.id = id;
    }

    /// Set the operator domain on a detached node, canonicalizing `"ai.onnx"`
    /// to `""`.
    #[inline]
    pub fn set_domain(&mut self, domain: impl AsRef<str>) {
        let canonical = crate::normalize_domain(domain.as_ref());
        self.domain.clear();
        self.domain.push_str(canonical);
    }

    /// Builder variant of [`Self::set_domain`].
    #[inline]
    pub fn with_domain(mut self, domain: impl AsRef<str>) -> Self {
        self.set_domain(domain);
        self
    }

    /// Replace positional input slots on a detached node before graph insertion.
    #[inline]
    pub fn set_inputs(&mut self, inputs: Vec<Option<ValueId>>) {
        self.inputs = inputs;
    }

    /// Builder variant of [`Self::set_inputs`].
    #[inline]
    pub fn with_inputs(mut self, inputs: Vec<Option<ValueId>>) -> Self {
        self.inputs = inputs;
        self
    }

    /// Replace one input slot on a detached node before graph insertion.
    #[inline]
    pub fn set_input(&mut self, index: usize, input: Option<ValueId>) {
        self.inputs[index] = input;
    }

    /// Append an input slot on a detached node before graph insertion.
    #[inline]
    pub fn push_input(&mut self, input: Option<ValueId>) {
        self.inputs.push(input);
    }

    /// Extend input slots on a detached node before graph insertion.
    #[inline]
    pub fn extend_inputs(&mut self, inputs: impl IntoIterator<Item = Option<ValueId>>) {
        self.inputs.extend(inputs);
    }

    /// Resize input slots on a detached node before graph insertion.
    #[inline]
    pub fn resize_inputs(&mut self, len: usize, value: Option<ValueId>) {
        self.inputs.resize(len, value);
    }

    /// Replace positional output slots on a detached node before graph insertion.
    #[inline]
    pub fn set_outputs(&mut self, outputs: Vec<Option<ValueId>>) {
        self.outputs = outputs;
    }

    /// Builder variant of [`Self::set_outputs`].
    #[inline]
    pub fn with_outputs(mut self, outputs: Vec<Option<ValueId>>) -> Self {
        self.outputs = outputs;
        self
    }

    /// Replace one output slot on a detached node before graph insertion.
    #[inline]
    pub fn set_output(&mut self, index: usize, output: Option<ValueId>) {
        self.outputs[index] = output;
    }

    /// Append an output slot on a detached node before graph insertion.
    #[inline]
    pub fn push_output(&mut self, output: Option<ValueId>) {
        self.outputs.push(output);
    }

    /// Extend output slots on a detached node before graph insertion.
    #[inline]
    pub fn extend_outputs(&mut self, outputs: impl IntoIterator<Item = Option<ValueId>>) {
        self.outputs.extend(outputs);
    }

    /// Insert an output slot on a detached node before graph insertion.
    #[inline]
    pub fn insert_output(&mut self, index: usize, output: Option<ValueId>) {
        self.outputs.insert(index, output);
    }

    /// Pop the last output slot on a detached node before graph insertion.
    #[inline]
    pub fn pop_output(&mut self) -> Option<Option<ValueId>> {
        self.outputs.pop()
    }

    /// Attach a typed native artifact to this actual runtime node. Graph
    /// transformations replacing its semantics must replace the artifact too.
    /// ONNX encoding never transports runtime artifacts; Node clones share them.
    pub fn set_runtime_artifact<T: Any + Send + Sync>(&mut self, artifact: Arc<T>) {
        self.runtime_artifact = Some(RuntimeArtifact {
            value: artifact,
            scope: RuntimeArtifactScope::Optional,
        });
    }

    /// Attach an artifact without which this runtime node is not executable.
    /// A serializer must replace the node or reject it instead of dropping
    /// the artifact and emitting the node as if it were portable.
    pub fn set_required_runtime_artifact<T: Any + Send + Sync>(&mut self, artifact: Arc<T>) {
        self.runtime_artifact = Some(RuntimeArtifact {
            value: artifact,
            scope: RuntimeArtifactScope::Unbound,
        });
    }

    pub fn requires_runtime_artifact(&self) -> bool {
        self.runtime_artifact
            .as_ref()
            .is_some_and(|artifact| !matches!(artifact.scope, RuntimeArtifactScope::Optional))
    }

    /// True only for a newly attached required artifact not yet issued by a graph.
    pub fn has_unbound_required_runtime_artifact(&self) -> bool {
        self.runtime_artifact
            .as_ref()
            .is_some_and(|artifact| matches!(artifact.scope, RuntimeArtifactScope::Unbound))
    }

    pub(crate) fn required_runtime_artifact_is_bound_to(&self, issuer: &Arc<()>) -> bool {
        self.runtime_artifact.as_ref().is_some_and(|artifact| {
            matches!(&artifact.scope, RuntimeArtifactScope::Bound(owner) if Arc::ptr_eq(owner, issuer))
        })
    }

    pub(crate) fn bind_required_artifact(&mut self, issuer: &Arc<()>) {
        let Some(artifact) = self.runtime_artifact.as_mut() else {
            return;
        };
        match &artifact.scope {
            RuntimeArtifactScope::Unbound => {
                artifact.scope = RuntimeArtifactScope::Bound(Arc::clone(issuer));
            }
            RuntimeArtifactScope::Bound(original) if !Arc::ptr_eq(original, issuer) => {
                artifact.scope = RuntimeArtifactScope::Foreign;
            }
            _ => {}
        }
    }
    /// Whether this node already owns native runtime compilation state.
    /// Attach a provider-local tag after checking the complete local function.
    pub fn set_verified_function_specialization(&mut self, tag: Option<std::num::NonZeroU8>) {
        self.verified_function_specialization = tag;
    }

    /// Provider-local tag verified by the host before projecting this node.
    pub fn verified_function_specialization(&self) -> Option<std::num::NonZeroU8> {
        self.verified_function_specialization
    }

    pub fn has_runtime_artifact(&self) -> bool {
        self.runtime_artifact.is_some()
    }
    /// Inspect a runtime artifact of the exact expected private implementation
    /// type. Model attributes cannot construct an artifact through serialization.
    pub fn runtime_artifact<T: Any + Send + Sync>(&self) -> Option<&T> {
        let artifact = self.runtime_artifact.as_ref()?;
        match artifact.scope {
            RuntimeArtifactScope::Optional | RuntimeArtifactScope::Bound(_) => {
                artifact.value.downcast_ref()
            }
            RuntimeArtifactScope::Unbound | RuntimeArtifactScope::Foreign => None,
        }
    }

    /// Tensor-kernel boundary: original ONNX slots followed by distinct lexical
    /// captures. The capture iterator uses `Graph::captured_inputs_by_node` order.
    pub fn inputs_with_captures(
        &self,
        captures: impl IntoIterator<Item = ValueId>,
    ) -> Vec<Option<ValueId>> {
        let mut inputs = self.inputs.clone();
        for value in captures {
            if !inputs.contains(&Some(value)) {
                inputs.push(Some(value));
            }
        }
        inputs
    }

    /// Iterate over the present (non-skipped) input value ids.
    pub fn input_values(&self) -> impl Iterator<Item = ValueId> + '_ {
        self.inputs.iter().filter_map(|slot| *slot)
    }

    /// Iterate over the present (non-skipped) output value ids.
    pub fn output_values(&self) -> impl Iterator<Item = ValueId> + '_ {
        self.outputs.iter().filter_map(|slot| *slot)
    }

    /// Look up an attribute by name.
    pub fn attr(&self, name: &str) -> Option<&Attribute> {
        self.attributes.get(name)
    }

    /// Whether this node belongs to the default ONNX operator domain.
    ///
    /// Relies on the post-load invariant that the loader canonicalizes the
    /// default domain to `""` (see [`crate::normalize_domain`]), so this is a
    /// simple emptiness test — the `"ai.onnx"` spelling never reaches loaded IR.
    #[inline]
    #[must_use]
    pub fn is_default_domain(&self) -> bool {
        self.domain.is_empty()
    }

    /// This node's own opset version, if it names one that could be real.
    ///
    /// The single owner of that judgement, so every subsystem reading
    /// [`Node::version`] agrees about the same node. Values that cannot be an
    /// opset — negative, zero, or beyond what any opset could plausibly reach —
    /// yield `None`: a node claiming them describes IR that is already wrong,
    /// and the graph's own import is the better answer.
    ///
    /// Callers with a graph in hand should prefer
    /// [`Graph::effective_opset`](crate::Graph::effective_opset), which falls
    /// back to that import. Shape inference has only the node and a map of
    /// imports, so it uses this directly.
    #[inline]
    #[must_use]
    pub fn local_opset(&self) -> Option<u64> {
        match self.version {
            Some(version) if (1..=MAX_PLAUSIBLE_OPSET).contains(&version) => Some(version as u64),
            _ => None,
        }
    }
}

/// No ONNX opset will plausibly reach this, so a larger `Node::version` is a
/// mistake rather than a version we do not know yet.
pub(crate) const MAX_PLAUSIBLE_OPSET: i64 = 1_000;

/// An ONNX operator attribute. Covers all attribute value kinds.
#[derive(Clone, Debug)]
pub enum Attribute {
    /// A function-body attribute whose value is bound from a formal function
    /// attribute at a call site. The referenced formal name and declared ONNX
    /// kind are retained until explicit function lowering.
    Ref {
        name: String,
        kind: AttributeType,
    },
    Int(i64),
    Float(f32),
    /// An ONNX `STRING` attribute. Stored as **raw bytes**, not `String`, so
    /// that the load/dump path round-trips the payload byte-exactly: ONNX
    /// `STRING` attributes are arbitrary byte strings (e.g. an opaque compiled
    /// blob) that are not guaranteed to be valid UTF-8. Use [`Attribute::as_str`]
    /// to view the bytes as UTF-8 text when that is meaningful.
    String(Vec<u8>),
    Ints(Vec<i64>),
    Floats(Vec<f32>),
    /// An ONNX `STRINGS` attribute — a list of raw byte strings (see
    /// [`Attribute::String`] for why bytes rather than `String`).
    Strings(Vec<Vec<u8>>),
    Tensor(TensorData),
    Tensors(Vec<TensorData>),
    SparseTensor(SparseTensorData),
    SparseTensors(Vec<SparseTensorData>),
    /// A subgraph body (control-flow ops: If/Loop/Scan). Stored inline; the
    /// owning [`Graph`] also indexes it in `subgraphs` for traversal.
    Graph(Box<Graph>),
    Graphs(Vec<Graph>),
    TypeProto(TypeProto),
    TypeProtos(Vec<TypeProto>),
}

impl Attribute {
    /// The declared ONNX attribute kind, including unresolved formal references.
    pub fn kind(&self) -> AttributeType {
        match self {
            Self::Ref { kind, .. } => *kind,
            Self::Int(_) => AttributeType::Int,
            Self::Float(_) => AttributeType::Float,
            Self::String(_) => AttributeType::String,
            Self::Ints(_) => AttributeType::Ints,
            Self::Floats(_) => AttributeType::Floats,
            Self::Strings(_) => AttributeType::Strings,
            Self::Tensor(_) => AttributeType::Tensor,
            Self::Tensors(_) => AttributeType::Tensors,
            Self::SparseTensor(_) => AttributeType::SparseTensor,
            Self::SparseTensors(_) => AttributeType::SparseTensors,
            Self::Graph(_) => AttributeType::Graph,
            Self::Graphs(_) => AttributeType::Graphs,
            Self::TypeProto(_) => AttributeType::TypeProto,
            Self::TypeProtos(_) => AttributeType::TypeProtos,
        }
    }

    /// The `i64` value, if this is an [`Attribute::Int`].
    pub fn as_int(&self) -> Option<i64> {
        match self {
            Attribute::Int(v) => Some(*v),
            _ => None,
        }
    }

    /// The `f32` value, if this is an [`Attribute::Float`].
    pub fn as_float(&self) -> Option<f32> {
        match self {
            Attribute::Float(v) => Some(*v),
            _ => None,
        }
    }

    /// The value as UTF-8 text, if this is an [`Attribute::String`] whose bytes
    /// are valid UTF-8. Returns `None` for a non-string attribute or for string
    /// bytes that are not valid UTF-8 (e.g. an opaque binary payload).
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Attribute::String(v) => std::str::from_utf8(v).ok(),
            _ => None,
        }
    }

    /// The raw bytes of an [`Attribute::String`], regardless of whether they are
    /// valid UTF-8. Returns `None` for any other attribute kind.
    pub fn as_bytes(&self) -> Option<&[u8]> {
        match self {
            Attribute::String(v) => Some(v),
            _ => None,
        }
    }

    /// The `&[i64]` slice, if this is an [`Attribute::Ints`].
    pub fn as_ints(&self) -> Option<&[i64]> {
        match self {
            Attribute::Ints(v) => Some(v),
            _ => None,
        }
    }

    /// Interpret an `Ints` attribute as a shape of static dims.
    pub fn as_shape(&self) -> Option<Shape> {
        self.as_ints()
            .map(|v| v.iter().map(|&d| (d as usize).into()).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_domain_and_with_domain_canonicalize_default_domain() {
        let mut node = Node::new(NodeId(0), "Relu", vec![], vec![]).with_domain("ai.onnx");
        assert_eq!(node.domain(), "");
        assert!(node.is_default_domain());

        node.set_domain("com.microsoft");
        assert_eq!(node.domain(), "com.microsoft");
        assert!(!node.is_default_domain());

        node.set_domain("ai.onnx");
        assert_eq!(node.domain(), "");
        assert!(node.is_default_domain());
    }

    #[test]
    fn node_mut_updates_metadata_and_normalizes_domain() {
        let mut node = Node::new(NodeId(7), "Add", vec![Some(ValueId(1))], vec![ValueId(2)]);
        {
            let mut handle = NodeMut::new(&mut node);
            handle.set_name("add_0");
            handle.set_op_type("Sub");
            handle.set_domain("ai.onnx");
            handle.set_version(Some(21));
            handle
                .attributes_mut()
                .insert("k".into(), Attribute::Int(42));
            assert_eq!(handle.id(), NodeId(7));
            assert_eq!(handle.inputs(), &[Some(ValueId(1))]);
            assert_eq!(handle.outputs(), &[Some(ValueId(2))]);
        }
        assert_eq!(node.name, "add_0");
        assert_eq!(node.op_type, "Sub");
        assert_eq!(node.domain(), "");
        assert_eq!(node.version, Some(21));
        assert_eq!(node.attr("k").and_then(Attribute::as_int), Some(42));
    }
}

#[cfg(test)]
mod runtime_artifact_tests {
    use super::*;

    #[test]
    fn required_artifact_binds_once_and_cannot_be_reissued_by_another_graph() {
        let mut detached = Node::new(NodeId(0), "Runtime", vec![], vec![]);
        detached.set_required_runtime_artifact(Arc::new(17_u32));
        assert!(detached.has_unbound_required_runtime_artifact());
        assert!(detached.runtime_artifact::<u32>().is_none());

        let mut issuer = crate::Graph::new();
        let id = issuer.insert_node(detached);
        assert!(!issuer.node(id).has_unbound_required_runtime_artifact());
        let snapshot = issuer.clone();
        assert!(snapshot.owns_required_runtime_artifact(snapshot.node(id)));
        assert!(!snapshot.owns_required_runtime_artifact(issuer.node(id)));
        assert_eq!(issuer.node(id).runtime_artifact::<u32>(), Some(&17));

        let mut foreign = crate::Graph::new();
        let transplanted = foreign.insert_node(issuer.node(id).clone());
        assert_eq!(
            transplanted, id,
            "matching arena IDs do not convey authority"
        );
        assert!(!foreign.owns_required_runtime_artifact(foreign.node(transplanted)));
        assert!(!foreign.owns_required_runtime_artifact(issuer.node(id)));
        assert!(foreign.node(transplanted).requires_runtime_artifact());
        assert!(
            foreign
                .node(transplanted)
                .runtime_artifact::<u32>()
                .is_none()
        );
    }

    #[test]
    fn node_clones_share_actual_typed_owner_and_other_graph_nodes_do_not_replace_it() {
        struct Artifact(usize);
        let first = Arc::new(Artifact(17));
        let owner = Arc::downgrade(&first);
        let mut node = Node::new(NodeId(0), "Runtime", vec![], vec![]);
        assert!(node.runtime_artifact::<Artifact>().is_none());
        node.set_runtime_artifact(first);
        let clone = node.clone();
        let mut second = Node::new(NodeId(0), "Runtime", vec![], vec![]);
        second.set_runtime_artifact(Arc::new(Artifact(29)));
        assert_eq!(clone.runtime_artifact::<Artifact>().unwrap().0, 17);
        assert_eq!(second.runtime_artifact::<Artifact>().unwrap().0, 29);
        assert!(node.runtime_artifact::<usize>().is_none());
        drop(node);
        assert!(owner.upgrade().is_some());
        drop(clone);
        assert!(owner.upgrade().is_none());
    }
}
