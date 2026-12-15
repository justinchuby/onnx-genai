//! Graph values: the typed, shaped SSA edges between nodes.

use std::collections::HashSet;
use std::fmt;

use crate::TypeProto;
use crate::arena::ArenaKey;
use crate::device::DeviceId;
use crate::dtype::DataType;
use crate::layout::TensorLayout;
use crate::node::NodeId;
use crate::shape::Shape;

/// Unique identifier for a [`Value`] within a [`Graph`](crate::Graph).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct ValueId(pub u32);

impl ArenaKey for ValueId {
    fn from_raw(raw: u32) -> Self {
        ValueId(raw)
    }
    fn to_raw(self) -> u32 {
        self.0
    }
}

/// A node input slot that uses a value.
pub type Usage = (NodeId, u32);

/// The unordered internal set of input slots that consume a value.
///
/// Iteration is intentionally exposed only through sorted snapshots so hash
/// iteration order cannot affect graph rewrites or serialized output.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct Consumers {
    uses: HashSet<Usage>,
}

impl Consumers {
    pub(crate) fn insert(&mut self, node: NodeId, input_index: u32) {
        self.uses.insert((node, input_index));
    }

    pub(crate) fn remove(&mut self, node: NodeId, input_index: u32) -> bool {
        self.uses.remove(&(node, input_index))
    }

    pub(crate) fn contains(&self, node: NodeId, input_index: u32) -> bool {
        self.uses.contains(&(node, input_index))
    }

    /// Number of consuming input slots.
    pub fn len(&self) -> usize {
        self.uses.len()
    }

    /// Whether no node input slot consumes the value.
    pub fn is_empty(&self) -> bool {
        self.uses.is_empty()
    }

    /// Consuming input slots sorted by `(NodeId, input_index)`.
    pub fn uses(&self) -> Vec<Usage> {
        let mut uses: Vec<_> = self.uses.iter().copied().collect();
        uses.sort_unstable_by_key(|&(node, input_index)| (node.0, input_index));
        uses
    }

    /// First consuming slot satisfying a predicate, in the same order as
    /// `uses`, without allocating a snapshot.
    pub(crate) fn first_use_where(
        &self,
        mut predicate: impl FnMut(Usage) -> bool,
    ) -> Option<Usage> {
        self.uses
            .iter()
            .copied()
            .filter(|&usage| predicate(usage))
            .min()
    }

    /// Distinct consuming nodes sorted by ascending [`NodeId`].
    pub fn nodes(&self) -> Vec<NodeId> {
        let mut nodes: Vec<_> = self.uses.iter().map(|&(node, _)| node).collect();
        nodes.sort_unstable_by_key(|node| node.0);
        nodes.dedup();
        nodes
    }
}

impl fmt::Debug for Consumers {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.uses()).finish()
    }
}

/// A value flowing through the graph — the output of one node and the input of
/// zero or more others (SSA form: at most one producer).
///
/// Carries a first-class [`TensorLayout`] and optional [`DeviceId`] placement,
/// beyond ONNX's plain type+shape.
#[derive(Clone, Debug, PartialEq)]
pub struct Value {
    pub(crate) id: ValueId,
    /// Optional name (graph inputs/outputs and initializers are named; interior
    /// SSA values may be anonymous).
    pub name: Option<String>,
    /// ONNX ValueInfo metadata, independent of inferred type/shape facts.
    pub metadata_props: Vec<crate::onnx::StringStringEntryProto>,
    /// ONNX TensorProto metadata attached to this initializer. Keeping its
    /// original owner location preserves source identity through round trips.
    pub initializer_metadata_props: Vec<crate::onnx::StringStringEntryProto>,
    /// Full declared ONNX type, before tensor inference. This retains recursive
    /// containers, opaque types, denotations and absent rank/dimension fields.
    /// `dtype`/`shape` below are tensor inference facts, not substitutes for this
    /// descriptor. Non-tensor and untyped values use `DataType::Undefined`.
    pub declared_type: Option<TypeProto>,
    pub dtype: DataType,
    pub shape: Shape,
    pub(crate) tensor_type_known: bool,
    pub(crate) tensor_shape_known: bool,
    pub layout: TensorLayout,
    /// Device placement, filled in by the placement pass.
    pub device: Option<DeviceId>,
    /// The node that produces this value, or `None` for graph inputs and
    /// initializers. Managed exclusively by [`Graph`](crate::Graph).
    pub(crate) producer: Option<NodeId>,
    /// Input slots that consume this value, keyed by `(node, input_index)`.
    /// Managed exclusively by [`Graph`](crate::Graph).
    pub(crate) consumers: Consumers,
    /// Whether this value is present in [`Graph::inputs`](crate::Graph::inputs).
    /// Managed exclusively by [`Graph`](crate::Graph).
    pub(crate) is_graph_input: bool,
    /// Whether this value is present in [`Graph::outputs`](crate::Graph::outputs).
    /// Managed exclusively by [`Graph`](crate::Graph).
    pub(crate) is_graph_output: bool,
}

impl Value {
    /// A new anonymous value with a contiguous default layout and no edges.
    pub fn new(id: ValueId, dtype: DataType, shape: Shape) -> Self {
        Self {
            id,
            name: None,
            metadata_props: Vec::new(),
            initializer_metadata_props: Vec::new(),
            declared_type: None,
            dtype,
            shape,
            tensor_type_known: dtype != DataType::Undefined,
            tensor_shape_known: true,
            layout: TensorLayout::contiguous(),
            device: None,
            producer: None,
            consumers: Consumers::default(),
            is_graph_input: false,
            is_graph_output: false,
        }
    }

    /// Arena identity of this value within its owning [`Graph`](crate::Graph).
    #[inline]
    pub const fn id(&self) -> ValueId {
        self.id
    }

    /// The node that produces this value, or `None` for graph inputs and
    /// initializers.
    #[inline]
    pub const fn producer(&self) -> Option<NodeId> {
        self.producer
    }

    /// Input slots that consume this value.
    #[inline]
    pub fn consumers(&self) -> &Consumers {
        &self.consumers
    }

    /// Whether this value is registered in [`Graph::inputs`](crate::Graph::inputs).
    #[inline]
    pub const fn is_graph_input(&self) -> bool {
        self.is_graph_input
    }

    /// Whether this value is registered in [`Graph::outputs`](crate::Graph::outputs).
    #[inline]
    pub const fn is_graph_output(&self) -> bool {
        self.is_graph_output
    }

    /// Whether this value has no producing node (graph input / initializer).
    #[inline]
    pub fn is_source(&self) -> bool {
        self.producer.is_none()
    }

    /// Publish resolved tensor metadata together with its known-state flags.
    /// An empty shape here is a known scalar. This does not replace the source
    /// `declared_type`, and container declarations remain non-tensor values.
    pub fn set_tensor_facts(&mut self, dtype: DataType, shape: Shape) {
        self.dtype = dtype;
        self.shape = shape;
        self.tensor_type_known = dtype != DataType::Undefined;
        self.tensor_shape_known = true;
    }

    /// Known tensor element type; never projects a container into a tensor.
    pub fn tensor_dtype(&self) -> Option<DataType> {
        (self.tensor_type_known && self.dtype != DataType::Undefined && self.permits_tensor_facts())
            .then_some(self.dtype)
    }

    /// Known-rank tensor shape. `None` differs from the scalar shape `Some([])`.
    pub fn tensor_shape(&self) -> Option<&Shape> {
        (self.tensor_shape_known && self.permits_tensor_facts()).then_some(&self.shape)
    }

    /// The tensor rank, or `None` for unknown-rank and non-tensor values.
    pub fn rank(&self) -> Option<usize> {
        self.tensor_shape().map(Vec::len)
    }

    fn permits_tensor_facts(&self) -> bool {
        self.declared_type.as_ref().is_none_or(|tp| {
            matches!(
                tp.value,
                None | Some(crate::onnx::type_proto::Value::TensorType(_))
            )
        })
    }
}
