//! Graph values: the typed, shaped SSA edges between nodes.

use std::collections::HashSet;
use std::fmt;

use crate::TypeProto;
use crate::arena::ArenaKey;
use crate::device::DeviceId;
use crate::dtype::DataType;
use crate::layout::TensorLayout;
use crate::node::NodeId;
use crate::shape::{Dim, Shape};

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
    dtype: DataType,
    shape: Shape,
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

/// Narrowed mutable handle to a live [`Value`] inside a [`Graph`](crate::Graph).
///
/// Implements [`Deref<Target = Value>`](std::ops::Deref) for read access and
/// exposes only metadata and fact mutators (`name`, `layout`, `device`,
/// `declared_type`, `doc_string`, `set_dtype`, `set_shape`, `set_dim`,
/// `clear_dtype`, `clear_shape`, `map_shape_dims`, `set_tensor_facts`).
/// Structural identity (`id`), SSA links (`producer`, `consumers`), and graph
/// boundary flags (`is_graph_input`, `is_graph_output`) cannot be mutated or
/// overwritten through `ValueMut`.
#[derive(Debug)]
pub struct ValueMut<'a> {
    value: &'a mut Value,
}

impl<'a> ValueMut<'a> {
    #[inline]
    pub(crate) fn new(value: &'a mut Value) -> Self {
        Self { value }
    }

    #[inline]
    pub fn name_mut(&mut self) -> &mut Option<String> {
        &mut self.value.name
    }

    #[inline]
    pub fn set_name(&mut self, name: Option<String>) {
        self.value.name = name;
    }

    #[inline]
    pub fn layout_mut(&mut self) -> &mut TensorLayout {
        &mut self.value.layout
    }

    #[inline]
    pub fn set_layout(&mut self, layout: TensorLayout) {
        self.value.layout = layout;
    }

    #[inline]
    pub fn device_mut(&mut self) -> &mut Option<DeviceId> {
        &mut self.value.device
    }

    #[inline]
    pub fn set_device(&mut self, device: Option<DeviceId>) {
        self.value.device = device;
    }

    #[inline]
    pub fn declared_type_mut(&mut self) -> &mut Option<TypeProto> {
        &mut self.value.declared_type
    }

    #[inline]
    pub fn set_declared_type(&mut self, declared_type: Option<TypeProto>) {
        self.value.declared_type = declared_type;
    }

    #[inline]
    pub fn metadata_props_mut(&mut self) -> &mut Vec<crate::onnx::StringStringEntryProto> {
        &mut self.value.metadata_props
    }

    #[inline]
    pub fn initializer_metadata_props_mut(
        &mut self,
    ) -> &mut Vec<crate::onnx::StringStringEntryProto> {
        &mut self.value.initializer_metadata_props
    }

    #[inline]
    pub fn set_dtype(&mut self, dtype: DataType) {
        self.value.set_dtype(dtype);
    }

    #[inline]
    pub fn set_shape(&mut self, shape: Shape) {
        self.value.set_shape(shape);
    }

    #[inline]
    pub fn set_dim(&mut self, axis: usize, dim: Dim) {
        self.value.set_dim(axis, dim);
    }

    #[inline]
    pub fn map_shape_dims(&mut self, f: impl FnMut(Dim) -> Dim) {
        self.value.map_shape_dims(f);
    }

    #[inline]
    pub fn clear_dtype(&mut self) {
        self.value.clear_dtype();
    }

    #[inline]
    pub fn clear_shape(&mut self) {
        self.value.clear_shape();
    }

    #[inline]
    pub fn set_tensor_facts(&mut self, dtype: DataType, shape: Shape) {
        self.value.set_tensor_facts(dtype, shape);
    }
}

impl std::ops::Deref for ValueMut<'_> {
    type Target = Value;

    #[inline]
    fn deref(&self) -> &Value {
        self.value
    }
}

impl Value {
    /// A new anonymous value with a contiguous default layout and no edges.
    pub(crate) fn new(id: ValueId, dtype: DataType, shape: Shape) -> Self {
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

    /// Raw stored tensor element type (may be `DataType::Undefined` or a
    /// placeholder when unknown). Prefer [`Self::tensor_dtype`] when
    /// unknown/container states matter.
    #[inline]
    pub const fn dtype(&self) -> DataType {
        self.dtype
    }

    /// Raw stored tensor shape dimensions (read-only). Prefer
    /// [`Self::tensor_shape`] when unknown-rank vs scalar (`[]`) matters.
    #[inline]
    pub fn shape(&self) -> &[Dim] {
        &self.shape
    }

    /// Set the tensor element type and synchronize its known-type flag
    /// (`dtype != DataType::Undefined`).
    #[inline]
    pub fn set_dtype(&mut self, dtype: DataType) {
        self.dtype = dtype;
        self.tensor_type_known = dtype != DataType::Undefined;
    }

    /// Set a known-rank tensor shape and mark the shape as known.
    /// An empty `Vec` represents a known scalar (`[]`).
    #[inline]
    pub fn set_shape(&mut self, shape: Shape) {
        self.shape = shape;
        self.tensor_shape_known = true;
    }

    /// Update one dimension of a known-rank shape in place.
    ///
    /// # Panics
    /// Panics if the value's rank is unknown or `axis >= self.shape().len()`.
    #[inline]
    pub fn set_dim(&mut self, axis: usize, dim: Dim) {
        assert!(
            self.tensor_shape_known,
            "set_dim: cannot update axis {axis} on a value with unknown rank"
        );
        self.shape[axis] = dim;
    }

    /// Transform stored dimensions in place without allocating or altering
    /// `tensor_shape_known` (used by symbol specialization passes). Keeps any
    /// matching tensor `declared_type` shape in sync when a symbolic dimension
    /// is specialized to a static extent so re-encoded models (such as
    /// `EPContext` caches) carry the resolved static shapes.
    #[inline]
    pub fn map_shape_dims(&mut self, mut f: impl FnMut(Dim) -> Dim) {
        let mut changed = false;
        for dim in &mut self.shape {
            let next = f(*dim);
            if next != *dim {
                *dim = next;
                changed = true;
            }
        }
        if changed
            && let Some(tp) = &mut self.declared_type
            && let Some(crate::onnx::type_proto::Value::TensorType(tensor)) = &mut tp.value
            && let Some(shape) = &mut tensor.shape
            && shape.dim.len() == self.shape.len()
        {
            for (proto_dim, &ir_dim) in shape.dim.iter_mut().zip(&self.shape) {
                if let Dim::Static(n) = ir_dim {
                    proto_dim.value = Some(
                        crate::onnx::tensor_shape_proto::dimension::Value::DimValue(n as i64),
                    );
                }
            }
        }
    }

    /// Clear the tensor element type to `DataType::Undefined` and mark it unknown.
    #[inline]
    pub fn clear_dtype(&mut self) {
        self.dtype = DataType::Undefined;
        self.tensor_type_known = false;
    }

    /// Clear the tensor shape and mark its rank as unknown.
    #[inline]
    pub fn clear_shape(&mut self) {
        self.shape.clear();
        self.tensor_shape_known = false;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape::static_shape;

    #[test]
    fn dtype_and_shape_mutators_keep_known_flags_in_sync() {
        let mut value = Value::new(ValueId(0), DataType::Undefined, Vec::new());
        assert_eq!(value.dtype(), DataType::Undefined);
        assert_eq!(value.tensor_dtype(), None);
        assert_eq!(value.tensor_shape(), Some(&Vec::new()));

        value.clear_shape();
        assert_eq!(value.tensor_shape(), None);
        assert!(value.shape().is_empty());

        // Setting dtype and shape restores known flags without manual mark_value_* calls.
        value.set_dtype(DataType::Float16);
        assert_eq!(value.tensor_dtype(), Some(DataType::Float16));
        assert_eq!(value.tensor_shape(), None);

        value.set_shape(static_shape([2, 4]));
        assert_eq!(value.tensor_shape(), Some(&static_shape([2, 4])));
        assert_eq!(value.shape(), &[Dim::Static(2), Dim::Static(4)]);

        value.set_dim(1, Dim::Static(8));
        assert_eq!(value.shape(), &[Dim::Static(2), Dim::Static(8)]);

        value.set_dtype(DataType::Undefined);
        assert_eq!(value.tensor_dtype(), None);

        value.clear_dtype();
        assert_eq!(value.dtype(), DataType::Undefined);
        assert_eq!(value.tensor_dtype(), None);
    }

    #[test]
    #[should_panic(expected = "unknown rank")]
    fn set_dim_panics_when_rank_is_unknown() {
        let mut value = Value::new(ValueId(0), DataType::Float32, static_shape([2, 4]));
        value.clear_shape();
        value.set_dim(0, Dim::Static(3));
    }

    #[test]
    fn map_shape_dims_updates_in_place_and_preserves_known_flag() {
        let sym = crate::shape::SymbolId(7);
        let mut value = Value::new(
            ValueId(0),
            DataType::Float32,
            vec![Dim::Symbolic(sym), Dim::Static(4)],
        );
        value.map_shape_dims(|d| {
            if d == Dim::Symbolic(sym) {
                Dim::Static(16)
            } else {
                d
            }
        });
        assert_eq!(value.tensor_shape(), Some(&static_shape([16, 4])));

        // Unknown-rank values remain unknown after mapping.
        value.clear_shape();
        value.map_shape_dims(|d| d);
        assert_eq!(value.tensor_shape(), None);
    }
}
