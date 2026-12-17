//! Direct ONNX IR graph builder targeting ONNX IR version 14 and opset 29,
//! with constant deduplication and typed op helpers.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use half::{bf16, f16};
use onnx_runtime_ir::onnx::{TensorShapeProto, TypeProto, tensor_shape_proto, type_proto};
use onnx_runtime_ir::{
    Attribute, DataType, Dim, Graph, Node, NodeId, Shape, TensorData, ValueId, WeightRef,
    static_shape,
};

use crate::error::{ImportError, Result};

/// Sequence element metadata tracked on [`IrBuilder`] for ONNX `Sequence<Tensor>` values.
#[derive(Debug, Clone)]
pub struct SequenceInfo {
    pub elem_dtype: DataType,
    pub elem_shape: Option<Shape>,
}

/// Builder wrapping a mutable [`onnx_runtime_ir::Graph`] for ATen -> ONNX IR lowering.
pub struct IrBuilder<'g> {
    pub graph: &'g mut Graph,
    constants: HashMap<(DataType, Vec<usize>, Vec<u8>), ValueId>,
    complex_values: HashSet<ValueId>,
    sequence_values: HashMap<ValueId, SequenceInfo>,
    reserved_names: HashSet<String>,
    next_id: u64,
}

impl<'g> IrBuilder<'g> {
    /// Wrap `graph` in a fresh [`IrBuilder`].
    pub fn new(graph: &'g mut Graph) -> Self {
        let reserved_names = graph
            .values()
            .iter()
            .filter_map(|(_, v)| v.name.clone())
            .collect();
        Self {
            graph,
            constants: HashMap::new(),
            complex_values: HashSet::new(),
            sequence_values: HashMap::new(),
            reserved_names,
            next_id: 0,
        }
    }

    /// Wrap a child subgraph `graph` while reserving all ancestor SSA value names and
    /// continuing from the parent's monotonic `next_id` so local names never collide with captures.
    pub fn new_child(graph: &'g mut Graph, start_id: u64, reserved_names: HashSet<String>) -> Self {
        Self {
            graph,
            constants: HashMap::new(),
            complex_values: HashSet::new(),
            sequence_values: HashMap::new(),
            reserved_names,
            next_id: start_id,
        }
    }

    /// Current monotonic suffix counter (passed to child subgraph builders).
    pub fn next_id(&self) -> u64 {
        self.next_id
    }

    /// Advance the monotonic suffix counter after a child subgraph finishes building.
    pub fn advance_next_id(&mut self, next_id: u64) {
        if next_id > self.next_id {
            self.next_id = next_id;
        }
    }

    /// Collect all value names currently visible in this graph and any enclosing ancestor scopes.
    pub fn visible_value_names(&self) -> HashSet<String> {
        let mut names = self.reserved_names.clone();
        for (_, v) in self.graph.values().iter() {
            if let Some(n) = &v.name {
                names.insert(n.clone());
            }
        }
        names
    }

    /// Generate a unique deterministic value name with the given prefix that never collides
    /// with any visible ancestor or local SSA value name.
    pub fn fresh_name(&mut self, prefix: &str) -> String {
        loop {
            let id = self.next_id;
            self.next_id += 1;
            let candidate = format!("{prefix}_{id}");
            if !self.reserved_names.contains(&candidate) {
                self.reserved_names.insert(candidate.clone());
                return candidate;
            }
        }
    }

    /// Record whether `val` carries PyTorch complex values unpacked into `[..., 2]`.
    pub fn mark_complex(&mut self, val: ValueId) {
        self.complex_values.insert(val);
    }

    /// Whether `val` represents an unpacked complex tensor (`[..., 2]`).
    pub fn is_complex(&self, val: ValueId) -> bool {
        self.complex_values.contains(&val)
    }

    /// Whether `val` is an ONNX `Sequence<Tensor>` container value.
    pub fn is_sequence(&self, val: ValueId) -> bool {
        self.sequence_values.contains_key(&val)
    }

    /// Sequence element metadata for a tracked `Sequence<Tensor>` value.
    pub fn sequence_info(&self, val: ValueId) -> Option<&SequenceInfo> {
        self.sequence_values.get(&val)
    }

    /// Element dtype for either a tensor value or a `Sequence<Tensor>` value.
    pub fn sequence_elem_dtype(&self, val: ValueId) -> Option<DataType> {
        self.sequence_values.get(&val).map(|info| info.elem_dtype)
    }

    /// Create an output [`ValueId`] declared as an ONNX `Sequence<Tensor<elem_dtype>>`.
    pub fn create_sequence_value(
        &mut self,
        prefix: &str,
        elem_dtype: DataType,
        elem_shape: Option<Shape>,
    ) -> ValueId {
        let name = self.fresh_name(prefix);
        let id = self
            .graph
            .create_named_value(name, DataType::Undefined, Vec::new());
        let tp = build_sequence_type_proto(self.graph, elem_dtype, elem_shape.as_deref());
        {
            let mut v = self.graph.value_mut(id);
            v.clear_dtype();
            v.clear_shape();
            v.set_declared_type(Some(tp));
        }
        self.sequence_values.insert(
            id,
            SequenceInfo {
                elem_dtype,
                elem_shape,
            },
        );
        id
    }

    /// Element [`DataType`] of `val` in the IR graph.
    pub fn dtype(&self, val: ValueId) -> DataType {
        self.graph.value(val).dtype()
    }

    /// Known static/symbolic [`Shape`] of `val`, if marked known on the graph.
    pub fn known_shape(&self, val: ValueId) -> Option<&[Dim]> {
        if self.graph.value_shape_is_known(val) {
            Some(self.graph.value(val).shape())
        } else {
            None
        }
    }

    /// Known rank of `val` (number of logical dims; subtracts 1 for unpacked complex `[..., 2]`).
    pub fn logical_rank(&self, val: ValueId) -> Option<usize> {
        let raw_rank = self.known_shape(val)?.len();
        if self.is_complex(val) {
            raw_rank.checked_sub(1)
        } else {
            Some(raw_rank)
        }
    }

    /// Known physical rank in ONNX IR.
    pub fn rank(&self, val: ValueId) -> Option<usize> {
        self.known_shape(val).map(|s| s.len())
    }

    /// Whether `val` is known to be a 0-D scalar tensor (logically).
    pub fn is_zero_dim(&self, val: ValueId) -> bool {
        self.logical_rank(val) == Some(0)
    }

    /// Create an output [`ValueId`] with known dtype and unknown shape (to be refined by
    /// `onnx-runtime-shape-inference` or attached from PyTorch `TensorMeta`).
    pub fn create_unknown_shape_value(&mut self, prefix: &str, dtype: DataType) -> ValueId {
        let name = self.fresh_name(prefix);
        let id = self.graph.create_named_value(name, dtype, Vec::new());
        self.graph.mark_value_shape_unknown(id);
        id
    }

    /// Create an output [`ValueId`] with explicit dtype and shape.
    pub fn create_typed_value(&mut self, prefix: &str, dtype: DataType, shape: Shape) -> ValueId {
        let name = self.fresh_name(prefix);
        self.graph.create_named_value(name, dtype, shape)
    }

    /// Apply known PyTorch shape/dtype metadata onto an already-emitted value.
    pub fn set_value_meta(&mut self, val: ValueId, dtype: DataType, shape: Shape) {
        let mut v = self.graph.value_mut(val);
        v.set_dtype(dtype);
        v.set_shape(shape);
        self.graph.mark_value_type_known(val);
        self.graph.mark_value_shape_known(val);
    }

    /// Emit a deduplicated constant tensor as a `Constant` node (or initializer? `Constant` node
    /// keeps graph inputs clean and is folded by `ConstantFolding`!).
    pub fn constant_tensor(&mut self, tensor: TensorData) -> ValueId {
        let key = (tensor.dtype, tensor.dims.clone(), tensor.data.to_vec());
        if let Some(&existing) = self.constants.get(&key) {
            return existing;
        }
        let shape = static_shape(tensor.dims.iter().copied());
        let out = self.create_typed_value("const", tensor.dtype, shape);
        let mut node = Node::new(NodeId(0), "Constant", Vec::new(), vec![out]);
        node.name = self.fresh_name("Constant");
        node.attributes
            .insert("value".to_string(), Attribute::Tensor(tensor));
        self.graph.insert_node(node);
        self.constants.insert(key, out);
        out
    }

    /// Emit a deduplicated constant initializer (useful for larger lookup tables or weights).
    pub fn constant_initializer(&mut self, name: impl Into<String>, tensor: TensorData) -> ValueId {
        let shape = static_shape(tensor.dims.iter().copied());
        let val = self.graph.create_named_value(name, tensor.dtype, shape);
        self.graph
            .set_initializer(val, WeightRef::Inline(Arc::new(tensor)));
        val
    }

    /// Scalar `bool` constant (rank 0).
    pub fn const_bool(&mut self, v: bool) -> ValueId {
        self.constant_tensor(TensorData::from_raw(
            DataType::Bool,
            Vec::new(),
            vec![u8::from(v)],
        ))
    }

    /// Scalar `i64` constant (rank 0).
    pub fn const_i64(&mut self, v: i64) -> ValueId {
        self.constant_tensor(TensorData::from_raw(
            DataType::Int64,
            Vec::new(),
            v.to_le_bytes().to_vec(),
        ))
    }

    /// 1-D `i64` tensor constant.
    pub fn const_i64_vec(&mut self, vals: &[i64]) -> ValueId {
        let mut bytes = Vec::with_capacity(vals.len() * 8);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.constant_tensor(TensorData::from_raw(
            DataType::Int64,
            vec![vals.len()],
            bytes,
        ))
    }

    /// Scalar `f32` constant (rank 0).
    pub fn const_f32(&mut self, v: f32) -> ValueId {
        self.constant_tensor(TensorData::from_raw(
            DataType::Float32,
            Vec::new(),
            v.to_le_bytes().to_vec(),
        ))
    }

    /// 1-D `f32` tensor constant.
    pub fn const_f32_vec(&mut self, vals: &[f32]) -> ValueId {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.constant_tensor(TensorData::from_raw(
            DataType::Float32,
            vec![vals.len()],
            bytes,
        ))
    }

    /// Scalar `f64` constant (rank 0).
    pub fn const_f64(&mut self, v: f64) -> ValueId {
        self.constant_tensor(TensorData::from_raw(
            DataType::Float64,
            Vec::new(),
            v.to_le_bytes().to_vec(),
        ))
    }

    /// Scalar constant encoded directly in `dtype`.
    pub fn const_scalar(&mut self, value: f64, dtype: DataType) -> Result<ValueId> {
        let tensor = scalar_tensor_data(value, dtype, Vec::new())?;
        Ok(self.constant_tensor(tensor))
    }

    /// Exact integer scalar constant encoded directly into `dtype` without an `f64` round-trip.
    pub fn const_int_scalar(&mut self, value: i64, dtype: DataType) -> Result<ValueId> {
        let tensor = int_scalar_tensor_data(value, dtype, Vec::new())?;
        Ok(self.constant_tensor(tensor))
    }

    /// 1-element 1-D tensor constant encoded in `dtype` (for `ConstantOfShape` `value` attribute).
    pub fn scalar_tensor_1d(&self, value: f64, dtype: DataType) -> Result<TensorData> {
        scalar_tensor_data(value, dtype, vec![1])
    }

    /// 1-element 1-D integer tensor constant encoded directly in `dtype` without `f64` loss.
    pub fn int_scalar_tensor_1d(&self, value: i64, dtype: DataType) -> Result<TensorData> {
        int_scalar_tensor_data(value, dtype, vec![1])
    }

    /// Emit an ONNX node with explicit output dtypes and optional attributes.
    pub fn emit(
        &mut self,
        op_type: &str,
        inputs: Vec<Option<ValueId>>,
        output_dtypes: &[DataType],
        attrs: Vec<(&str, Attribute)>,
    ) -> Vec<ValueId> {
        let outputs: Vec<ValueId> = output_dtypes
            .iter()
            .map(|&dt| self.create_unknown_shape_value(op_type, dt))
            .collect();
        let mut node = Node::new(NodeId(0), op_type, inputs, outputs.clone());
        node.name = self.fresh_name(op_type);
        for (k, v) in attrs {
            node.attributes.insert(k.to_string(), v);
        }
        self.graph.insert_node(node);
        outputs
    }

    /// Emit an ONNX node in a non-default domain (e.g. `pkg.torch.aten`), stamping its opset import.
    pub fn emit_domain(
        &mut self,
        domain: &str,
        opset_version: u64,
        op_type: &str,
        inputs: Vec<Option<ValueId>>,
        output_dtypes: &[DataType],
        attrs: Vec<(&str, Attribute)>,
    ) -> Vec<ValueId> {
        self.graph.set_opset_import(domain, opset_version);
        let outputs: Vec<ValueId> = output_dtypes
            .iter()
            .map(|&dt| self.create_unknown_shape_value(op_type, dt))
            .collect();
        let mut node = Node::new(NodeId(0), op_type, inputs, outputs.clone());
        node.set_domain(domain);
        node.name = self.fresh_name(op_type);
        for (k, v) in attrs {
            node.attributes.insert(k.to_string(), v);
        }
        self.graph.insert_node(node);
        outputs
    }

    /// Emit an ONNX control-flow node (`If`, `Loop`, `Scan`) with attached subgraph attributes.
    pub fn emit_with_subgraphs(
        &mut self,
        op_type: &str,
        inputs: Vec<Option<ValueId>>,
        output_dtypes: &[DataType],
        attrs: Vec<(&str, Attribute)>,
        subgraphs: Vec<(&str, Graph)>,
    ) -> Vec<ValueId> {
        let outputs: Vec<ValueId> = output_dtypes
            .iter()
            .map(|&dt| self.create_unknown_shape_value(op_type, dt))
            .collect();
        let mut node = Node::new(NodeId(0), op_type, inputs, outputs.clone());
        node.name = self.fresh_name(op_type);
        for (k, v) in attrs {
            node.attributes.insert(k.to_string(), v);
        }
        let node_id = self.graph.insert_node(node);
        for (attr_name, sub) in subgraphs {
            self.graph.set_subgraph(node_id, attr_name, sub);
        }
        outputs
    }

    /// Emit a node with optional output slots (`None` omits an unused ONNX optional output).
    pub fn emit_with_optional_outputs(
        &mut self,
        op_type: &str,
        inputs: Vec<Option<ValueId>>,
        output_dtypes: &[Option<DataType>],
        attrs: Vec<(&str, Attribute)>,
    ) -> Vec<Option<ValueId>> {
        let outputs: Vec<Option<ValueId>> = output_dtypes
            .iter()
            .map(|opt_dt| opt_dt.map(|dt| self.create_unknown_shape_value(op_type, dt)))
            .collect();
        let mut node = Node::new_with_output_slots(NodeId(0), op_type, inputs, outputs.clone());
        node.name = self.fresh_name(op_type);
        for (k, v) in attrs {
            node.attributes.insert(k.to_string(), v);
        }
        self.graph.insert_node(node);
        outputs
    }

    /// Emit a node producing a single pre-allocated output [`ValueId`] (used for `Sequence` outputs).
    pub fn emit_into_value(
        &mut self,
        op_type: &str,
        inputs: Vec<Option<ValueId>>,
        output: ValueId,
        attrs: Vec<(&str, Attribute)>,
    ) -> ValueId {
        let mut node = Node::new(NodeId(0), op_type, inputs, vec![output]);
        node.name = self.fresh_name(op_type);
        for (k, v) in attrs {
            node.attributes.insert(k.to_string(), v);
        }
        self.graph.insert_node(node);
        output
    }

    /// Emit a single-output ONNX node.
    pub fn emit1(
        &mut self,
        op_type: &str,
        inputs: Vec<Option<ValueId>>,
        output_dtype: DataType,
        attrs: Vec<(&str, Attribute)>,
    ) -> ValueId {
        self.emit(op_type, inputs, &[output_dtype], attrs)[0]
    }

    /// Emit a single-output ONNX node whose output has the same dtype as its first input.
    pub fn emit1_same(&mut self, op_type: &str, inputs: Vec<Option<ValueId>>) -> ValueId {
        let dt = inputs
            .iter()
            .flatten()
            .next()
            .map(|&v| self.dtype(v))
            .unwrap_or(DataType::Float32);
        self.emit1(op_type, inputs, dt, Vec::new())
    }

    // ── Common typed ONNX op helpers ────────────────────────────────────────

    pub fn identity(&mut self, x: ValueId) -> ValueId {
        let dt = self.dtype(x);
        let out = self.emit1("Identity", vec![Some(x)], dt, Vec::new());
        if let Some(shape) = self.known_shape(x).map(|s| s.to_vec()) {
            self.set_value_meta(out, dt, shape);
        }
        if self.is_complex(x) {
            self.mark_complex(out);
        }
        out
    }

    pub fn cast(&mut self, x: ValueId, to: DataType) -> ValueId {
        if self.dtype(x) == to {
            return x;
        }
        let out = self.emit1(
            "Cast",
            vec![Some(x)],
            to,
            vec![("to", Attribute::Int(i64::from(to.to_onnx())))],
        );
        if let Some(shape) = self.known_shape(x).map(|s| s.to_vec()) {
            self.set_value_meta(out, to, shape);
        }
        out
    }

    pub fn cast_like(&mut self, x: ValueId, like: ValueId) -> ValueId {
        let target = self.dtype(like);
        self.cast(x, target)
    }

    pub fn add(&mut self, a: ValueId, b: ValueId) -> ValueId {
        let dt = self.dtype(a);
        self.emit1("Add", vec![Some(a), Some(b)], dt, Vec::new())
    }

    pub fn sub(&mut self, a: ValueId, b: ValueId) -> ValueId {
        let dt = self.dtype(a);
        self.emit1("Sub", vec![Some(a), Some(b)], dt, Vec::new())
    }

    pub fn mul(&mut self, a: ValueId, b: ValueId) -> ValueId {
        let dt = self.dtype(a);
        self.emit1("Mul", vec![Some(a), Some(b)], dt, Vec::new())
    }

    pub fn div(&mut self, a: ValueId, b: ValueId) -> ValueId {
        let dt = self.dtype(a);
        self.emit1("Div", vec![Some(a), Some(b)], dt, Vec::new())
    }

    pub fn pow(&mut self, a: ValueId, b: ValueId) -> ValueId {
        let dt = self.dtype(a);
        self.emit1("Pow", vec![Some(a), Some(b)], dt, Vec::new())
    }

    pub fn neg(&mut self, x: ValueId) -> ValueId {
        let dt = self.dtype(x);
        self.emit1("Neg", vec![Some(x)], dt, Vec::new())
    }

    pub fn abs(&mut self, x: ValueId) -> ValueId {
        let dt = self.dtype(x);
        self.emit1("Abs", vec![Some(x)], dt, Vec::new())
    }

    pub fn sqrt(&mut self, x: ValueId) -> ValueId {
        let dt = self.dtype(x);
        self.emit1("Sqrt", vec![Some(x)], dt, Vec::new())
    }

    pub fn exp(&mut self, x: ValueId) -> ValueId {
        let dt = self.dtype(x);
        self.emit1("Exp", vec![Some(x)], dt, Vec::new())
    }

    pub fn log(&mut self, x: ValueId) -> ValueId {
        let dt = self.dtype(x);
        self.emit1("Log", vec![Some(x)], dt, Vec::new())
    }

    pub fn reciprocal(&mut self, x: ValueId) -> ValueId {
        let dt = self.dtype(x);
        self.emit1("Reciprocal", vec![Some(x)], dt, Vec::new())
    }

    pub fn floor(&mut self, x: ValueId) -> ValueId {
        let dt = self.dtype(x);
        self.emit1("Floor", vec![Some(x)], dt, Vec::new())
    }

    pub fn ceil(&mut self, x: ValueId) -> ValueId {
        let dt = self.dtype(x);
        self.emit1("Ceil", vec![Some(x)], dt, Vec::new())
    }

    pub fn round(&mut self, x: ValueId) -> ValueId {
        let dt = self.dtype(x);
        self.emit1("Round", vec![Some(x)], dt, Vec::new())
    }

    pub fn sigmoid(&mut self, x: ValueId) -> ValueId {
        let dt = self.dtype(x);
        self.emit1("Sigmoid", vec![Some(x)], dt, Vec::new())
    }

    pub fn tanh(&mut self, x: ValueId) -> ValueId {
        let dt = self.dtype(x);
        self.emit1("Tanh", vec![Some(x)], dt, Vec::new())
    }

    pub fn relu(&mut self, x: ValueId) -> ValueId {
        let dt = self.dtype(x);
        self.emit1("Relu", vec![Some(x)], dt, Vec::new())
    }

    pub fn erf(&mut self, x: ValueId) -> ValueId {
        let dt = self.dtype(x);
        self.emit1("Erf", vec![Some(x)], dt, Vec::new())
    }

    pub fn equal(&mut self, a: ValueId, b: ValueId) -> ValueId {
        self.emit1("Equal", vec![Some(a), Some(b)], DataType::Bool, Vec::new())
    }

    pub fn less(&mut self, a: ValueId, b: ValueId) -> ValueId {
        self.emit1("Less", vec![Some(a), Some(b)], DataType::Bool, Vec::new())
    }

    pub fn less_or_equal(&mut self, a: ValueId, b: ValueId) -> ValueId {
        self.emit1(
            "LessOrEqual",
            vec![Some(a), Some(b)],
            DataType::Bool,
            Vec::new(),
        )
    }

    pub fn greater(&mut self, a: ValueId, b: ValueId) -> ValueId {
        self.emit1(
            "Greater",
            vec![Some(a), Some(b)],
            DataType::Bool,
            Vec::new(),
        )
    }

    pub fn greater_or_equal(&mut self, a: ValueId, b: ValueId) -> ValueId {
        self.emit1(
            "GreaterOrEqual",
            vec![Some(a), Some(b)],
            DataType::Bool,
            Vec::new(),
        )
    }

    pub fn not(&mut self, x: ValueId) -> ValueId {
        self.emit1("Not", vec![Some(x)], DataType::Bool, Vec::new())
    }

    pub fn and(&mut self, a: ValueId, b: ValueId) -> ValueId {
        self.emit1("And", vec![Some(a), Some(b)], DataType::Bool, Vec::new())
    }

    pub fn or(&mut self, a: ValueId, b: ValueId) -> ValueId {
        self.emit1("Or", vec![Some(a), Some(b)], DataType::Bool, Vec::new())
    }

    pub fn xor(&mut self, a: ValueId, b: ValueId) -> ValueId {
        self.emit1("Xor", vec![Some(a), Some(b)], DataType::Bool, Vec::new())
    }

    pub fn where_op(&mut self, cond: ValueId, x: ValueId, y: ValueId) -> ValueId {
        let dt = self.dtype(x);
        self.emit1("Where", vec![Some(cond), Some(x), Some(y)], dt, Vec::new())
    }

    pub fn min2(&mut self, a: ValueId, b: ValueId) -> ValueId {
        let dt = self.dtype(a);
        self.emit1("Min", vec![Some(a), Some(b)], dt, Vec::new())
    }

    pub fn max2(&mut self, a: ValueId, b: ValueId) -> ValueId {
        let dt = self.dtype(a);
        self.emit1("Max", vec![Some(a), Some(b)], dt, Vec::new())
    }

    pub fn clip(&mut self, x: ValueId, min: Option<ValueId>, max: Option<ValueId>) -> ValueId {
        let dt = self.dtype(x);
        self.emit1("Clip", vec![Some(x), min, max], dt, Vec::new())
    }

    pub fn shape(&mut self, x: ValueId, start: Option<i64>, end: Option<i64>) -> ValueId {
        let mut attrs = Vec::new();
        if let Some(s) = start {
            attrs.push(("start", Attribute::Int(s)));
        }
        if let Some(e) = end {
            attrs.push(("end", Attribute::Int(e)));
        }
        self.emit1("Shape", vec![Some(x)], DataType::Int64, attrs)
    }

    pub fn size(&mut self, x: ValueId) -> ValueId {
        let out = self.emit1("Size", vec![Some(x)], DataType::Int64, Vec::new());
        self.set_value_meta(out, DataType::Int64, Vec::new());
        out
    }

    pub fn reshape(&mut self, x: ValueId, shape: ValueId, allowzero: bool) -> ValueId {
        let dt = self.dtype(x);
        let attrs = if allowzero {
            vec![("allowzero", Attribute::Int(1))]
        } else {
            Vec::new()
        };
        self.emit1("Reshape", vec![Some(x), Some(shape)], dt, attrs)
    }

    pub fn transpose(&mut self, x: ValueId, perm: Vec<i64>) -> ValueId {
        let dt = self.dtype(x);
        self.emit1(
            "Transpose",
            vec![Some(x)],
            dt,
            vec![("perm", Attribute::Ints(perm))],
        )
    }

    pub fn squeeze(&mut self, x: ValueId, axes: Option<ValueId>) -> ValueId {
        let dt = self.dtype(x);
        let inputs = match axes {
            Some(a) => vec![Some(x), Some(a)],
            None => vec![Some(x)],
        };
        self.emit1("Squeeze", inputs, dt, Vec::new())
    }

    pub fn unsqueeze(&mut self, x: ValueId, axes: &[i64]) -> ValueId {
        let dt = self.dtype(x);
        let axes_val = self.const_i64_vec(axes);
        self.emit1("Unsqueeze", vec![Some(x), Some(axes_val)], dt, Vec::new())
    }

    pub fn expand(&mut self, x: ValueId, shape: ValueId) -> ValueId {
        let dt = self.dtype(x);
        self.emit1("Expand", vec![Some(x), Some(shape)], dt, Vec::new())
    }

    pub fn concat(&mut self, inputs: &[ValueId], axis: i64) -> ValueId {
        let dt = inputs
            .first()
            .map(|&v| self.dtype(v))
            .unwrap_or(DataType::Float32);
        self.emit1(
            "Concat",
            inputs.iter().copied().map(Some).collect(),
            dt,
            vec![("axis", Attribute::Int(axis))],
        )
    }

    pub fn slice(
        &mut self,
        x: ValueId,
        starts: ValueId,
        ends: ValueId,
        axes: Option<ValueId>,
        steps: Option<ValueId>,
    ) -> ValueId {
        let dt = self.dtype(x);
        let mut inputs = vec![Some(x), Some(starts), Some(ends)];
        if axes.is_some() || steps.is_some() {
            inputs.push(axes);
        }
        if steps.is_some() {
            inputs.push(steps);
        }
        self.emit1("Slice", inputs, dt, Vec::new())
    }

    pub fn gather(&mut self, data: ValueId, indices: ValueId, axis: i64) -> ValueId {
        let dt = self.dtype(data);
        self.emit1(
            "Gather",
            vec![Some(data), Some(indices)],
            dt,
            vec![("axis", Attribute::Int(axis))],
        )
    }

    pub fn gather_elements(&mut self, data: ValueId, indices: ValueId, axis: i64) -> ValueId {
        let dt = self.dtype(data);
        self.emit1(
            "GatherElements",
            vec![Some(data), Some(indices)],
            dt,
            vec![("axis", Attribute::Int(axis))],
        )
    }

    pub fn gather_nd(&mut self, data: ValueId, indices: ValueId, batch_dims: i64) -> ValueId {
        let dt = self.dtype(data);
        let attrs = if batch_dims != 0 {
            vec![("batch_dims", Attribute::Int(batch_dims))]
        } else {
            Vec::new()
        };
        self.emit1("GatherND", vec![Some(data), Some(indices)], dt, attrs)
    }

    pub fn scatter_elements(
        &mut self,
        data: ValueId,
        indices: ValueId,
        updates: ValueId,
        axis: i64,
        reduction: Option<&str>,
    ) -> ValueId {
        let dt = self.dtype(data);
        let mut attrs = vec![("axis", Attribute::Int(axis))];
        if let Some(red) = reduction {
            attrs.push(("reduction", Attribute::String(red.as_bytes().to_vec())));
        }
        self.emit1(
            "ScatterElements",
            vec![Some(data), Some(indices), Some(updates)],
            dt,
            attrs,
        )
    }

    pub fn scatter_nd(
        &mut self,
        data: ValueId,
        indices: ValueId,
        updates: ValueId,
        reduction: Option<&str>,
    ) -> ValueId {
        let dt = self.dtype(data);
        let mut attrs = Vec::new();
        if let Some(red) = reduction {
            attrs.push(("reduction", Attribute::String(red.as_bytes().to_vec())));
        }
        self.emit1(
            "ScatterND",
            vec![Some(data), Some(indices), Some(updates)],
            dt,
            attrs,
        )
    }

    pub fn tile(&mut self, x: ValueId, repeats: ValueId) -> ValueId {
        let dt = self.dtype(x);
        self.emit1("Tile", vec![Some(x), Some(repeats)], dt, Vec::new())
    }

    pub fn range(&mut self, start: ValueId, limit: ValueId, delta: ValueId) -> ValueId {
        let dt = self.dtype(start);
        self.emit1(
            "Range",
            vec![Some(start), Some(limit), Some(delta)],
            dt,
            Vec::new(),
        )
    }

    pub fn constant_of_shape(
        &mut self,
        shape: ValueId,
        fill_value: f64,
        dtype: DataType,
    ) -> Result<ValueId> {
        let val = self.scalar_tensor_1d(fill_value, dtype)?;
        Ok(self.emit1(
            "ConstantOfShape",
            vec![Some(shape)],
            dtype,
            vec![("value", Attribute::Tensor(val))],
        ))
    }

    pub fn constant_of_shape_int(
        &mut self,
        shape: ValueId,
        fill_value: i64,
        dtype: DataType,
    ) -> Result<ValueId> {
        let val = self.int_scalar_tensor_1d(fill_value, dtype)?;
        Ok(self.emit1(
            "ConstantOfShape",
            vec![Some(shape)],
            dtype,
            vec![("value", Attribute::Tensor(val))],
        ))
    }

    pub fn matmul(&mut self, a: ValueId, b: ValueId) -> ValueId {
        let dt = self.dtype(a);
        self.emit1("MatMul", vec![Some(a), Some(b)], dt, Vec::new())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm(
        &mut self,
        a: ValueId,
        b: ValueId,
        c: Option<ValueId>,
        alpha: f32,
        beta: f32,
        trans_a: bool,
        trans_b: bool,
    ) -> ValueId {
        let dt = self.dtype(a);
        let mut inputs = vec![Some(a), Some(b)];
        if let Some(c_val) = c {
            inputs.push(Some(c_val));
        }
        let mut attrs = Vec::new();
        if (alpha - 1.0).abs() > f32::EPSILON {
            attrs.push(("alpha", Attribute::Float(alpha)));
        }
        if (beta - 1.0).abs() > f32::EPSILON {
            attrs.push(("beta", Attribute::Float(beta)));
        }
        if trans_a {
            attrs.push(("transA", Attribute::Int(1)));
        }
        if trans_b {
            attrs.push(("transB", Attribute::Int(1)));
        }
        self.emit1("Gemm", inputs, dt, attrs)
    }

    pub fn softmax(&mut self, x: ValueId, axis: i64) -> ValueId {
        let dt = self.dtype(x);
        self.emit1(
            "Softmax",
            vec![Some(x)],
            dt,
            vec![("axis", Attribute::Int(axis))],
        )
    }

    pub fn log_softmax(&mut self, x: ValueId, axis: i64) -> ValueId {
        let dt = self.dtype(x);
        self.emit1(
            "LogSoftmax",
            vec![Some(x)],
            dt,
            vec![("axis", Attribute::Int(axis))],
        )
    }

    pub fn reduce(
        &mut self,
        op_type: &str,
        x: ValueId,
        axes: Option<ValueId>,
        keepdims: bool,
        noop_with_empty_axes: bool,
    ) -> ValueId {
        let dt = self.dtype(x);
        let mut inputs = vec![Some(x)];
        if let Some(a) = axes {
            inputs.push(Some(a));
        }
        let mut attrs = vec![("keepdims", Attribute::Int(i64::from(keepdims)))];
        if noop_with_empty_axes {
            attrs.push(("noop_with_empty_axes", Attribute::Int(1)));
        }
        self.emit1(op_type, inputs, dt, attrs)
    }

    pub fn trilu(&mut self, x: ValueId, k: Option<ValueId>, upper: bool) -> ValueId {
        let dt = self.dtype(x);
        let mut inputs = vec![Some(x)];
        if let Some(k_val) = k {
            inputs.push(Some(k_val));
        }
        self.emit1(
            "Trilu",
            inputs,
            dt,
            vec![("upper", Attribute::Int(i64::from(upper)))],
        )
    }

    pub fn bit_cast(&mut self, x: ValueId, to: DataType) -> ValueId {
        let out = self.emit1(
            "BitCast",
            vec![Some(x)],
            to,
            vec![("to", Attribute::Int(i64::from(to.to_onnx())))],
        );
        if let Some(shape) = self.known_shape(x).map(|s| s.to_vec()) {
            self.set_value_meta(out, to, shape);
        }
        out
    }

    pub fn log_cum_sum_exp(&mut self, x: ValueId, axis: i64) -> ValueId {
        let dt = self.dtype(x);
        self.emit1(
            "LogCumSumExp",
            vec![Some(x)],
            dt,
            vec![("axis", Attribute::Int(axis))],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn quantize_linear(
        &mut self,
        x: ValueId,
        scale: ValueId,
        zero_point: Option<ValueId>,
        out_dtype: DataType,
        axis: Option<i64>,
        block_size: Option<i64>,
        output_dtype_attr: Option<DataType>,
    ) -> ValueId {
        let mut inputs = vec![Some(x), Some(scale)];
        if let Some(zp) = zero_point {
            inputs.push(Some(zp));
        }
        let mut attrs = Vec::new();
        if let Some(ax) = axis {
            attrs.push(("axis", Attribute::Int(ax)));
        }
        if let Some(bs) = block_size
            && bs > 0
        {
            attrs.push(("block_size", Attribute::Int(bs)));
        }
        if let Some(odt) = output_dtype_attr {
            attrs.push(("output_dtype", Attribute::Int(i64::from(odt.to_onnx()))));
        }
        self.emit1("QuantizeLinear", inputs, out_dtype, attrs)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dequantize_linear(
        &mut self,
        x: ValueId,
        scale: ValueId,
        zero_point: Option<ValueId>,
        out_dtype: DataType,
        axis: Option<i64>,
        block_size: Option<i64>,
        output_dtype_attr: Option<DataType>,
    ) -> ValueId {
        let mut inputs = vec![Some(x), Some(scale)];
        if let Some(zp) = zero_point {
            inputs.push(Some(zp));
        }
        let mut attrs = Vec::new();
        if let Some(ax) = axis {
            attrs.push(("axis", Attribute::Int(ax)));
        }
        if let Some(bs) = block_size
            && bs > 0
        {
            attrs.push(("block_size", Attribute::Int(bs)));
        }
        if let Some(odt) = output_dtype_attr {
            attrs.push(("output_dtype", Attribute::Int(i64::from(odt.to_onnx()))));
        }
        self.emit1("DequantizeLinear", inputs, out_dtype, attrs)
    }

    pub fn center_crop_pad(
        &mut self,
        x: ValueId,
        shape: ValueId,
        axes: Option<Vec<i64>>,
    ) -> ValueId {
        let dt = self.dtype(x);
        let mut attrs = Vec::new();
        if let Some(ax) = axes {
            attrs.push(("axes", Attribute::Ints(ax)));
        }
        self.emit1("CenterCropPad", vec![Some(x), Some(shape)], dt, attrs)
    }

    pub fn sequence_empty(&mut self, elem_dtype: DataType) -> ValueId {
        let out = self.create_sequence_value("SequenceEmpty", elem_dtype, None);
        self.emit_into_value(
            "SequenceEmpty",
            Vec::new(),
            out,
            vec![("dtype", Attribute::Int(i64::from(elem_dtype.to_onnx())))],
        )
    }

    pub fn sequence_construct(&mut self, items: &[ValueId], fallback_dtype: DataType) -> ValueId {
        let elem_dtype = items
            .first()
            .map(|&v| self.dtype(v))
            .unwrap_or(fallback_dtype);
        let elem_shape = items.first().and_then(|&v| {
            let first = self.known_shape(v)?.to_vec();
            if items.iter().all(|&item| {
                self.known_shape(item)
                    .is_some_and(|s| s == first.as_slice())
            }) {
                Some(first)
            } else {
                None
            }
        });
        let out = self.create_sequence_value("SequenceConstruct", elem_dtype, elem_shape);
        self.emit_into_value(
            "SequenceConstruct",
            items.iter().copied().map(Some).collect(),
            out,
            Vec::new(),
        )
    }

    pub fn sequence_at(&mut self, seq: ValueId, pos: ValueId) -> ValueId {
        let elem_dtype = self.sequence_elem_dtype(seq).unwrap_or(DataType::Float32);
        let pos_i64 = self.cast(pos, DataType::Int64);
        self.emit1(
            "SequenceAt",
            vec![Some(seq), Some(pos_i64)],
            elem_dtype,
            Vec::new(),
        )
    }

    pub fn sequence_length(&mut self, seq: ValueId) -> ValueId {
        let out = self.emit1(
            "SequenceLength",
            vec![Some(seq)],
            DataType::Int64,
            Vec::new(),
        );
        self.set_value_meta(out, DataType::Int64, Vec::new());
        out
    }

    pub fn sequence_insert(
        &mut self,
        seq: ValueId,
        tensor: ValueId,
        pos: Option<ValueId>,
    ) -> ValueId {
        let elem_dtype = self
            .sequence_elem_dtype(seq)
            .unwrap_or_else(|| self.dtype(tensor));
        let out = self.create_sequence_value("SequenceInsert", elem_dtype, None);
        let mut inputs = vec![Some(seq), Some(tensor)];
        if let Some(p) = pos {
            inputs.push(Some(self.cast(p, DataType::Int64)));
        }
        self.emit_into_value("SequenceInsert", inputs, out, Vec::new())
    }

    pub fn sequence_erase(&mut self, seq: ValueId, pos: Option<ValueId>) -> ValueId {
        let elem_dtype = self.sequence_elem_dtype(seq).unwrap_or(DataType::Float32);
        let elem_shape = self.sequence_info(seq).and_then(|i| i.elem_shape.clone());
        let out = self.create_sequence_value("SequenceErase", elem_dtype, elem_shape);
        let mut inputs = vec![Some(seq)];
        if let Some(p) = pos {
            inputs.push(Some(self.cast(p, DataType::Int64)));
        }
        self.emit_into_value("SequenceErase", inputs, out, Vec::new())
    }

    pub fn split_to_sequence(
        &mut self,
        x: ValueId,
        split: Option<ValueId>,
        axis: i64,
        keepdims: bool,
    ) -> ValueId {
        let dt = self.dtype(x);
        let out = self.create_sequence_value("SplitToSequence", dt, None);
        let mut inputs = vec![Some(x)];
        if let Some(sp) = split {
            inputs.push(Some(self.cast(sp, DataType::Int64)));
        }
        self.emit_into_value(
            "SplitToSequence",
            inputs,
            out,
            vec![
                ("axis", Attribute::Int(axis)),
                ("keepdims", Attribute::Int(i64::from(keepdims))),
            ],
        )
    }

    pub fn concat_from_sequence(&mut self, seq: ValueId, axis: i64, new_axis: bool) -> ValueId {
        let dt = self.sequence_elem_dtype(seq).unwrap_or(DataType::Float32);
        self.emit1(
            "ConcatFromSequence",
            vec![Some(seq)],
            dt,
            vec![
                ("axis", Attribute::Int(axis)),
                ("new_axis", Attribute::Int(i64::from(new_axis))),
            ],
        )
    }

    /// Build a 1-D `int64` shape tensor from a mix of static integers and scalar `ValueId`s.
    pub fn build_shape_tensor(&mut self, dims: &[ShapeElement]) -> ValueId {
        if dims.is_empty() {
            return self.const_i64_vec(&[]);
        }
        if dims.iter().all(|d| matches!(d, ShapeElement::Static(_))) {
            let static_vals: Vec<i64> = dims
                .iter()
                .map(|d| match d {
                    ShapeElement::Static(v) => *v,
                    ShapeElement::Dynamic(_) => unreachable!(),
                })
                .collect();
            return self.const_i64_vec(&static_vals);
        }
        let parts: Vec<ValueId> = dims
            .iter()
            .map(|d| match *d {
                ShapeElement::Static(v) => self.const_i64_vec(&[v]),
                ShapeElement::Dynamic(v) => {
                    let v = self.cast(v, DataType::Int64);
                    if self.rank(v) == Some(1) {
                        v
                    } else {
                        let one = self.const_i64_vec(&[1]);
                        self.reshape(v, one, false)
                    }
                }
            })
            .collect();
        if parts.len() == 1 {
            parts[0]
        } else {
            self.concat(&parts, 0)
        }
    }
}

/// One element of a target shape specification (either static integer or dynamic SymInt SSA value).
#[derive(Debug, Clone, Copy)]
pub enum ShapeElement {
    Static(i64),
    Dynamic(ValueId),
}

/// Encode a single scalar `value` into little-endian bytes for `dtype`.
pub fn scalar_tensor_data(value: f64, dtype: DataType, dims: Vec<usize>) -> Result<TensorData> {
    let bytes: Vec<u8> = match dtype {
        DataType::Float32 => (value as f32).to_le_bytes().to_vec(),
        DataType::Float64 => value.to_le_bytes().to_vec(),
        DataType::Float16 => f16::from_f64(value).to_le_bytes().to_vec(),
        DataType::BFloat16 => bf16::from_f64(value).to_le_bytes().to_vec(),
        DataType::Int64 => (value as i64).to_le_bytes().to_vec(),
        DataType::Int32 => (value as i32).to_le_bytes().to_vec(),
        DataType::Int16 => (value as i16).to_le_bytes().to_vec(),
        DataType::Int8 => (value as i8).to_le_bytes().to_vec(),
        DataType::Uint64 => (value as u64).to_le_bytes().to_vec(),
        DataType::Uint32 => (value as u32).to_le_bytes().to_vec(),
        DataType::Uint16 => (value as u16).to_le_bytes().to_vec(),
        DataType::Uint8 => (value as u8).to_le_bytes().to_vec(),
        DataType::Bool => vec![u8::from(value != 0.0)],
        other => {
            return Err(ImportError::Lowering {
                node: "<constant>".to_string(),
                target: "scalar_tensor_data".to_string(),
                detail: format!("cannot encode scalar constant {value} as dtype {other:?}"),
            });
        }
    };
    Ok(TensorData::from_raw(dtype, dims, bytes))
}

/// Encode an exact signed 64-bit integer scalar into little-endian bytes for `dtype`
/// without converting through `f64` (preserving full 64-bit precision for `Int64`/`Uint64`).
pub fn int_scalar_tensor_data(value: i64, dtype: DataType, dims: Vec<usize>) -> Result<TensorData> {
    let bytes: Vec<u8> = match dtype {
        DataType::Int64 => value.to_le_bytes().to_vec(),
        DataType::Int32 => (value as i32).to_le_bytes().to_vec(),
        DataType::Int16 => (value as i16).to_le_bytes().to_vec(),
        DataType::Int8 => (value as i8).to_le_bytes().to_vec(),
        DataType::Uint64 => (value as u64).to_le_bytes().to_vec(),
        DataType::Uint32 => (value as u32).to_le_bytes().to_vec(),
        DataType::Uint16 => (value as u16).to_le_bytes().to_vec(),
        DataType::Uint8 => (value as u8).to_le_bytes().to_vec(),
        DataType::Bool => vec![u8::from(value != 0)],
        DataType::Float32 => (value as f32).to_le_bytes().to_vec(),
        DataType::Float64 => (value as f64).to_le_bytes().to_vec(),
        DataType::Float16 => f16::from_f64(value as f64).to_le_bytes().to_vec(),
        DataType::BFloat16 => bf16::from_f64(value as f64).to_le_bytes().to_vec(),
        other => {
            return Err(ImportError::Lowering {
                node: "<constant>".to_string(),
                target: "int_scalar_tensor_data".to_string(),
                detail: format!("cannot encode integer scalar constant {value} as dtype {other:?}"),
            });
        }
    };
    Ok(TensorData::from_raw(dtype, dims, bytes))
}

/// Default opmath epsilon for normalization ops when `eps` is omitted (`None`), matching
/// PyTorch's opmath dtype precision (`f64::EPSILON` for Float64, `f32::EPSILON` for Float16/BFloat16/Float32).
pub fn default_eps_for_dtype(dtype: DataType) -> f64 {
    match dtype {
        DataType::Float64 => f64::EPSILON,
        _ => f64::from(f32::EPSILON),
    }
}

fn build_sequence_type_proto(
    graph: &Graph,
    elem_dtype: DataType,
    elem_shape: Option<&[Dim]>,
) -> TypeProto {
    let shape_proto = elem_shape.map(|dims| TensorShapeProto {
        dim: dims
            .iter()
            .map(|d| match d {
                Dim::Static(n) => tensor_shape_proto::Dimension {
                    value: Some(tensor_shape_proto::dimension::Value::DimValue(*n as i64)),
                    denotation: String::new(),
                },
                Dim::Symbolic(sym) => {
                    let param = graph
                        .symbol_constraints
                        .get(sym)
                        .and_then(|c| c.name.clone())
                        .unwrap_or_else(|| format!("s{}", sym.0));
                    tensor_shape_proto::Dimension {
                        value: Some(tensor_shape_proto::dimension::Value::DimParam(param)),
                        denotation: String::new(),
                    }
                }
            })
            .collect(),
    });
    let elem_tp = TypeProto {
        value: Some(type_proto::Value::TensorType(type_proto::Tensor {
            elem_type: elem_dtype.to_onnx(),
            shape: shape_proto,
        })),
        denotation: String::new(),
    };
    TypeProto {
        value: Some(type_proto::Value::SequenceType(Box::new(
            type_proto::Sequence {
                elem_type: Some(Box::new(elem_tp)),
            },
        ))),
        denotation: String::new(),
    }
}
