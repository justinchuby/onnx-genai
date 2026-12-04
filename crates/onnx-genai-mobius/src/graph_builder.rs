// Copyright (c) Microsoft Corporation. Licensed under the MIT License.
//! Small typed SSA construction helpers. No ONNX encoding or weight-file I/O.
use crate::{MobiusError, Result};
use onnx_runtime_ir::{
    Attribute, DataType, Graph, Node, NodeId, Shape, TensorData, ValueId, WeightRef,
};
use std::{collections::BTreeMap, sync::Arc};

pub(crate) struct GraphBuilder {
    pub graph: Graph,
    values: BTreeMap<String, ValueId>,
    max_nodes: usize,
    max_inline_bytes: usize,
    inline_bytes: usize,
}
impl GraphBuilder {
    pub fn new(max_nodes: usize, max_inline_bytes: usize) -> Self {
        let mut graph = Graph::new();
        graph.ir_version = Some(11);
        graph.opset_imports.insert(String::new(), 29);
        Self {
            graph,
            values: BTreeMap::new(),
            max_nodes,
            max_inline_bytes,
            inline_bytes: 0,
        }
    }
    pub fn value(&self, name: &str) -> Result<ValueId> {
        self.values.get(name).copied().ok_or_else(|| {
            MobiusError::InvalidArgument(format!(
                "graph value {name:?} is not defined before its consumer"
            ))
        })
    }
    pub fn declare(&mut self, name: &str, dtype: DataType, shape: Shape) -> Result<ValueId> {
        if self.values.contains_key(name) {
            return Err(MobiusError::InvalidArgument(format!(
                "graph value {name:?} has multiple definitions"
            )));
        }
        let id = self.graph.create_named_value(name, dtype, shape);
        self.values.insert(name.to_owned(), id);
        Ok(id)
    }
    pub fn input(&mut self, name: &str, dtype: DataType, shape: Shape) -> Result<()> {
        let value = self.declare(name, dtype, shape)?;
        self.graph.add_input(value);
        Ok(())
    }
    pub fn constant(
        &mut self,
        name: &str,
        dtype: DataType,
        dims: Vec<usize>,
        data: Vec<u8>,
    ) -> Result<()> {
        let next = self.inline_bytes.checked_add(data.len()).filter(|&bytes| bytes <= self.max_inline_bytes)
            .ok_or_else(|| MobiusError::InvalidArgument("inline numeric constants exceed the configured graph-construction byte limit; increase that limit or select a smaller graph".into()))?;
        let id = self.declare(name, dtype, dims.iter().copied().map(Into::into).collect())?;
        self.inline_bytes = next;
        self.graph.set_initializer(
            id,
            WeightRef::Inline(Arc::new(TensorData::from_raw(dtype, dims, data))),
        );
        Ok(())
    }
    pub fn op(
        &mut self,
        op: &str,
        inputs: &[&str],
        outputs: &[(&str, DataType, Shape)],
        attributes: Vec<(&str, Attribute)>,
    ) -> Result<()> {
        if self.graph.num_nodes() >= self.max_nodes {
            return Err(MobiusError::InvalidArgument(format!(
                "direct graph exceeds configured {}-node expansion limit; increase the model-load limit or select a smaller graph",
                self.max_nodes
            )));
        }
        let inputs = inputs
            .iter()
            .map(|name| {
                if name.is_empty() {
                    Ok(None)
                } else {
                    self.value(name).map(Some)
                }
            })
            .collect::<Result<Vec<_>>>()?;
        let outputs = outputs
            .iter()
            .map(|(name, dtype, shape)| self.declare(name, *dtype, shape.clone()))
            .collect::<Result<Vec<_>>>()?;
        let mut node = Node::new(NodeId(0), op, inputs, outputs);
        node.attributes.extend(
            attributes
                .into_iter()
                .map(|(name, value)| (name.to_owned(), value)),
        );
        self.graph.insert_node(node);
        Ok(())
    }
    pub fn unary(
        &mut self,
        op: &str,
        input: &str,
        output: &str,
        dtype: DataType,
        shape: Shape,
        attributes: Vec<(&str, Attribute)>,
    ) -> Result<()> {
        self.op(op, &[input], &[(output, dtype, shape)], attributes)
    }
    pub fn binary(
        &mut self,
        op: &str,
        left: &str,
        right: &str,
        output: &str,
        shape: Shape,
    ) -> Result<()> {
        self.op(
            op,
            &[left, right],
            &[(output, DataType::Float32, shape)],
            vec![],
        )
    }
    pub fn output(&mut self, name: &str) -> Result<()> {
        let id = self.value(name)?;
        self.graph.add_output(id);
        Ok(())
    }
}
