//! Original learned absolute positions; IDs are not the KV append clock.
use crate::{
    MobiusError, Result,
    builder::{Input, Module, OpBuilder, Parameter, Value},
};
use onnx_runtime_ir::{Attribute, DataType};
#[derive(Clone)]
pub struct LearnedAbsolutePosition {
    table: Parameter,
    rows: i64,
}
impl LearnedAbsolutePosition {
    pub fn new(table: Parameter) -> Result<Self> {
        table.validate_geometry()?;
        let shape = &table.binding().logical_shape;
        if shape.len() != 2 || shape.contains(&0) {
            return Err(MobiusError::InvalidArgument("learned position table requires original positive [source_context,hidden] geometry; retain all source rows".into()));
        }
        let rows = i64::try_from(shape[0]).map_err(|_| MobiusError::InvalidArgument("learned position table row count exceeds int64; provide a representable source table".into()))?;
        Ok(Self { table, rows })
    }
    pub(crate) fn validate_ids(&self, op: &OpBuilder<'_>, ids: &Value) -> Result<()> {
        if !op
            .type_info(ids)?
            .is_some_and(|t| t.dtype == DataType::Int64 && t.rank() == 2)
        {
            return Err(MobiusError::InvalidArgument("learned position IDs require known Int64 [batch,tokens]; supply source-table indices, independently of chronological cache positions".into()));
        }
        Ok(())
    }
}
impl Module for LearnedAbsolutePosition {
    type Inputs = Value;
    type Outputs = Value;
    fn forward(&self, op: &mut OpBuilder<'_>, ids: Value) -> Result<Value> {
        self.validate_ids(op, &ids)?;
        // Gather permits Python-style negative indexing. Learned positions do
        // not: map every negative index to the positive OOB sentinel rows,
        // so ordinary Gather reports an invalid index rather than wrapping.
        let negative = op.onnx("Less", &[Input::Value(&ids), Input::I64(0)], &[])?;
        let checked = op.onnx(
            "Where",
            &[
                Input::Value(&negative),
                Input::I64(self.rows),
                Input::Value(&ids),
            ],
            &[],
        )?;
        let table = super::read_parameter(op, &self.table, DataType::Float32)?;
        op.onnx(
            "Gather",
            &[Input::Value(&table), Input::Value(&checked)],
            &[("axis", Attribute::Int(0))],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        builder::{GraphBuilder, Limits},
        component::TensorBinding,
    };
    use onnx_runtime_ir::WeightRef;
    #[test]
    fn absolute_position_preflight_rejects_bad_ids_then_reuses_original_parameter() -> Result<()> {
        let module = LearnedAbsolutePosition::new(Parameter::new(TensorBinding {
            name: "original positional table".into(),
            storage_dtype: DataType::Float32,
            storage_shape: vec![19, 16],
            logical_shape: vec![19, 16],
            packed_format: None,
        }))?;
        let limits = Limits {
            max_nodes: 100,
            max_inline_bytes: 4096,
        };
        let mut graph = GraphBuilder::new(limits);
        let wrong = graph.input("wrong", DataType::Float32, vec![1.into(), 2.into()])?;
        assert!(module.forward(&mut graph.ops(), wrong.clone()).is_err());
        graph.output("probe", &wrong)?;
        let rejected = graph.finish()?;
        assert_eq!(rejected.num_nodes(), 1);
        assert!(rejected.initializers().is_empty());
        let mut graph = GraphBuilder::new(limits);
        let ids = graph.input("ids", DataType::Int64, vec![1.into(), 2.into()])?;
        let first = module.forward(&mut graph.ops(), ids.clone())?;
        let second = module.forward(&mut graph.ops(), ids)?;
        graph.output("first", &first)?;
        graph.output("second", &second)?;
        let built = graph.finish()?;
        assert_eq!(
            built
                .initializers()
                .values()
                .filter(|v| matches!(v, WeightRef::Unresolved { .. }))
                .count(),
            1
        );
        assert!(built.nodes().iter().any(|(_, n)| n.op_type == "Where"));
        Ok(())
    }
}
