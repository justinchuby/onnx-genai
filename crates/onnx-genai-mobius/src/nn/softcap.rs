//! Standard smooth logit clipping, independent of attention/model identity.
use crate::{
    MobiusError, Result,
    builder::{Module, OpBuilder, Value},
};
#[derive(Clone, Copy, Debug)]
pub struct Softcap {
    cap: f32,
}
impl Softcap {
    pub fn new(cap: f32) -> Result<Self> {
        if !cap.is_finite() || cap <= 0.0 {
            return Err(MobiusError::InvalidArgument(format!(
                "softcap {cap:?} must be finite and positive; omit the module to disable smooth clipping"
            )));
        }
        Ok(Self { cap })
    }
    pub fn value(self) -> f32 {
        self.cap
    }
}
impl Module for Softcap {
    type Inputs = Value;
    type Outputs = Value;
    fn forward(&self, op: &mut OpBuilder<'_>, input: Value) -> Result<Value> {
        let dtype = op.type_info(&input)?.ok_or_else(|| MobiusError::InvalidArgument("softcap input requires a declared floating-point dtype before emitting arithmetic".into()))?.dtype;
        super::compute_dtype(dtype)?;
        let constant = op.constant(&onnx_runtime_ir::TensorData::from_raw(
            onnx_runtime_ir::DataType::Float32,
            vec![],
            self.cap.to_le_bytes().to_vec(),
        ))?;
        let constant = if dtype == onnx_runtime_ir::DataType::Float32 {
            constant
        } else {
            op.cast(&constant, dtype)?
        };
        let scaled = op.div(&input, &constant)?;
        let clipped = op.unary("Tanh", &scaled)?;
        op.mul(&clipped, &constant)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::{GraphBuilder, Limits};
    use onnx_runtime_ir::DataType;
    #[test]
    fn softcap_requires_positive_finite_cap_and_checks_graph_origin_before_mutation() -> Result<()>
    {
        for cap in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert!(Softcap::new(cap).is_err());
        }
        let limits = Limits {
            max_nodes: 16,
            max_inline_bytes: 64,
        };
        let mut graph = GraphBuilder::new(limits);
        let own = graph.input("own", DataType::Float32, vec![2.into()])?;
        let mut other = GraphBuilder::new(limits);
        let foreign = other.input("foreign", DataType::Float32, vec![2.into()])?;
        let cap = Softcap::new(0.75)?;
        assert!(cap.forward(&mut graph.ops(), foreign).is_err());
        graph.output("untouched", &own)?;
        let graph = graph.finish()?;
        assert_eq!(graph.num_nodes(), 1);
        assert!(graph.initializers().is_empty());
        Ok(())
    }
}
