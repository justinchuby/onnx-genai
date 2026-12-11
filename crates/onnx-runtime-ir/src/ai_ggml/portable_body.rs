use super::{emit_node, glu_scalar, inline_constant, int64_vector};
use crate::{Attribute, DataType, Graph, ValueId};
use DataType::{Int32, Int64, Uint8};

pub(super) struct Body<'a>(pub(super) &'a mut Graph);

impl Body<'_> {
    pub(super) fn op<const N: usize>(
        &mut self,
        op: &str,
        inputs: &[ValueId],
        dtype: DataType,
        attrs: [(&str, Attribute); N],
    ) -> ValueId {
        emit_node(
            self.0,
            op,
            29,
            inputs.iter().copied().map(Some).collect(),
            dtype,
            attrs,
        )
    }

    pub(super) fn unary(&mut self, op: &str, input: ValueId, dtype: DataType) -> ValueId {
        self.op(op, &[input], dtype, [])
    }

    pub(super) fn binary(&mut self, op: &str, a: ValueId, b: ValueId, dtype: DataType) -> ValueId {
        self.op(op, &[a, b], dtype, [])
    }

    pub(super) fn ternary(&mut self, op: &str, inputs: [ValueId; 3], dtype: DataType) -> ValueId {
        self.op(op, &inputs, dtype, [])
    }

    pub(super) fn cast(&mut self, input: ValueId, dtype: DataType) -> ValueId {
        self.op(
            "Cast",
            &[input],
            dtype,
            [("to", Attribute::Int(i64::from(dtype.to_onnx())))],
        )
    }

    pub(super) fn float(&mut self, value: f32) -> ValueId {
        glu_scalar(self.0, value)
    }

    pub(super) fn int(&mut self, value: i64) -> ValueId {
        inline_constant(self.0, Int64, vec![], value.to_le_bytes().to_vec())
    }

    pub(super) fn int32(&mut self, value: i32) -> ValueId {
        inline_constant(self.0, Int32, vec![], value.to_le_bytes().to_vec())
    }

    pub(super) fn vector(&mut self, values: &[i64]) -> ValueId {
        int64_vector(self.0, values)
    }

    pub(super) fn take(&mut self, input: ValueId, index: i64) -> ValueId {
        let index = self.int(index);
        self.op(
            "Gather",
            &[input, index],
            Uint8,
            [("axis", Attribute::Int(-1))],
        )
    }

    pub(super) fn reshape(&mut self, input: ValueId, dims: &[i64], dtype: DataType) -> ValueId {
        let dims = self.vector(dims);
        self.binary("Reshape", input, dims, dtype)
    }

    pub(super) fn unsqueeze(&mut self, input: ValueId, axes: &[i64], dtype: DataType) -> ValueId {
        let axes = self.vector(axes);
        self.binary("Unsqueeze", input, axes, dtype)
    }

    pub(super) fn reduce(
        &mut self,
        op: &str,
        input: ValueId,
        axes: &[i64],
        dtype: DataType,
        keepdims: bool,
    ) -> ValueId {
        let axes = self.vector(axes);
        self.op(
            op,
            &[input, axes],
            dtype,
            [("keepdims", Attribute::Int(i64::from(keepdims)))],
        )
    }

    pub(super) fn sum_double(&mut self, input: ValueId, axes: &[i64], keepdims: bool) -> ValueId {
        let input = self.cast(input, DataType::Float64);
        self.reduce("ReduceSum", input, axes, DataType::Float64, keepdims)
    }

    pub(super) fn round_away(&mut self, input: ValueId) -> ValueId {
        use DataType::{Bool, Float32, Int32};
        let abs = self.unary("Abs", input, Float32);
        let floor = self.unary("Floor", abs, Float32);
        let fraction = self.binary("Sub", abs, floor, Float32);
        let half = self.float(0.5);
        let bump = self.binary("GreaterOrEqual", fraction, half, Bool);
        let bump = self.cast(bump, Float32);
        let magnitude = self.binary("Add", floor, bump, Float32);
        let negated = self.unary("Neg", magnitude, Float32);
        let bits = self.op(
            "BitCast",
            &[input],
            Int32,
            [("to", Attribute::Int(i64::from(Int32.to_onnx())))],
        );
        let zero = self.int32(0);
        let negative = self.binary("Less", bits, zero, Bool);
        self.ternary("Where", [negative, negated, magnitude], Float32)
    }
}
